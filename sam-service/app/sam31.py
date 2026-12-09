"""SAM 3.1 Object Multiplex backend for frame interaction and mask tracking."""
from __future__ import annotations

import gc
import logging
import threading
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

from .backends import InteractResult, TorchBackend, _validate

log = logging.getLogger("sam2service.backend")


class Sam31Backend(TorchBackend):
    name = "sam3.1"
    supports_text = True

    def __init__(self, checkpoint: str, device: str, max_objects: int, memory_limit_gb: float | None = None):
        if device != "cuda":
            raise ValueError("SAM 3.1 requires DEVICE=cuda")
        if not Path(checkpoint).is_file():
            raise ValueError(f"SAM 3.1 checkpoint not found at {checkpoint}. See docs/DEPLOYMENT.md.")
        super().__init__(device, memory_limit_gb)
        if not self._torch.cuda.is_available() or not self._torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("SAM 3.1 requires an NVIDIA GPU with native BF16 support")
        from sam3.model_builder import build_sam3_multiplex_video_predictor

        log.info("Loading SAM 3.1: checkpoint=%s device=%s", checkpoint, device)
        self._predictor = build_sam3_multiplex_video_predictor(
            checkpoint_path=checkpoint,
            # Leave room for multiple matches even when MAX_OBJECTS limits video propagation.
            max_num_objects=max(16, max_objects),
            use_fa3=False,  # PyTorch attention works without Hopper or the optional FA3 wheel.
        )
        self._model = self._predictor.model
        self._lock = threading.Lock()
        self.stats.model_loads = 1

    def interact(self, image_key, get_image, pos_points, neg_points, box):
        _validate(pos_points, neg_points, box)
        with self._lock, self._torch.inference_mode(), self._autocast():
            self.stats.requests_served += 1
            image = get_image()
            height, width = image.shape[:2]
            points = np.asarray([*pos_points, *neg_points], dtype=np.float32).reshape(-1, 2)
            if not np.isfinite(points).all():
                raise ValueError("Point coordinates must be finite")
            labels = np.asarray([1] * len(pos_points) + [0] * len(neg_points), dtype=np.int32)
            pixels = np.clip(points, 0, [width - 1, height - 1]).astype(int)
            xs, ys = pixels.T
            relative_points = points / [width, height]
            state = self._model.init_state(resource_path=[Image.fromarray(image)])

            if box is not None:
                # SAM 3.1 treats a box as a detector prompt, then refines the selected object with clicks.
                match = self._box_match(state, box, width, height, xs, ys, labels)
                if match is not None:
                    obj_id, seed = match
                    if not len(points):
                        return seed
                    refined = self._point_result(state, obj_id, relative_points, labels)
                    if refined is not None and np.all(refined.mask[ys, xs] == labels):
                        return refined
                    if np.all(seed.mask[ys, xs] == labels):
                        return seed
                    if refined is not None:
                        return refined
                if pos_points:
                    self._model.reset_state(state)

            if pos_points:
                result = self._point_result(state, 1, relative_points, labels)
                if result is not None:
                    return result
                result = self._retry_point_prompt(state, relative_points, labels)
                if result is not None and np.all(result.mask[ys, xs] == labels):
                    log.info("SAM 3.1 recovered a click mask after relaxing object presence gating")
                    return result

            log.info("SAM 3.1 returned no visual mask: box=%s positive_points=%d negative_points=%d",
                     box is not None, len(pos_points), len(neg_points))
            return InteractResult(np.zeros((height, width), dtype=bool), 0.0)

    def _box_match(self, state, box, width, height, xs, ys, labels):
        if not np.isfinite(box).all():
            raise ValueError("Box coordinates must be finite")
        x1, y1, x2, y2 = np.clip(box, 0, [width, height, width, height])
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Box must have positive width and height within the image")
        # Use SAM's visual query so the detector grounds the box without placeholder text.
        _, outputs = self._model.add_prompt(
            state, frame_idx=0, text_str="visual",
            boxes_xywh=[[x1 / width, y1 / height, (x2 - x1) / width, (y2 - y1) / height]],
            box_labels=[1],
        )
        left, top = int(np.floor(x1)), int(np.floor(y1))
        right, bottom = int(np.ceil(x2)), int(np.ceil(y2))
        box_area = (right - left) * (bottom - top)
        candidates = []
        for obj_id, result in self._results(outputs).items():
            intersection = np.count_nonzero(result.mask[top:bottom, left:right])
            if intersection:
                agreement = np.count_nonzero(result.mask[ys, xs] == labels)
                union = box_area + np.count_nonzero(result.mask) - intersection
                candidates.append(((agreement, intersection / union, result.score), obj_id, result))
        if not candidates:
            return None
        _, obj_id, result = max(candidates, key=lambda candidate: candidate[0])
        return obj_id, result

    def _point_result(self, state, obj_id, points, labels):
        _, outputs = self._model.add_prompt(
            state, frame_idx=0, obj_id=obj_id,
            points=self._torch.tensor(points, dtype=self._torch.float32),
            point_labels=self._torch.tensor(labels, dtype=self._torch.int32),
        )
        return self._results(outputs).get(obj_id)

    def _retry_point_prompt(self, state, points, labels):
        # Start with a fresh object. Meta's presence score can suppress every mask logit
        # before postprocessing, even when a positive click identifies a visible object.
        self._model.reset_state(state)
        tracker = self._model.tracker.model
        threshold = tracker.object_score_logit_threshold
        try:
            tracker.object_score_logit_threshold = float("-inf")
            return self._point_result(state, 1, points, labels)
        finally:
            tracker.object_score_logit_threshold = threshold

    def interact_text(self, get_image, prompt):
        with self._lock, self._torch.inference_mode(), self._autocast():
            self.stats.requests_served += 1
            state = self._model.init_state(resource_path=[Image.fromarray(get_image())])
            _, outputs = self._model.add_prompt(state, frame_idx=0, text_str=prompt)
            return sorted(self._results(outputs).values(), key=lambda result: result.score, reverse=True)

    @staticmethod
    def _results(outputs):
        if outputs is None:
            return {}
        return {
            int(obj_id): InteractResult(mask, float(score))
            for obj_id, mask, score in zip(
                outputs["out_obj_ids"], outputs["out_binary_masks"], outputs["out_probs"], strict=True,
            )
            if mask.any()
        }

    def propagate(self, frames_dir, prompt_index, prompt_mask, cancel):
        with closing(self.propagate_multi(frames_dir, prompt_index, {1: prompt_mask}, cancel)) as stream:
            for frame, _, mask in stream:
                yield frame, mask

    def propagate_multi(self, frames_dir, prompt_index, prompts, cancel):
        torch = self._torch
        with self._lock:
            if cancel.is_set():
                return
            self.stats.propagations_run += 1
            start_mib = self._begin_run()
            state = tracker_state = prediction = None
            try:
                with torch.inference_mode(), self._autocast():
                    state = self._model.init_state(
                        resource_path=frames_dir, offload_video_to_cpu=True, async_loading_frames=False,
                    )
                    # The pinned predictor's public add_mask endpoint does not accept multiplex masks.
                    # Seed the shared tracker directly with the original CVAT masks and load each
                    # frame's shared backbone features before asking the tracker for that frame.
                    tracker = self._model.tracker
                    tracker_state = tracker.init_state(
                        cached_features=state["feature_cache"],
                        video_height=state["orig_height"],
                        video_width=state["orig_width"],
                        num_frames=state["num_frames"],
                    )
                    self._model._prepare_backbone_feats(state, prompt_index, reverse=False)
                    tracker.add_new_masks(
                        tracker_state, frame_idx=prompt_index, obj_ids=list(prompts),
                        masks=torch.from_numpy(np.stack(list(prompts.values()))), add_mask_to_memory=True,
                    )
                    tracker.propagate_in_video_preflight(tracker_state, run_mem_encoder=True)
                    with closing(tracker.propagate_in_video(
                        tracker_state, start_frame_idx=prompt_index, max_frame_num_to_track=None,
                        reverse=False, tqdm_disable=True,
                    )) as stream:
                        for frame in range(prompt_index, state["num_frames"]):
                            if cancel.is_set():
                                return
                            if frame != prompt_index:
                                self._model._prepare_backbone_feats(state, frame, reverse=False)
                            prediction = next(stream)
                            index, obj_ids = prediction[:2]
                            if index != frame:
                                raise RuntimeError(f"SAM 3.1 returned frame {index}; expected {frame}")
                            masks = (prediction[3][:, 0] > 0).cpu().numpy()
                            prediction = None
                            self.stats.frames_propagated += 1
                            for obj_id, mask in zip(obj_ids, masks, strict=True):
                                yield frame, obj_id, mask
            finally:
                self._end_run(state, len(prompts), start_mib)
                # Release this run's tensors and the autocast cache before returning unused
                # allocator blocks to CUDA. Keep the model lock until cleanup finishes.
                del prediction
                if tracker_state is not None:
                    tracker_state.clear()
                if state is not None:
                    state["feature_cache"].clear()
                    state.clear()
                if self._device.startswith("cuda"):
                    gc.collect()
                    torch.cuda.empty_cache()
                    log.info("SAM 3.1 after propagation cleanup: allocated=%.0f MiB reserved=%.0f MiB",
                             torch.cuda.memory_allocated() / 2**20, torch.cuda.memory_reserved() / 2**20)
