"""SAM 3.1 Object Multiplex backend for frame interaction and mask tracking."""
from __future__ import annotations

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
            points = [*pos_points, *neg_points]
            labels = [1] * len(pos_points) + [0] * len(neg_points)
            if box is not None:
                # The tracker prompt encoder uses labels 2 and 3 for the box corners.
                points = [box[:2], box[2:], *points]
                labels = [2, 3, *labels]
            state = self._model.init_state(resource_path=[Image.fromarray(image)])
            _, outputs = self._model.add_prompt(
                state, frame_idx=0, obj_id=1,
                points=self._torch.tensor(points, dtype=self._torch.float32) / self._torch.tensor([width, height]),
                point_labels=self._torch.tensor(labels, dtype=self._torch.int32),
            )
            matches = self._results(outputs)
            return matches[0] if matches else InteractResult(np.zeros((height, width), dtype=bool), 0.0)

    def interact_text(self, get_image, prompt):
        with self._lock, self._torch.inference_mode(), self._autocast():
            self.stats.requests_served += 1
            state = self._model.init_state(resource_path=[Image.fromarray(get_image())])
            _, outputs = self._model.add_prompt(state, frame_idx=0, text_str=prompt)
            return sorted(self._results(outputs), key=lambda result: result.score, reverse=True)

    @staticmethod
    def _results(outputs):
        if outputs is None:
            return []
        return [
            InteractResult(mask, float(score))
            for mask, score in zip(outputs["out_binary_masks"], outputs["out_probs"], strict=True)
            if mask.any()
        ]

    def propagate(self, frames_dir, prompt_index, prompt_mask, cancel):
        for frame, _, mask in self.propagate_multi(frames_dir, prompt_index, {1: prompt_mask}, cancel):
            yield frame, mask

    def propagate_multi(self, frames_dir, prompt_index, prompts, cancel):
        with self._lock, self._torch.inference_mode(), self._autocast():
            if cancel.is_set():
                return
            self.stats.propagations_run += 1
            start_mib = self._begin_run()
            state = None
            try:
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
                    masks=self._torch.from_numpy(np.stack(list(prompts.values()))), add_mask_to_memory=True,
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
                        index, obj_ids, _, logits, _ = next(stream)
                        if index != frame:
                            raise RuntimeError(f"SAM 3.1 returned frame {index}; expected {frame}")
                        masks = (logits[:, 0] > 0).cpu().numpy()
                        self.stats.frames_propagated += 1
                        for obj_id, mask in zip(obj_ids, masks, strict=True):
                            yield frame, obj_id, mask
            finally:
                self._end_run(state, len(prompts), start_mib)
