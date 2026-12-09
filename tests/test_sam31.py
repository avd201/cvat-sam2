"""Exercise the SAM 3.1 adapter against the pinned predictor's shapes and call contract."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import sys
import threading
import weakref

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sam-service"))

from app.backends import BackendStats  # noqa: E402
from app.sam31 import Sam31Backend  # noqa: E402


@pytest.fixture
def backend():
    adapter = Sam31Backend.__new__(Sam31Backend)
    adapter.stats = BackendStats()
    adapter._torch = SimpleNamespace(
        inference_mode=nullcontext, tensor=np.asarray, from_numpy=np.asarray,
        float32=np.float32, int32=np.int32,
    )
    adapter._autocast = nullcontext
    adapter._lock = threading.Lock()
    adapter._device = "cpu"
    adapter._model = Mock()
    adapter._model.tracker.model.object_score_logit_threshold = 0.0
    return adapter


def _outputs(*objects):
    ids, masks, scores = zip(*objects) if objects else ((), (), ())
    return 0, {"out_obj_ids": ids, "out_binary_masks": masks, "out_probs": scores}


def test_click_prompts_preserve_labels_and_normalize_non_square_frame(backend):
    mask = np.ones((30, 60), dtype=bool)
    backend._model.add_prompt.return_value = _outputs((1, mask, 1.0))
    result = backend.interact(
        "frame-key", lambda: np.zeros((30, 60, 3), np.uint8),
        [[30, 15]], [[12, 6]], None,
    )
    args = backend._model.add_prompt.call_args.kwargs
    backend._model.add_prompt.assert_called_once()
    assert args["obj_id"] == 1 and args["frame_idx"] == 0
    np.testing.assert_allclose(args["points"], [[0.5, 0.5], [0.2, 0.2]])
    np.testing.assert_array_equal(args["point_labels"], [1, 0])
    np.testing.assert_array_equal(result.mask, mask)


@pytest.mark.parametrize("retry_respects_clicks", [True, False])
def test_empty_point_prompt_retries_with_presence_gate_relaxed(backend, retry_respects_clicks):
    model = backend._model
    tracker = model.tracker.model
    mask = np.zeros((30, 60), dtype=bool)
    mask[10:22, 20:40] = True
    mask[6, 12] = not retry_respects_clicks

    def add_prompt(state, **kwargs):
        if tracker.object_score_logit_threshold == 0.0:
            model.reset_state.assert_not_called()
            return _outputs()
        model.reset_state.assert_called_once_with(state)
        assert tracker.object_score_logit_threshold == float("-inf")
        return _outputs((kwargs["obj_id"], mask, 0.8))

    model.add_prompt.side_effect = add_prompt
    result = backend.interact(
        "frame-key", lambda: np.zeros((30, 60, 3), np.uint8),
        [[30, 15]], [[12, 6]], None,
    )

    initial, retry = model.add_prompt.call_args_list
    np.testing.assert_array_equal(initial.kwargs["points"], retry.kwargs["points"])
    np.testing.assert_array_equal(initial.kwargs["point_labels"], retry.kwargs["point_labels"])
    assert tracker.object_score_logit_threshold == 0.0
    if retry_respects_clicks:
        np.testing.assert_array_equal(result.mask, mask)
    else:
        assert not result.mask.any()


def test_point_prompt_restores_presence_gate_when_retry_fails(backend):
    tracker = backend._model.tracker.model
    backend._model.add_prompt.side_effect = [_outputs(), RuntimeError("inference failed")]

    with pytest.raises(RuntimeError, match="inference failed"):
        backend.interact("frame-key", lambda: np.zeros((30, 60, 3), np.uint8), [[30, 15]], [], None)

    assert tracker.object_score_logit_threshold == 0.0


def test_box_uses_native_detector_and_clicks_refine_the_matching_object(backend):
    other = np.zeros((30, 60), dtype=bool)
    other[3:28, 9:28] = True
    seed = np.zeros_like(other)
    seed[3:28, 28:51] = True
    refined = seed.copy()
    refined[3:7] = False
    backend._model.add_prompt.side_effect = [
        _outputs((3, other, 0.99), (17, seed, 0.8)),
        _outputs((3, other, 0.99), (17, refined, 0.9)),
    ]
    result = backend.interact(
        "frame-key", lambda: np.zeros((30, 60, 3), np.uint8),
        [[36, 15]], [[12, 6]], [9, 3, 51, 27],
    )
    detect, refine = backend._model.add_prompt.call_args_list
    np.testing.assert_allclose(detect.kwargs["boxes_xywh"], [[0.15, 0.1, 0.7, 0.8]])
    assert detect.kwargs["text_str"] == "visual"
    assert detect.kwargs["box_labels"] == [1] and "points" not in detect.kwargs
    assert detect.args[0] is refine.args[0]
    assert refine.kwargs["obj_id"] == 17 and "boxes_xywh" not in refine.kwargs
    np.testing.assert_allclose(refine.kwargs["points"], [[0.6, 0.5], [0.2, 0.2]])
    np.testing.assert_array_equal(refine.kwargs["point_labels"], [1, 0])
    np.testing.assert_array_equal(result.mask, refined)


def test_box_only_selects_overlapping_result(backend):
    other = np.zeros((30, 60), dtype=bool)
    other[:, 40:] = True
    seed = np.zeros_like(other)
    seed[2:16, 4:20] = True
    backend._model.add_prompt.return_value = _outputs((3, other, 0.99), (9, seed, 0.75))
    result = backend.interact(
        "frame-key", lambda: np.zeros((30, 60, 3), np.uint8),
        [], [], [4, 2, 20, 16],
    )
    np.testing.assert_array_equal(result.mask, seed)
    backend._model.add_prompt.assert_called_once()


def test_clicks_still_work_when_box_detector_returns_no_match(backend):
    mask = np.ones((30, 60), dtype=bool)
    backend._model.add_prompt.side_effect = [_outputs(), _outputs((1, mask, 1.0))]
    result = backend.interact(
        "frame-key", lambda: np.zeros((30, 60, 3), np.uint8),
        [[30, 15]], [], [9, 3, 51, 27],
    )
    backend._model.reset_state.assert_called_once_with(backend._model.init_state.return_value)
    assert backend._model.add_prompt.call_args.kwargs["obj_id"] == 1
    np.testing.assert_array_equal(result.mask, mask)


def test_empty_refinement_keeps_a_box_seed_that_matches_clicks(backend):
    seed = np.zeros((30, 60), dtype=bool)
    seed[4:25, 22:43] = True
    backend._model.add_prompt.side_effect = [_outputs((9, seed, 0.8)), _outputs()]
    result = backend.interact(
        "frame-key", lambda: np.zeros((30, 60, 3), np.uint8),
        [[30, 15]], [[12, 6]], [19, 3, 46, 27],
    )
    np.testing.assert_array_equal(result.mask, seed)
    backend._model.reset_state.assert_not_called()


def test_text_returns_multiple_nonempty_masks_in_score_order(backend):
    mask = np.array([[True, False], [True, True]])
    backend._model.add_prompt.return_value = _outputs(
        (0, mask, 0.7), (1, ~mask, 0.9), (2, np.zeros_like(mask), 0.95),
    )
    results = backend.interact_text(lambda: np.zeros((2, 2, 3), np.uint8), "red bicycle")
    assert backend._model.add_prompt.call_args.kwargs == {"frame_idx": 0, "text_str": "red bicycle"}
    assert [match.score for match in results] == [0.9, 0.7]
    np.testing.assert_array_equal(results[0].mask, ~mask)


class CpuLogits(np.ndarray):
    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


def test_mask_tracking_seeds_multiple_objects_and_closes_tracker_on_cancel(backend):
    model = backend._model
    model.init_state.return_value = {
        "feature_cache": {}, "orig_height": 2, "orig_width": 3, "num_frames": 4,
    }
    first = np.array([[True, False, False], [True, True, False]])
    second = ~first
    logits = np.where(np.stack([first, second])[:, None], 1, -1).view(CpuLogits)
    closed = []

    def track(*args, **kwargs):
        try:
            yield 1, [17, 35], None, logits, None
            yield 2, [17, 35], None, logits, None
            pytest.fail("The tracker continued after cancellation")
        finally:
            closed.append(True)

    model.tracker.propagate_in_video.side_effect = track
    cancel = threading.Event()
    stream = backend.propagate_multi("frames", 1, {17: first, 35: second}, cancel)
    before_cancel = [next(stream) for _ in range(4)]
    cancel.set()
    assert list(stream) == []
    assert [(frame, obj) for frame, obj, _ in before_cancel] == [(1, 17), (1, 35), (2, 17), (2, 35)]
    np.testing.assert_array_equal(before_cancel[1][2], second)
    seed = model.tracker.add_new_masks.call_args.kwargs
    assert seed["frame_idx"] == 1 and seed["obj_ids"] == [17, 35]
    np.testing.assert_array_equal(seed["masks"], [first, second])
    assert [call.args[1] for call in model._prepare_backbone_feats.call_args_list] == [1, 2]
    assert backend.stats.frames_propagated == 2
    assert closed == [True]


@pytest.mark.parametrize("outcome", ["complete", "cancel", "close", "error"])
def test_propagation_releases_run_state_before_trimming_cuda_cache(backend, outcome):
    class RunTensor:
        pass

    tensors = []

    def allocate():
        tensor = RunTensor()
        tensor.cycle = tensor
        tensors.append(weakref.ref(tensor))
        return tensor

    events = []

    @contextmanager
    def autocast():
        try:
            yield
        finally:
            events.append("autocast exited")

    feature_cache = {"feature": allocate()}
    state = {"feature_cache": feature_cache, "orig_height": 2, "orig_width": 3, "num_frames": 2}
    tracker_state = {"memory": allocate(), "cached_features": feature_cache}
    backend._device = "cuda"
    backend._autocast = autocast
    backend._model.init_state.return_value = state
    backend._model.tracker.init_state.return_value = tracker_state
    mask = np.ones((2, 3), dtype=bool)
    logits = mask[None, None].astype(float).view(CpuLogits)

    def track(*args, **kwargs):
        try:
            yield 0, [1], allocate(), logits, allocate()
            if outcome == "error":
                raise RuntimeError("tracker failed")
            yield 1, [1], allocate(), logits, allocate()
        finally:
            events.append("tracker closed")

    def empty_cache():
        assert events == ["tracker closed", "autocast exited"]
        assert not state and not tracker_state and not feature_cache
        assert all(ref() is None for ref in tensors)
        assert backend._lock.locked()

    backend._model.tracker.propagate_in_video.side_effect = track
    backend._torch.cuda = Mock(memory_allocated=Mock(return_value=0), memory_reserved=Mock(return_value=0),
                              max_memory_allocated=Mock(return_value=0), empty_cache=Mock(side_effect=empty_cache))
    cancel = threading.Event()
    stream = backend.propagate("frames", 0, mask, cancel)
    first, _ = next(stream)
    assert first == 0
    if outcome == "close":
        stream.close()
    elif outcome == "cancel":
        cancel.set()
        assert list(stream) == []
    elif outcome == "error":
        with pytest.raises(RuntimeError, match="tracker failed"):
            next(stream)
    else:
        assert [frame for frame, _ in stream] == [1]
    backend._torch.cuda.empty_cache.assert_called_once()
    assert not backend._lock.locked()
