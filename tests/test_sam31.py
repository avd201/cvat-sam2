"""Exercise the SAM 3.1 adapter against the pinned predictor's shapes and call contract."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import sys
import threading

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
    return adapter


def test_image_prompts_preserve_click_labels_and_normalize_box_corners(backend):
    mask = np.ones((30, 60), dtype=bool)
    backend._model.add_prompt.return_value = (0, {"out_binary_masks": [mask], "out_probs": [1.0]})
    result = backend.interact(
        "frame-key", lambda: np.zeros((30, 60, 3), np.uint8),
        [[30, 15]], [[12, 6]], [0, 0, 60, 30],
    )
    args = backend._model.add_prompt.call_args.kwargs
    assert args["obj_id"] == 1 and args["frame_idx"] == 0
    np.testing.assert_allclose(args["points"], [[0, 0], [1, 1], [0.5, 0.5], [0.2, 0.2]])
    np.testing.assert_array_equal(args["point_labels"], [2, 3, 1, 0])
    np.testing.assert_array_equal(result.mask, mask)


def test_text_returns_multiple_nonempty_masks_in_score_order(backend):
    mask = np.array([[True, False], [True, True]])
    backend._model.add_prompt.return_value = (0, {
        "out_binary_masks": [mask, ~mask, np.zeros_like(mask)], "out_probs": [0.7, 0.9, 0.95],
    })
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
