import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
import scripts.run_red_light_pipeline as P


def scene(seed):
    """Coarse random pattern: survives the 160x96 downscale like real scene structure (pixel noise would average out)."""
    import cv2
    rng = np.random.default_rng(seed)
    small = (rng.random((24, 40, 3)) * 255).astype(np.uint8)
    return cv2.resize(small, (640, 360), interpolation=cv2.INTER_NEAREST)


def test_same_view_with_a_vehicle_still_matches_and_another_view_does_not():
    ref = scene(0)
    P.REFERENCE["image"] = ref
    occluded = ref.copy()
    occluded[150:300, 200:420] = 90  # a bus covering a large block of cells
    assert P.view_match(ref) == 1.0
    assert P.view_match(occluded) >= P.VIEW_MIN_MATCH
    assert P.view_match(scene(1)) < P.VIEW_MIN_MATCH


def test_reference_cells_follow_a_new_reference_image():
    P.REFERENCE["image"] = scene(0)
    P.view_match(scene(0))
    P.REFERENCE["image"] = scene(1)
    assert P.view_match(scene(1)) == 1.0
