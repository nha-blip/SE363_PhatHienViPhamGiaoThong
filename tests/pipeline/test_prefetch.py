from contextlib import closing
from threading import Event, Thread, current_thread

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
from scripts.run_red_light_pipeline import prefetch_frames


def test_prefetch_matches_plain_generator():
    def frames():
        for index in range(0, 14, 2):
            if index == 4:
                yield 0.2, index, None, "quality gap"
            else:
                yield index / 20, index, np.full((2, 3, 3), index, dtype=np.uint8), None

    with closing(prefetch_frames(frames(), maxsize=2)) as prefetched:
        for expected, actual in zip(frames(), prefetched, strict=True):
            assert (actual[0], actual[1], actual[3]) == (expected[0], expected[1], expected[3])
            if expected[2] is None:
                assert actual[2] is None
            else:
                np.testing.assert_array_equal(actual[2], expected[2])
        with pytest.raises(StopIteration):
            next(prefetched)


def test_prefetch_propagates_producer_error_after_buffered_frames():
    frame = (0.0, 0, None, "quality gap")
    error = ValueError("decode failed")

    def frames():
        yield frame
        raise error

    with closing(prefetch_frames(frames())) as prefetched:
        assert next(prefetched) is frame
        with pytest.raises(ValueError, match="decode failed") as caught:
            next(prefetched)
        assert caught.value is error


def test_prefetch_early_stop_joins_producer_with_full_queue():
    queue_full = Event()
    source_closed = Event()
    workers = []

    def frames():
        workers.append(current_thread())
        try:
            yield 0.0, 0, None, "first"
            yield 0.1, 1, None, "buffered"
            queue_full.set()
            yield 0.2, 2, None, "pending"
        finally:
            source_closed.set()

    def read_one():
        with closing(prefetch_frames(frames(), maxsize=1)) as prefetched:
            next(prefetched)
            queue_full.wait(timeout=2)

    consumer = Thread(target=read_one, daemon=True)
    consumer.start()
    consumer.join(timeout=5)

    assert queue_full.is_set()
    assert not consumer.is_alive()
    assert source_closed.is_set()
    assert len(workers) == 1
    assert not workers[0].is_alive()
