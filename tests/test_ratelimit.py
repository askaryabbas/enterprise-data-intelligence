import pytest

from enterprise_data_intelligence.ratelimit import RateLimiter


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_burst_then_wait_then_refill() -> None:
    clock = Clock()
    limiter = RateLimiter(per_minute=60, burst=3, clock=clock)  # 1 token per second
    assert [limiter.take("a") for _ in range(3)] == [0, 0, 0]
    assert limiter.take("a") == 1  # empty: retry after 1 second
    clock.now = 1.0
    assert limiter.take("a") == 0
    clock.now = 100.0
    assert [limiter.take("a") for _ in range(4)] == [0, 0, 0, 1]  # capped at burst


def test_keys_have_separate_buckets() -> None:
    limiter = RateLimiter(per_minute=6, burst=1, clock=Clock())  # 1 token / 10 s
    assert limiter.take("alice") == 0
    assert limiter.take("alice") == 10
    assert limiter.take("bob") == 0


def test_invalid_settings_are_rejected() -> None:
    with pytest.raises(ValueError):
        RateLimiter(per_minute=0)
    with pytest.raises(ValueError):
        RateLimiter(burst=0)
