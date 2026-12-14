"""Per-key token bucket: each request spends a token; tokens refill at a steady rate.

A bucket holds at most `burst` tokens, so a client can send a short burst and then
`per_minute` requests per minute. State lives in this process: several API workers or
servers would each count separately and need a shared store (for example Redis)."""

import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class RateLimiter:
    per_minute: float = 60
    burst: float = 10
    clock: Callable[[], float] = time.monotonic
    _buckets: dict[str, tuple[float, float]] = field(default_factory=dict)  # tokens, t
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        if self.per_minute <= 0 or self.burst < 1:
            raise ValueError("need per_minute > 0 and burst >= 1")

    @classmethod
    def from_env(cls) -> "RateLimiter":
        return cls(
            per_minute=float(os.getenv("EDI_RATE_LIMIT_PER_MINUTE", "60")),
            burst=float(os.getenv("EDI_RATE_LIMIT_BURST", "10")),
        )

    def take(self, key: str) -> int:
        """0 if the request may go ahead, otherwise whole seconds until it may."""
        rate = self.per_minute / 60  # tokens per second
        with self._lock:  # FastAPI runs sync endpoints in several threads
            now = self.clock()
            tokens, last = self._buckets.get(key, (self.burst, now))
            tokens = min(self.burst, tokens + (now - last) * rate)
            if tokens >= 1:
                self._buckets[key] = (tokens - 1, now)
                return 0
            self._buckets[key] = (tokens, now)
            return math.ceil((1 - tokens) / rate)
