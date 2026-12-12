"""Waiting out rate limits.

Model providers cap how many requests you can send per minute (the Gemini free
tier allows 100 embedding requests a minute, for example). When that happens
they answer HTTP 429 and usually say how long to wait. This helper waits that
long and tries again, a few times, before giving up.
"""

import re
import time
from typing import Callable, TypeVar

T = TypeVar("T")

MAX_WAIT_SECONDS = 60.0


def is_rate_limit(exc: Exception) -> bool:
    """True for "slow down" errors, which pass if we wait. Running out of quota
    or credit (HTTP 402) is not one of them: waiting doesn't bring it back."""
    text = str(exc).lower()
    return "429" in text or "rate limit" in text


def suggested_wait(exc: Exception) -> float | None:
    """The delay the provider asked for, if its message has one ("retry in 20.1s")."""
    match = re.search(r"retry in ([\d.]+)\s*s", str(exc), flags=re.IGNORECASE)
    return float(match.group(1)) if match else None


def call_with_retry(fn: Callable[[], T], *, attempts: int = 5, first_wait: float = 5.0) -> T:
    """Run fn(). On a rate-limit error wait and retry; raise anything else at once."""
    wait = first_wait
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if not is_rate_limit(exc) or attempt == attempts:
                raise
            asked = suggested_wait(exc)
            # A second on top of what was asked, so we don't arrive just too early.
            time.sleep(min(asked + 1.0 if asked else wait, MAX_WAIT_SECONDS))
            wait *= 2
    raise AssertionError("unreachable")
