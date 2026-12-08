import pytest

from app.core import ratelimit


@pytest.fixture(autouse=True)
def reset_rate_limit():
    """Each test starts with a clean rate-limit window."""
    ratelimit._limiter._hits.clear()
    yield
    ratelimit._limiter._hits.clear()
