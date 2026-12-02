import pytest
import ray


@pytest.fixture(scope="session", autouse=True)
def isolate_redis_password():
    with pytest.MonkeyPatch.context() as env:
        env.delenv("TINYEXP_REDIS_PASSWORD", raising=False)
        yield


@pytest.fixture(scope="session")
def ray_session():
    """
    Initializes Ray for the entire test session and shuts it down afterwards.
    This ensures Ray is started only once, making tests faster and more stable.
    """
    if not ray.is_initialized():
        runtime_env = {
            "working_dir": ".",
            "excludes": ["data/", "tests/", ".git/", ".venv/", "output/", "outputs/", "site/"],
        }
        try:
            # Force a fresh local runtime instead of auto-connecting to a
            # stale cluster address left by an interrupted Ray test run.
            ray.init(address="local", runtime_env=runtime_env)
        except Exception as exc:
            pytest.skip(f"Ray is not available in this environment: {exc}")

    yield

    ray.shutdown()
