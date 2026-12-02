from __future__ import annotations

import json
import shutil
import socket
import subprocess
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import psutil
import pytest
import redis

from tinyexp.utils.redis_utils import (
    REDIS_PASSWORD_ENV,
    RayRedisClusterManager,
    RedisClientManager,
    RedisClusterManager,
    RedisClusterStartupError,
    _RayRedisNodeActor,
    wait_for_redis_cluster,
)


class _FakeNodeAffinitySchedulingStrategy:
    def __init__(self, node_id: str, soft: bool) -> None:
        self.node_id = node_id
        self.soft = soft


class _FakeRemoteMethod:
    def __init__(self, fn):  # type: ignore[no-untyped-def]
        self._fn = fn

    def remote(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        return self._fn(*args, **kwargs)


class _FakeRayRedisActor:
    def __init__(self, host: str, captured: dict[str, Any]) -> None:
        self.host = host
        self.stopped = False
        self._captured = captured
        self.start = _FakeRemoteMethod(self._start)
        self.get_db_sizes = _FakeRemoteMethod(self._get_db_sizes)
        self.stop = _FakeRemoteMethod(self._stop)

    def _start(
        self,
        ports: list[int],
        max_memory_per_port: float,
        log_dir: str | None,
        cluster_enabled: bool,
        log_startup: bool,
        password_required: bool,
    ) -> dict[str, Any]:
        self._captured["start_args"].append(
            (list(ports), max_memory_per_port, log_dir, cluster_enabled, log_startup, password_required)
        )
        return {"host": self.host, "ports": list(ports)}

    def _get_db_sizes(self):  # type: ignore[no-untyped-def]
        return {"host": self.host, "dbsizes": {"7000": 1}}

    def _stop(self) -> None:
        self.stopped = True


class _FakeRemoteActorClass:
    def __init__(
        self,
        hosts: list[str],
        actors: list[_FakeRayRedisActor],
        captured: dict[str, Any],
    ) -> None:
        self._hosts = hosts
        self._actors = actors
        self._captured = captured

    def options(self, *, scheduling_strategy):  # type: ignore[no-untyped-def]
        self._captured["strategies"].append(scheduling_strategy)
        return self

    def remote(self):  # type: ignore[no-untyped-def]
        host = self._hosts[len(self._actors)]
        actor = _FakeRayRedisActor(host, self._captured)
        self._actors.append(actor)
        return actor


def _install_fake_ray(
    monkeypatch: pytest.MonkeyPatch,
    *,
    nodes: list[dict[str, Any]],
    actor_hosts: list[str],
) -> tuple[dict[str, Any], list[_FakeRayRedisActor], list[tuple[_FakeRayRedisActor, bool]]]:
    actors: list[_FakeRayRedisActor] = []
    killed: list[tuple[_FakeRayRedisActor, bool]] = []
    captured: dict[str, Any] = {"strategies": [], "start_args": [], "commands": []}

    def fake_remote(**kwargs):  # type: ignore[no-untyped-def]
        captured["remote_kwargs"] = kwargs

        def decorate(_cls):  # type: ignore[no-untyped-def]
            return _FakeRemoteActorClass(actor_hosts, actors, captured)

        return decorate

    monkeypatch.setattr("tinyexp.utils.redis_utils.ray.is_initialized", lambda: True)
    monkeypatch.setattr("tinyexp.utils.redis_utils.ray.nodes", lambda: nodes)
    monkeypatch.setattr("tinyexp.utils.redis_utils.ray.remote", fake_remote)
    monkeypatch.setattr("tinyexp.utils.redis_utils.ray.get", lambda ref: ref)
    monkeypatch.setattr(
        "tinyexp.utils.redis_utils.ray.kill",
        lambda actor, no_restart: killed.append((actor, no_restart)),
    )
    monkeypatch.setattr(
        "tinyexp.utils.redis_utils.NodeAffinitySchedulingStrategy",
        _FakeNodeAffinitySchedulingStrategy,
    )
    return captured, actors, killed


def test_redis_cluster_manager_with_real_redis_on_ray(ray_session) -> None:  # type: ignore[no-untyped-def]
    import ray

    if shutil.which("redis-server") is None:
        pytest.skip("redis-server is not installed")

    redis_actor = ray.remote(num_cpus=1)(RedisClusterManager).remote(ports=[7000, 7001, 7002], max_memory_per_port=0.1)
    if not ray.get(redis_actor.start_redis_cluster.remote()):
        pytest.skip("Failed to start redis cluster (see test output for details)")

    try:
        ray.get(redis_actor.get_redis_memory_info.remote())
    finally:
        ray.get(redis_actor.stop_redis_cluster.remote())


def _free_redis_ports(count: int) -> list[int]:
    """Free data ports whose Redis Cluster bus port (``port + 10000``) is free too."""
    ports: list[int] = []
    for port in range(27100, 29000):
        try:
            for candidate in (port, port + 10000):
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", candidate))
        except OSError:
            continue
        ports.append(port)
        if len(ports) == count:
            return ports
    pytest.skip("no free Redis ports")


@pytest.mark.parametrize("cluster_enabled", [False, True])
def test_redis_password_with_real_redis(monkeypatch: pytest.MonkeyPatch, cluster_enabled: bool) -> None:
    """TINYEXP_REDIS_PASSWORD: servers require it, it stays out of argv, and every TinyExp client sends it."""
    redis_cli = shutil.which("redis-cli")
    if shutil.which("redis-server") is None or redis_cli is None:
        pytest.skip("redis-server/redis-cli is not installed")
    password = '${HOME}p w"x\\密'  # noqa: S105  (literal variable and characters that need quoting in redis.conf)
    monkeypatch.setenv(REDIS_PASSWORD_ENV, password)
    ports = _free_redis_ports(3)

    with RedisClusterManager(
        ports=ports, max_memory_per_port=0.01, cluster_enabled=cluster_enabled, log_startup=False
    ) as manager:
        for process in manager.redis_processes:
            assert password not in " ".join(psutil.Process(process.pid).cmdline())
        with pytest.raises(redis.exceptions.AuthenticationError):
            redis.Redis(port=ports[0]).ping()
        if cluster_enabled:
            RayRedisClusterManager._create_cluster(redis_cli, [{"host": "127.0.0.1", "ports": ports}])
            assert wait_for_redis_cluster("127.0.0.1", ports, timeout_s=10)

        cache = RedisClientManager("127.0.0.1", ports, redis_world_size=2 if cluster_enabled else 1)
        assert cache.redis_clients
        assert cache.safe_set("key", b"value")
        assert cache.safe_get("key") == b"value"


@pytest.mark.parametrize("redis_world_size", [1, 2])
def test_redis_client_manager_connection_mode_follows_world_size(
    monkeypatch: pytest.MonkeyPatch, redis_world_size: int
) -> None:
    """One standalone client per port for a single machine; one cluster client otherwise."""
    connections: list[tuple[str, str, int]] = []

    class FakeRedis:
        def __init__(self, *, host, port, **kwargs) -> None:  # type: ignore[no-untyped-def]
            connections.append(("standalone", host, port))

        def ping(self) -> bool:
            return True

    class FakeRedisCluster:
        def __init__(self, *, startup_nodes, **kwargs) -> None:  # type: ignore[no-untyped-def]
            connections.extend(("cluster", node.host, node.port) for node in startup_nodes)

        def ping(self) -> bool:
            return True

    monkeypatch.setattr("tinyexp.utils.redis_utils.redis.Redis", FakeRedis)
    monkeypatch.setattr("tinyexp.utils.redis_utils.redis.RedisCluster", FakeRedisCluster)

    RedisClientManager(redis_host="10.0.0.1", redis_ports=[7000, 7001], redis_world_size=redis_world_size)

    mode = "standalone" if redis_world_size == 1 else "cluster"
    assert connections == [(mode, "10.0.0.1", 7000), (mode, "10.0.0.1", 7001)]


def test_redis_client_manager_shards_keys_across_standalone_ports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shard_indexes = [RedisClientManager._shard_index_for_key(f"image:{index}", 6) for index in range(600)]
    assert set(shard_indexes) == set(range(6))

    calls: list[tuple[int, str, Any]] = []

    class FakeRedis:
        def __init__(self, *, host, port, **kwargs) -> None:  # type: ignore[no-untyped-def]
            self.port = port

        def ping(self) -> bool:
            return True

        def get(self, key):  # type: ignore[no-untyped-def]
            calls.append((self.port, "get", key))
            return b"cached"

        def set(self, key, value) -> bool:  # type: ignore[no-untyped-def]
            calls.append((self.port, "set", key))
            return True

    monkeypatch.setattr("tinyexp.utils.redis_utils.redis.Redis", FakeRedis)
    manager = RedisClientManager(redis_host="127.0.0.1", redis_ports=[7000, 7001])

    # Integer keys (dataset indexes) map round-robin onto the ports.
    assert manager.safe_get(0) == b"cached"
    assert manager.safe_get(1) == b"cached"
    assert manager.safe_set(0, b"0") is True
    assert manager.safe_set(1, b"1") is True
    assert calls == [(7000, "get", 0), (7001, "get", 1), (7000, "set", 0), (7001, "set", 1)]

    # String and bytes keys are hashed, passed through unchanged, and map stably.
    calls.clear()
    assert manager.safe_set("train:sample:0", b"data") is True
    assert manager.safe_get(b"train:sample:1") == b"cached"
    assert [call[2] for call in calls] == ["train:sample:0", b"train:sample:1"]
    assert manager._redis_client_for_key("train:sample:0") is manager._redis_client_for_key("train:sample:0")


def test_redis_client_manager_safe_operations_ignore_cluster_exceptions() -> None:
    cluster_exception = getattr(redis.exceptions, "RedisClusterException", redis.exceptions.RedisError)

    class BrokenClusterClient:
        def get(self, key: Any) -> None:
            raise cluster_exception()  # type: ignore[misc]

        def set(self, key: Any, value: Any) -> None:
            raise cluster_exception()  # type: ignore[misc]

    manager = RedisClientManager.__new__(RedisClientManager)
    manager.redis_clients = [BrokenClusterClient()]

    assert manager.safe_get("key") is None
    assert manager.safe_set("key", b"value") is False


def test_wait_for_redis_cluster_retries_constructor_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def failing_constructor(**_kwargs: Any) -> None:
        calls.append(True)
        raise redis.exceptions.RedisClusterException("cluster is not reachable")  # noqa: TRY003

    monkeypatch.setattr("tinyexp.utils.redis_utils.redis.RedisCluster", failing_constructor)

    assert wait_for_redis_cluster("10.0.0.1", [7000, 7001, 7002], timeout_s=1.05) is False
    assert len(calls) >= 2


def test_wait_for_redis_cluster_recovers_from_cluster_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    closed = []

    class FakeRedisCluster:
        def __init__(self, **_kwargs: Any) -> None:
            calls.append(True)

        def ping(self) -> None:
            if len(calls) == 1:
                raise redis.exceptions.RedisClusterException("slots are not covered")  # noqa: TRY003

        def set(self, key: str, value: str, ex: int) -> None:
            pass

        def get(self, key: str) -> bytes:
            return b"ok"

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr("tinyexp.utils.redis_utils.redis.RedisCluster", FakeRedisCluster)

    assert wait_for_redis_cluster("10.0.0.1", [7000, 7001, 7002], timeout_s=2) is True
    assert len(calls) == 2
    assert len(closed) == 2


def test_ray_redis_cluster_manager_create_cluster_timeout_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=1.5)

    monkeypatch.setattr("tinyexp.utils.redis_utils.subprocess.run", fake_run)

    with pytest.raises(RedisClusterStartupError, match="cluster create timed out after 1.5s"):
        RayRedisClusterManager._create_cluster(
            "/usr/bin/redis-cli",
            [{"host": "10.0.0.1", "ports": [7000, 7001, 7002]}],
            timeout_s=1.5,
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"ports": []}, "ports must not be empty"),
        ({"ports": [7000, 7000]}, "ports must be unique"),
        ({"ports": [0]}, "Invalid port"),
        ({"ports": [7000], "max_memory_per_port": 0.0}, "max_memory_per_port must be > 0 GB"),
        ({"ports": [55536], "cluster_enabled": True}, "Invalid Redis Cluster bus port 65536.*data port 55536"),
        (
            {"ports": [7000, 17000], "cluster_enabled": True},
            "Redis Cluster data/bus port conflict: data port 7000 derives bus port 17000",
        ),
    ],
)
def test_redis_cluster_manager_rejects_invalid_inputs(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        RedisClusterManager(**{"max_memory_per_port": 1.0, **kwargs})


def test_redis_cluster_manager_accepts_highest_cluster_port_and_converts_gb_to_bytes() -> None:
    RedisClusterManager(ports=[55535], max_memory_per_port=1.0, cluster_enabled=True)

    mgr = RedisClusterManager(ports=[7000], max_memory_per_port=0.5)
    assert mgr.max_memory_per_port_gb == 0.5
    assert mgr.max_memory_per_port_bytes == int(0.5 * (1024**3))


def test_redis_cluster_manager_context_raises_when_redis_server_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tinyexp.utils.redis_utils.shutil.which", lambda _cmd: None)
    with (
        pytest.raises(RedisClusterStartupError, match="redis-server command not found"),
        RedisClusterManager(ports=[7000], max_memory_per_port=0.5),
    ):
        pass


class _FakeProcess:
    def __init__(self, pid: int, events: list[str]) -> None:
        self.pid = pid
        self._events = events

    def poll(self) -> None:
        return None

    def terminate(self) -> None:
        self._events.append(f"terminate-{self.pid}")

    def wait(self, timeout=None) -> int:  # type: ignore[no-untyped-def]
        self._events.append(f"wait-{self.pid}")
        return 0

    def kill(self) -> None:
        self._events.append(f"kill-{self.pid}")


def _patch_redis_server(monkeypatch: pytest.MonkeyPatch, popen: Any, process_id: int, events: list[str]) -> None:
    """Fake ``redis-server`` processes; the client reports ``process_id`` as the server that answered."""

    class FakeStrictRedis:
        def __init__(self, *, port: int, **_kwargs: Any) -> None:
            self.port = port

        def ping(self) -> None:
            pass

        def info(self, section: str) -> dict[str, int]:
            assert section == "server"
            return {"process_id": process_id}

        def shutdown(self, **_kwargs: Any) -> None:
            events.append(f"shutdown-{self.port}")

        def close(self) -> None:
            events.append(f"close-client-{self.port}")

    monkeypatch.setattr("tinyexp.utils.redis_utils.shutil.which", lambda _cmd: "/usr/bin/redis-server")
    monkeypatch.setattr("tinyexp.utils.redis_utils.subprocess.Popen", popen)
    monkeypatch.setattr("tinyexp.utils.redis_utils.redis.StrictRedis", FakeStrictRedis)


def test_redis_cluster_manager_cluster_mode_adds_expected_server_args(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    commands: list[list[str]] = []
    events: list[str] = []

    def fake_popen(command, stdin, stdout, stderr, start_new_session):  # type: ignore[no-untyped-def]
        assert stdin is None
        assert start_new_session is True
        commands.append(command)
        return _FakeProcess(4321, events)

    _patch_redis_server(monkeypatch, fake_popen, process_id=4321, events=events)
    manager = RedisClusterManager(
        ports=[7000],
        max_memory_per_port=0.5,
        host="10.0.0.1",
        log_dir=tmp_path,
        cluster_enabled=True,
    )

    assert manager.start_redis_cluster() is True
    command = commands[0]
    assert command[command.index("--cluster-enabled") + 1] == "yes"
    assert command[command.index("--cluster-announce-ip") + 1] == "10.0.0.1"
    assert command[command.index("--cluster-announce-port") + 1] == "7000"
    assert command[command.index("--cluster-announce-bus-port") + 1] == "17000"
    assert command[command.index("--cluster-config-file") + 1] == "tinyexp-redis-7000.nodes.conf"
    manager.stop_redis_cluster()
    assert events == ["close-client-7000", "terminate-4321", "wait-4321"]


def test_redis_cluster_manager_sends_password_on_stdin(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a password the server reads ``redis-server -`` stdin; without one stdin stays unset."""
    commands: list[tuple[list[str], Any]] = []
    written: list[bytes] = []

    class FakeStdin:
        def write(self, data: bytes) -> None:
            written.append(data)

        def close(self) -> None:
            written.append(b"<closed>")

    def fake_popen(command, stdin, stdout, stderr, start_new_session):  # type: ignore[no-untyped-def]
        commands.append((command, stdin))
        process = _FakeProcess(4321, [])
        process.stdin = FakeStdin()
        return process

    password = 'p w"x\\密'  # noqa: S105  (characters that need quoting in redis.conf)
    monkeypatch.setenv(REDIS_PASSWORD_ENV, password)
    _patch_redis_server(monkeypatch, fake_popen, process_id=4321, events=[])

    assert RedisClusterManager(ports=[7000], max_memory_per_port=0.5).start_redis_cluster() is True

    [(command, stdin)] = commands
    assert stdin is subprocess.PIPE
    # "-" is the first argument after the binary, so redis-server reads the extra config from stdin.
    assert command[:2] == ["/usr/bin/redis-server", "-"]
    assert password not in " ".join(command)
    assert written == [f"requirepass {json.dumps(password, ensure_ascii=False)}\n".encode(), b"<closed>"]


def test_redis_cluster_manager_refuses_external_process_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    _patch_redis_server(monkeypatch, lambda *args, **kwargs: _FakeProcess(4321, events), process_id=9876, events=events)

    manager = RedisClusterManager(ports=[7000], max_memory_per_port=0.5)

    assert manager.start_redis_cluster() is False
    assert isinstance(manager._last_startup_failure, RedisClusterStartupError)
    assert "external process 9876" in str(manager._last_startup_failure)
    # The external Redis is never shut down; only the owned process is stopped.
    assert events == ["close-client-7000", "terminate-4321", "wait-4321"]


def test_redis_cluster_manager_cleans_partial_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    _patch_redis_server(
        monkeypatch, Mock(side_effect=[_FakeProcess(1001, events), OSError()]), process_id=1001, events=events
    )

    manager = RedisClusterManager(ports=[7000, 7001], max_memory_per_port=0.5)

    assert manager.start_redis_cluster() is False
    assert events == ["close-client-7000", "terminate-1001", "wait-1001"]
    assert manager.redis_processes == []
    assert manager.redis_clients == []


def test_ray_redis_cluster_manager_starts_pinned_actors_and_creates_cluster(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured, actors, killed = _install_fake_ray(
        monkeypatch,
        nodes=[
            {"Alive": True, "NodeID": "node-a"},
            {"Alive": False, "NodeID": "node-dead"},
            {"Alive": True, "NodeID": "node-b"},
        ],
        actor_hosts=["10.0.0.1", "10.0.0.2"],
    )

    class FakeRedisCluster:
        def __init__(self, **kwargs: Any) -> None:
            captured["cluster_kwargs"] = kwargs

        def ping(self) -> None:
            pass

        def set(self, key: str, value: str, ex: int) -> None:
            captured.setdefault("readiness_values", {})[key] = value

        def get(self, key: str) -> bytes:
            return b"ok"

        def close(self) -> None:
            pass

    def fake_run(command, check, capture_output, text, **kwargs):  # type: ignore[no-untyped-def]
        captured["commands"].append(command)
        captured["command_kwargs"] = kwargs
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("tinyexp.utils.redis_utils.shutil.which", lambda _cmd: "/usr/bin/redis-cli")
    monkeypatch.setattr("tinyexp.utils.redis_utils.subprocess.run", fake_run)
    monkeypatch.setattr("tinyexp.utils.redis_utils.redis.RedisCluster", FakeRedisCluster)

    manager = RayRedisClusterManager(SimpleNamespace(redis_cluster_ports=[7000, 7001, 7002], redis_cache_max_memory=60))

    startup_host, startup_ports, world_size = manager.start()

    assert captured["remote_kwargs"] == {"num_cpus": 0}
    assert [strategy.node_id for strategy in captured["strategies"]] == [
        "node-a",
        "node-b",
    ]
    assert [strategy.soft for strategy in captured["strategies"]] == [False, False]
    assert captured["start_args"] == [
        ([7000, 7001, 7002], 10.0, None, True, False, False),
        ([7000, 7001, 7002], 10.0, None, True, False, False),
    ]
    assert captured["commands"] == [
        [
            "/usr/bin/redis-cli",
            "--cluster",
            "create",
            "10.0.0.1:7000",
            "10.0.0.1:7001",
            "10.0.0.1:7002",
            "10.0.0.2:7000",
            "10.0.0.2:7001",
            "10.0.0.2:7002",
            "--cluster-replicas",
            "0",
            "--cluster-yes",
        ]
    ]
    assert captured["command_kwargs"] == {"timeout": 30.0, "env": None}
    assert startup_host == "10.0.0.1"
    assert startup_ports == [7000, 7001, 7002]
    assert world_size == 2

    manager.stop()

    assert [actor.stopped for actor in actors] == [True, True]
    assert killed == [(actors[0], True), (actors[1], True)]


def test_ray_redis_cluster_manager_passes_only_auth_requirement_to_actors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(REDIS_PASSWORD_ENV, "secret")
    captured, _actors, _killed = _install_fake_ray(
        monkeypatch,
        nodes=[{"Alive": True, "NodeID": "node-a"}, {"Alive": True, "NodeID": "node-b"}],
        actor_hosts=["10.0.0.1", "10.0.0.2"],
    )

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        captured["commands"].append(command)
        captured["env"] = kwargs["env"]
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("tinyexp.utils.redis_utils.shutil.which", lambda _cmd: "/usr/bin/redis-cli")
    monkeypatch.setattr("tinyexp.utils.redis_utils.subprocess.run", fake_run)
    monkeypatch.setattr(RayRedisClusterManager, "_check_cluster", staticmethod(lambda *args, **kwargs: None))

    RayRedisClusterManager(SimpleNamespace(redis_cluster_ports=[7000, 7001], redis_cache_max_memory=8)).start()

    assert captured["start_args"] == [([7000, 7001], 2.0, None, True, False, True)] * 2
    assert captured["env"]["REDISCLI_AUTH"] == "secret"
    assert "secret" not in captured["commands"][0]


@pytest.mark.parametrize(("node_password", "required"), [("", True), ("node-secret", False)])
def test_ray_redis_actor_rejects_mismatched_auth_before_start(
    monkeypatch: pytest.MonkeyPatch, node_password: str, required: bool
) -> None:
    monkeypatch.setenv(REDIS_PASSWORD_ENV, node_password)
    monkeypatch.setattr("tinyexp.utils.redis_utils._get_node_ip_address", lambda: "10.0.0.2")
    manager = Mock()
    monkeypatch.setattr("tinyexp.utils.redis_utils.RedisClusterManager", manager)

    with pytest.raises(RedisClusterStartupError, match=r"TINYEXP_REDIS_PASSWORD.*10\.0\.0\.2") as error:
        _RayRedisNodeActor().start([7000], 0.1, None, False, False, required)

    assert "node-secret" not in str(error.value)
    manager.assert_not_called()


def test_ray_redis_actor_accepts_a_matching_auth_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(REDIS_PASSWORD_ENV, "secret")
    monkeypatch.setattr("tinyexp.utils.redis_utils._get_node_ip_address", lambda: "10.0.0.2")
    manager = Mock()
    manager.return_value.start_redis_cluster.return_value = True
    monkeypatch.setattr("tinyexp.utils.redis_utils.RedisClusterManager", manager)

    assert _RayRedisNodeActor().start([7000], 0.1, None, False, False, True) == {
        "host": "127.0.0.1",
        "node_host": "10.0.0.2",
        "ports": [7000],
    }
    manager.assert_called_once()


def test_ray_redis_cluster_manager_standalone_starts_on_all_alive_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured, _actors, _killed = _install_fake_ray(
        monkeypatch,
        nodes=[
            {"Alive": True, "NodeID": "node-worker"},
            {"Alive": True, "NodeID": "node-head"},
        ],
        actor_hosts=["127.0.0.1", "127.0.0.1"],
    )
    monkeypatch.setattr(
        "tinyexp.utils.redis_utils.subprocess.run",
        lambda *args, **kwargs: captured["commands"].append(args),
    )

    manager = RayRedisClusterManager(SimpleNamespace(redis_cluster_ports=[7000, 7001], redis_cache_max_memory=10))

    startup_host, startup_ports, world_size = manager.start(cluster_enabled=False)

    assert [strategy.node_id for strategy in captured["strategies"]] == [
        "node-worker",
        "node-head",
    ]
    assert captured["start_args"] == [
        ([7000, 7001], 5.0, None, False, False, False),
        ([7000, 7001], 5.0, None, False, False, False),
    ]
    assert captured["commands"] == []
    assert startup_host == "127.0.0.1"
    assert startup_ports == [7000, 7001]
    assert world_size == 1

    manager.stop()
