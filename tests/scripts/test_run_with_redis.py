from __future__ import annotations

import json
import signal
import socket
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import pytest

from tinyexp.cli import run_with_redis
from tinyexp.cli.run_with_redis import build_redis_cfg, main, stop_child_process
from tinyexp.exp_mixins import RedisCfgMixin
from tinyexp.utils.redis_utils import REDIS_PASSWORD_ENV


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _post_register(port: int, host: str, timeout_s: float = 3.0) -> dict[str, object]:
    request = Request(
        f"http://127.0.0.1:{port}/register",
        data=json.dumps({"host": host, "ports": [7000, 7001]}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = build_opener(ProxyHandler({}))
    with opener.open(request, timeout=timeout_s) as response:
        return json.loads(response.read())


def _write_exp_module(directory: Path, name: str = "demo_exp", launcher: str = "mp") -> Path:
    exp_file = directory / f"{name}.py"
    exp_file.write_text(
        "from dataclasses import dataclass, field\n"
        "from tinyexp import TinyExp\n"
        "from tinyexp.exp_mixins import RedisCfgMixin\n"
        "@dataclass\n"
        "class Exp(TinyExp, RedisCfgMixin):\n"
        f"    launcher: str = {launcher!r}\n"
        "    @dataclass\n"
        "    class RedisCfg(RedisCfgMixin.RedisCfg):\n"
        "        redis_cache_max_memory: int = 7\n"
        "    redis_cfg: RedisCfg = field(default_factory=RedisCfg)\n"
    )
    return exp_file


class _FinishedProcess:
    def __init__(self) -> None:
        self.pid = 12345
        self.returncode = 0

    def wait(self, timeout=None) -> int:  # type: ignore[no-untyped-def]
        return self.returncode

    def poll(self) -> int:
        return self.returncode


@pytest.mark.parametrize("exp_name", ["demo_exp.py", "missing_exp.py"])
def test_build_redis_cfg_applies_overrides(tmp_path: Path, exp_name: str) -> None:
    """Overrides apply to the experiment's RedisCfg, or to the default one when the file is missing."""
    _write_exp_module(tmp_path)

    redis_cfg = build_redis_cfg(
        [
            "python",
            str(tmp_path / exp_name),
            "redis_cfg.redis_cluster_ports=[7002]",
            "redis_cfg.redis_cache_enabled=false",
            "redis_cfg.redis_rendezvous_world_size=2",
        ]
    )

    assert redis_cfg.redis_cluster_ports == [7002]
    assert redis_cfg.redis_cache_enabled is False
    assert redis_cfg.redis_rendezvous_world_size == 2
    assert redis_cfg.redis_cache_max_memory == (
        7 if exp_name == "demo_exp.py" else RedisCfgMixin.RedisCfg().redis_cache_max_memory
    )


def test_build_redis_cfg_uses_local_exp_class_over_imported_base(tmp_path: Path, monkeypatch) -> None:
    base_file = tmp_path / "base_exp_module.py"
    base_file.write_text(
        "from dataclasses import dataclass, field\n"
        "from tinyexp import TinyExp\n"
        "from tinyexp.exp_mixins import RedisCfgMixin\n"
        "@dataclass\n"
        "class BaseExp(TinyExp, RedisCfgMixin):\n"
        "    @dataclass\n"
        "    class RedisCfg(RedisCfgMixin.RedisCfg):\n"
        "        redis_cache_max_memory: int = 111\n"
        "    redis_cfg: RedisCfg = field(default_factory=RedisCfg)\n"
    )
    exp_file = tmp_path / "child_exp.py"
    exp_file.write_text(
        "from dataclasses import dataclass, field\n"
        "from base_exp_module import BaseExp as ImportedBaseExp\n"
        "@dataclass\n"
        "class ChildExp(ImportedBaseExp):\n"
        "    @dataclass\n"
        "    class RedisCfg(ImportedBaseExp.RedisCfg):\n"
        "        redis_cache_max_memory: int = 321\n"
        "    redis_cfg: RedisCfg = field(default_factory=RedisCfg)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    redis_cfg = build_redis_cfg(["accelerate", "launch", str(exp_file)])

    assert redis_cfg.redis_cache_max_memory == 321


@pytest.mark.parametrize(
    "wrapper_args",
    [
        # Rendezvous mode needs a non-local master host.
        [],
        ["--node-count", "2", "--node-rank", "2", "--head-addr", "10.0.0.1", "--"],
    ],
)
def test_main_rejects_invalid_topology(tmp_path: Path, wrapper_args: list[str]) -> None:
    exp_file = _write_exp_module(tmp_path)
    overrides = ["redis_cfg.redis_cluster_ports=[7010,7011]"]
    if not wrapper_args:
        overrides.append("redis_cfg.redis_rendezvous_world_size=2")

    assert main([*wrapper_args, "python", str(exp_file), *overrides]) == 2


def test_run_with_redis_appends_connection_overrides_for_torchrun_command(tmp_path: Path, monkeypatch) -> None:
    exp_file = _write_exp_module(tmp_path)
    captured = {}
    # Multi-machine launchers export NODE_RANK=0,1,2,... on every host. When each host only starts its own
    # (unshared) local Redis, world_size is 1 and the inherited NODE_RANK must not trigger the
    # "--node-rank must be < --node-count" guard, which only applies to multi-node cluster mode.
    monkeypatch.setenv("NODE_RANK", "3")

    def fake_start_local_redis(redis_cfg, started_nodes):
        captured["startup_ports"] = list(redis_cfg.redis_cluster_ports)
        return "127.0.0.1", [7012, 7013]

    def fake_popen(args, **kwargs):
        captured["argv"] = args
        captured["popen_kwargs"] = kwargs
        return _FinishedProcess()

    monkeypatch.setattr("tinyexp.cli.run_with_redis.start_local_redis", fake_start_local_redis)
    monkeypatch.setattr("tinyexp.cli.run_with_redis.subprocess.Popen", fake_popen)

    assert (
        main(
            [
                "torchrun",
                "--standalone",
                "--nnodes=1",
                "--nproc_per_node=2",
                str(exp_file),
                "redis_cfg.redis_cluster_ports=[7012,7013]",
                "redis_cfg.redis_cache_enabled=true",
                "redis_cfg.redis_rendezvous_world_size=1",
                "output_root=/tmp/out",
            ]
        )
        == 0
    )

    assert captured["startup_ports"] == [7012, 7013]
    assert captured["argv"][-3:] == [
        "redis_cfg.redis_cluster_host=127.0.0.1",
        "redis_cfg.redis_cluster_ports=[7012,7013]",
        "redis_cfg.redis_rendezvous_world_size=1",
    ]
    assert captured["argv"].count("redis_cfg.redis_cluster_ports=[7012,7013]") == 1
    assert captured["argv"].count("redis_cfg.redis_rendezvous_world_size=1") == 1
    assert captured["argv"].index("--nproc_per_node=2") < captured["argv"].index(str(exp_file))
    assert captured["popen_kwargs"]["start_new_session"] is True


def test_rendezvous_mode_uses_exp_ports(tmp_path: Path, monkeypatch) -> None:
    exp_file = _write_exp_module(tmp_path)
    captured = {}

    def fake_start_rendezvous_redis_cluster(
        redis_cfg,
        *,
        world_size,
        node_rank,
        head_addr,
        rendezvous_port,
        timeout_s,
        lifecycle,
    ):
        captured["world_size"] = world_size
        captured["node_rank"] = node_rank
        captured["head_addr"] = head_addr
        captured["rendezvous_port"] = rendezvous_port
        captured["timeout_s"] = timeout_s
        captured["ports"] = list(redis_cfg.redis_cluster_ports)
        return "10.0.0.1", [7010, 7011]

    def fake_popen(args, **kwargs):
        captured["argv"] = args
        captured["popen_kwargs"] = kwargs
        return _FinishedProcess()

    monkeypatch.setattr(
        "tinyexp.cli.run_with_redis.start_rendezvous_redis_cluster",
        fake_start_rendezvous_redis_cluster,
    )
    monkeypatch.setattr("tinyexp.cli.run_with_redis.subprocess.Popen", fake_popen)

    assert (
        main(
            [
                "--node-count",
                "2",
                "--node-rank",
                "1",
                "--head-addr",
                "10.0.0.1",
                "--rendezvous-port",
                "26380",
                "--wait-timeout",
                "30",
                "--",
                "python",
                str(exp_file),
                "redis_cfg.redis_cluster_host=old",
                "redis_cfg.redis_cluster_ports=[7010,7011]",
                "redis_cfg.redis_rendezvous_world_size=99",
            ]
        )
        == 0
    )
    assert captured["world_size"] == 2
    assert captured["node_rank"] == 1
    assert captured["head_addr"] == "10.0.0.1"
    assert captured["rendezvous_port"] == 26380
    assert captured["timeout_s"] == 30
    assert captured["ports"] == [7010, 7011]
    assert captured["argv"].count("redis_cfg.redis_cluster_host=10.0.0.1") == 1
    assert captured["argv"].count("redis_cfg.redis_cluster_ports=[7010,7011]") == 1
    assert captured["argv"].count("redis_cfg.redis_rendezvous_world_size=2") == 1
    assert "redis_cfg.redis_cluster_host=old" not in captured["argv"]
    assert "redis_cfg.redis_rendezvous_world_size=99" not in captured["argv"]
    assert captured["popen_kwargs"]["start_new_session"] is True


def test_rendezvous_server_reports_cluster_create_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    port = _free_port()
    command_calls: list[dict[str, object]] = []

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        command_calls.append(kwargs)
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(run_with_redis.subprocess, "run", fake_run)
    server = run_with_redis.start_rendezvous_server(
        "127.0.0.1",
        port,
        world_size=2,
        redis_cli_path="/fake/redis-cli",
        timeout_s=1.0,
    )
    assert server is not None

    try:
        assert _post_register(port, "node-a")["status"] == "waiting"
        response = _post_register(port, "node-b")
    finally:
        server.shutdown()
        server.server_close()

    assert response["status"] == "error"
    assert "timed out" in str(response["message"])
    assert len(command_calls) == 1
    assert 0 < float(command_calls[0]["timeout"]) <= 1.0


def test_rendezvous_server_does_not_hold_lock_during_cluster_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    port = _free_port()
    command_started = threading.Event()
    release_command = threading.Event()
    second_response: dict[str, object] = {}

    def slow_run(command, **kwargs):  # type: ignore[no-untyped-def]
        command_started.set()
        assert release_command.wait(timeout=3)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(run_with_redis.subprocess, "run", slow_run)
    monkeypatch.setattr(run_with_redis, "wait_for_redis_cluster", lambda *args, **kwargs: True)
    server = run_with_redis.start_rendezvous_server(
        "127.0.0.1",
        port,
        world_size=2,
        redis_cli_path="/fake/redis-cli",
        timeout_s=5.0,
    )
    assert server is not None

    try:
        assert _post_register(port, "node-a")["status"] == "waiting"
        second_thread = threading.Thread(
            target=lambda: second_response.update(_post_register(port, "node-b", timeout_s=5.0)),
            daemon=True,
        )
        second_thread.start()
        assert command_started.wait(timeout=2)

        third_response = _post_register(port, "node-c", timeout_s=1.0)
        assert third_response["status"] == "waiting"

        release_command.set()
        second_thread.join(timeout=3)
        assert not second_thread.is_alive()
        assert second_response["status"] == "ready"
    finally:
        release_command.set()
        server.shutdown()
        server.server_close()


def test_rendezvous_requires_password_and_passes_it_to_redis_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    password = "sécret"  # noqa: S105  (non-ASCII: the header travels as UTF-8 bytes)
    monkeypatch.setenv(REDIS_PASSWORD_ENV, password)
    port = _free_port()
    cli_env: dict[str, str] = {}
    cli_commands: list[list[str]] = []

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        cli_commands.append(command)
        cli_env.update(kwargs["env"])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(run_with_redis.subprocess, "run", fake_run)
    monkeypatch.setattr(run_with_redis, "wait_for_redis_cluster", lambda *args, **kwargs: True)
    server = run_with_redis.start_rendezvous_server(
        "127.0.0.1", port, world_size=2, redis_cli_path="/fake/redis-cli", timeout_s=5.0
    )
    assert server is not None
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    monkeypatch.delenv("NO_PROXY", raising=False)
    connections: list[tuple[str, int]] = []
    create_connection = socket.create_connection

    def record_connection(address, *args, **kwargs):  # type: ignore[no-untyped-def]
        connections.append(address)
        return create_connection(address, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", record_connection)

    try:
        # Without the password, or with a wrong one, a node is rejected and not registered.
        with pytest.raises(HTTPError) as exc_info:
            _post_register(port, "intruder")
        assert exc_info.value.code == 403
        monkeypatch.setenv(REDIS_PASSWORD_ENV, "wrong")
        assert (
            run_with_redis.register_redis_node(
                head_addr="127.0.0.1", rendezvous_port=port, node_host="intruder", ports=[7000], timeout_s=3
            )
            is None
        )

        monkeypatch.setenv(REDIS_PASSWORD_ENV, password)
        results: list[object] = []
        threads = [
            threading.Thread(
                target=lambda host=host: results.append(
                    run_with_redis.register_redis_node(
                        head_addr="127.0.0.1", rendezvous_port=port, node_host=host, ports=[7000], timeout_s=5
                    )
                ),
            )
            for host in ("node-a", "node-b")
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
    finally:
        server.shutdown()
        server.server_close()

    assert set(connections) == {("127.0.0.1", port)}
    assert len(results) == 2
    assert all(result is not None and result[0] in {"node-a", "node-b"} for result in results)
    [command] = cli_commands
    assert sorted(arg for arg in command if arg.endswith(":7000")) == ["node-a:7000", "node-b:7000"]
    assert password not in command
    assert cli_env["REDISCLI_AUTH"] == password


@pytest.mark.parametrize("child_exit_code", [0, 7])
def test_multi_node_wrapper_cleans_up_immediately_after_child_exit(
    tmp_path: Path,
    monkeypatch,
    child_exit_code: int,
) -> None:
    exp_file = _write_exp_module(tmp_path)
    events: list[str] = []

    class FakeLifecycle:
        def __init__(self) -> None:
            self._started_nodes = [("10.0.0.1", 7010)]

        @property
        def started_nodes(self) -> list[tuple[str, int]]:
            return self._started_nodes

        def close(self) -> None:
            events.append("close")

    class FakeProcess:
        pid = 12345

        def wait(self) -> int:
            events.append("child-exit")
            return child_exit_code

    def fake_start_rendezvous_redis_cluster(*args, **kwargs):
        events.append("redis-start")
        return "10.0.0.1", [7010]

    def fake_popen(*args, **kwargs):
        events.append("child-start")
        return FakeProcess()

    def unexpected_finish_barrier(*args, **kwargs):
        pytest.fail("multi-node wrapper must not wait for a finish barrier after child exit")

    monkeypatch.setattr(run_with_redis, "_RedisLifecycle", FakeLifecycle)
    monkeypatch.setattr(run_with_redis, "start_rendezvous_redis_cluster", fake_start_rendezvous_redis_cluster)
    monkeypatch.setattr(run_with_redis.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(run_with_redis, "wait_for_rendezvous_finish", unexpected_finish_barrier, raising=False)

    exit_code = main(
        [
            "--node-count",
            "2",
            "--node-rank",
            "0",
            "--head-addr",
            "10.0.0.1",
            "--",
            "python",
            str(exp_file),
            "redis_cfg.redis_cluster_ports=[7010]",
        ]
    )

    assert exit_code == child_exit_code
    assert events == ["redis-start", "child-start", "child-exit", "close"]


def test_main_restores_signal_handlers_after_child_exit(tmp_path: Path, monkeypatch) -> None:
    exp_file = _write_exp_module(tmp_path)
    previous_handlers = {
        signal.SIGTERM: signal.getsignal(signal.SIGTERM),
        signal.SIGINT: signal.getsignal(signal.SIGINT),
    }
    monkeypatch.setattr("tinyexp.cli.run_with_redis.subprocess.Popen", lambda *args, **kwargs: _FinishedProcess())

    assert main(["python", str(exp_file), "redis_cfg.redis_cache_enabled=false"]) == 0

    for signum, previous_handler in previous_handlers.items():
        assert signal.getsignal(signum) is previous_handler


def test_redis_lifecycle_closes_only_owned_resources_once(monkeypatch) -> None:
    events: list[str] = []

    class FakeManager:
        def __init__(self, *, ports, host, **_kwargs):  # type: ignore[no-untyped-def]
            self.host = host
            self.ports = list(ports)

        def start_redis_cluster(self) -> bool:
            events.append("start-manager")
            return True

        def stop_redis_cluster(self) -> None:
            events.append("stop-manager")

    class FakeServer:
        def shutdown(self) -> None:
            events.append("shutdown-server")

        def server_close(self) -> None:
            events.append("close-server")

    monkeypatch.setattr(run_with_redis, "RedisClusterManager", FakeManager)
    lifecycle = run_with_redis._RedisLifecycle()

    assert lifecycle.start_nodes(
        host="127.0.0.1",
        ports=[7010, 7011],
        max_memory_per_port=1.0,
        cluster_enabled=False,
    )
    lifecycle.own_rendezvous_server(FakeServer())
    assert lifecycle.started_nodes == [("127.0.0.1", 7010), ("127.0.0.1", 7011)]

    lifecycle.close()
    lifecycle.close()

    assert events == ["start-manager", "shutdown-server", "close-server", "stop-manager"]


def test_stop_child_process_signals_process_group_and_kills_on_timeout(
    monkeypatch,
) -> None:
    calls = []

    class HangingProcess:
        pid = 24680

        def poll(self):  # type: ignore[no-untyped-def]
            return None

        def wait(self, timeout=None):  # type: ignore[no-untyped-def]
            raise subprocess.TimeoutExpired("child", timeout)

        def send_signal(self, signum):  # type: ignore[no-untyped-def]
            calls.append(("send_signal", signum))

        def kill(self):  # type: ignore[no-untyped-def]
            calls.append(("kill", signal.SIGKILL))

    def fake_killpg(pid, signum):  # type: ignore[no-untyped-def]
        calls.append((pid, signum))

    monkeypatch.setattr(run_with_redis.os, "killpg", fake_killpg)

    stop_child_process(HangingProcess(), signal.SIGTERM, timeout_s=0)

    assert calls == [(24680, signal.SIGTERM), (24680, signal.SIGKILL)]


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_handle_signal_stops_child_and_closes_lifecycle(signum: int, monkeypatch) -> None:
    calls: list[object] = []
    child = object()

    class FakeLifecycle:
        def close(self) -> None:
            calls.append("close-lifecycle")

    monkeypatch.setattr(run_with_redis, "CHILD_PROCESS", child)
    monkeypatch.setattr(run_with_redis, "REDIS_LIFECYCLE", FakeLifecycle())
    monkeypatch.setattr(
        run_with_redis,
        "stop_child_process",
        lambda process, received_signum: calls.append((process, received_signum)),
    )

    with pytest.raises(SystemExit, match=str(128 + signum)) as exc_info:
        run_with_redis.handle_signal(signum, None)

    assert exc_info.value.code == 128 + signum
    assert calls == [(child, signum), "close-lifecycle"]


@pytest.mark.parametrize(
    ("launcher_default", "extra", "rejected"),
    [("ray", [], True), ("mp", ["launcher=ray"], True), ("ray", ["launcher=mp"], False)],
)
def test_main_rejects_launcher_ray_before_starting_redis(
    tmp_path: Path, monkeypatch, capsys, launcher_default: str, extra: list[str], rejected: bool
) -> None:
    _write_exp_module(tmp_path, "ray_default_exp", launcher=launcher_default)
    monkeypatch.chdir(tmp_path)
    started: list[str] = []
    monkeypatch.setattr(run_with_redis, "start_local_redis", lambda *a, **k: started.append("redis") or None)
    monkeypatch.setattr("tinyexp.cli.run_with_redis.subprocess.Popen", lambda *args, **kwargs: _FinishedProcess())

    code = main(["python", "-m", "ray_default_exp", *extra])

    if rejected:
        assert code == 2
        assert started == []
        assert "launcher=ray" in capsys.readouterr().err
    else:
        assert started == ["redis"]


@pytest.mark.parametrize(
    "command",
    [
        ["python", "-m", "cwd_exp"],
        ["torchrun", "--nproc-per-node=2", "-m", "cwd_exp", "launcher=mp"],
        ["accelerate", "launch", "--cpu", "-m", "cwd_exp", "launcher=mp"],
        ["python", "-m", "torch.distributed.run", "--nproc-per-node=2", "-m", "cwd_exp"],
    ],
)
def test_build_redis_cfg_resolves_module_like_python_m(tmp_path: Path, monkeypatch, command: list[str]) -> None:
    # ``python -m`` (also run by torchrun/accelerate for ``-m``) puts the current directory on sys.path.
    _write_exp_module(tmp_path, "cwd_exp")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p not in ("", ".", str(tmp_path))])

    assert build_redis_cfg(command).redis_cache_max_memory == 7
