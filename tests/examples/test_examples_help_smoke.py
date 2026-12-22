"""Keep the bundled examples runnable and every documented command truthful.

- Every example answers ``mode=help`` from a clean directory (first-run reliability).
- Every example starts with a run header (``Modes`` / ``Run`` / ``Env`` / ``Needs``), and every mode it lists is
  handled by the experiment.
- Every command in a run header and in the user docs (README, SKILL, docs/) is checked statically:
  overrides for a bundled example are composed with Hydra (unknown keys and bad types fail) and
  ``tinyexp-run-with-*`` arguments are parsed with the tool's own argument parser, which must be a project script.
"""

import ast
import importlib
import inspect
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize
from hydra.core.config_store import ConfigStore

from scripts.mirror_docs_media import HUB, LEGACY, MEDIA

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = PROJECT_ROOT / "tinyexp" / "examples"
EXAMPLE_PATHS = {
    ".".join(path.relative_to(EXAMPLES_DIR).with_suffix("").parts): path
    for path in sorted(EXAMPLES_DIR.rglob("*_exp.py"))
}
HEADER_KEYS = ("Modes", "Run", "Env", "Needs")
USER_DOCS = [
    *sorted(PROJECT_ROOT.glob("README*.md")),
    EXAMPLES_DIR / "README.md",
    PROJECT_ROOT / "SKILL.md",
    *sorted((PROJECT_ROOT / "docs").rglob("*.md")),
]
CLI_TOOLS = {
    "tinyexp-run-with-ray-cluster": "tinyexp.cli.run_with_ray_cluster",
    "tinyexp-run-with-redis": "tinyexp.cli.run_with_redis",
}
_EXAMPLE_TOKEN = re.compile(r"^tinyexp(?:\.examples\.((?:\w+\.)*\w+_exp)|/examples/((?:\w+/)*\w+_exp)\.py)$")


def _run_help(module: str, cwd: Path, *overrides: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(PROJECT_ROOT) if not existing_pythonpath else f"{PROJECT_ROOT}{os.pathsep}{existing_pythonpath}"
    )
    env.setdefault("HYDRA_FULL_ERROR", "1")
    env.setdefault("WANDB_MODE", "disabled")
    env.setdefault("WANDB_SILENT", "true")
    return subprocess.run(  # noqa: S603
        [sys.executable, "-m", f"tinyexp.examples.{module}", "mode=help", *overrides],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _header(example: str) -> dict[str, list[str]]:
    """Return ``{key: lines}`` for the run header block (``Key : value`` lines plus indented continuations)."""
    doc = ast.get_docstring(ast.parse(EXAMPLE_PATHS[example].read_text())) or ""
    sections: dict[str, list[str]] = {}
    current = None
    for line in doc.splitlines():
        match = re.match(r"^(\w+)\s*:(.*)$", line)
        if match and match.group(1) in HEADER_KEYS:
            current = match.group(1)
            sections[current] = [match.group(2).strip()] if match.group(2).strip() else []
        elif current and line.startswith(" "):
            sections[current].append(line.strip())
        elif sections and not line.strip():
            break  # the header is one contiguous block
    return sections


def _shell_segments(command: str) -> list[list[str]]:
    """Split one logical shell line into token lists at ``&&``, ``||`` and ``;``; comments are dropped."""
    return [tokens for part in re.split(r"\s(?:&&|\|\||;)\s", command) if (tokens := shlex.split(part, comments=True))]


def _doc_commands() -> list[tuple[str, list[str]]]:
    """Return ``(location, tokens)`` for documented commands that use a bundled example or a TinyExp CLI tool."""
    found = []
    for path in USER_DOCS:
        in_block, logical, start = False, "", 0
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if line.lstrip().startswith("```"):
                in_block, logical = not in_block, ""
                continue
            if not in_block:
                continue
            start = start if logical else number
            if line.rstrip().endswith("\\"):
                logical += line.rstrip()[:-1] + " "
                continue
            command, logical = logical + line, ""
            for tokens in _shell_segments(command):
                if any(_EXAMPLE_TOKEN.match(t) or t in CLI_TOOLS for t in tokens):
                    found.append((f"{path.relative_to(PROJECT_ROOT)}:{start}", tokens))
    return found


def _example_and_overrides(tokens: list[str]) -> tuple[str, list[str]]:
    """Return ``(example, overrides)`` for the bundled example started by ``tokens``, or ``("", [])``."""
    for index, token in enumerate(tokens):
        match = _EXAMPLE_TOKEN.match(token)
        if match:
            overrides = [t for t in tokens[index + 1 :] if "=" in t and not t.startswith("-")]
            return (match[1] or match[2]).replace("/", "."), overrides
    return "", []


def _exp_class(example: str) -> type:
    module = importlib.import_module(f"tinyexp.examples.{example}")
    source = EXAMPLE_PATHS[example].read_text()
    entry = re.search(r'^if __name__ == "__main__":\s+(\w+)\.main\(\)', source, re.MULTILINE)
    assert entry, f"{example}: expected a call to the experiment class's main()"
    return getattr(module, entry[1])


def _compose(example: str, overrides: list[str]) -> None:
    """Compose the example's config with ``overrides`` exactly as its CLI would; raises on unknown keys/bad types."""
    config_name = f"_command_check_{example}"
    ConfigStore.instance().store(name=config_name, node=_exp_class(example)())
    with initialize(version_base=None):
        compose(config_name=config_name, overrides=overrides)


def _check_command(tokens: list[str]) -> None:
    for position, token in enumerate(tokens):
        if token in CLI_TOOLS:
            importlib.import_module(CLI_TOOLS[token]).parse_args(tokens[position + 1 :])
    example, overrides = _example_and_overrides(tokens)
    if example and (example not in EXAMPLE_PATHS or overrides != ["mode=help"]):
        _compose(example, overrides)  # The subprocess test already runs plain help for discovered examples.


@pytest.mark.parametrize("module", EXAMPLE_PATHS)
def test_example_help_succeeds_in_clean_directory(module: str, tmp_path: Path) -> None:
    result = _run_help(module, tmp_path)

    assert result.returncode == 0, result.stderr
    output = f"{result.stdout}\n{result.stderr}"
    assert "-------- Configurations --------" in output
    assert f"exp_class: tinyexp.examples.{module}.{_exp_class(module).__name__}" in output


@pytest.mark.parametrize("example", EXAMPLE_PATHS)
def test_example_run_header(example: str) -> None:
    header = _header(example)
    assert set(HEADER_KEYS) <= set(header), f"{example} header has {sorted(header)}"
    assert all(header[key] for key in HEADER_KEYS)
    assert any(f"-m tinyexp.examples.{example} mode=help" in line for line in header["Run"])

    for line in header["Run"]:
        for tokens in _shell_segments(line):
            assert _example_and_overrides(tokens)[0] == example, f"{example} header runs something else: {tokens}"
            _check_command(tokens)

    source = EXAMPLE_PATHS[example].read_text()
    exp_class = _exp_class(example)
    if "run" not in exp_class.__dict__:
        source = inspect.getsource(exp_class.run)
    modes = [m.strip() for m in header["Modes"][0].split("(")[0].split("|")]
    assert "help" in modes
    for mode in modes:
        if mode != "help":
            assert re.search(rf'self\.mode\s*[!=]=\s*"{mode}"', source), f"{example}: mode {mode!r} not handled"


def test_example_catalog_links_to_all_experiments() -> None:
    catalog = (EXAMPLES_DIR / "README.md").read_text()
    links = re.findall(r"\]\(([^)]+_exp\.py)\)", catalog)
    assert {EXAMPLES_DIR / link for link in links} == set(EXAMPLE_PATHS.values())


def test_documentation_assets_are_used() -> None:
    assets = PROJECT_ROOT / "docs" / "assets"
    remote = set()
    # Published PyPI descriptions still load these URLs even if current docs stop linking to them.
    pages = {"task-gallery.svg", "gaussian-splat-duck.png", "gaussian-splat-training.gif"}
    referenced = set()
    for page in USER_DOCS:
        for link in re.findall(r"""(?m)(?:^image: |\]\(|(?:src|href)=["'])([^\s"')?#]+)""", page.read_text()):
            if link.startswith(HUB) and "/docs/" in link:
                remote.add(link)
            elif link.startswith("https://hkust-sail.github.io/tinyexp/assets/"):
                pages.add(link.split("/assets/", 1)[1])
            elif "assets/" in link and "://" not in link:
                target = (page.parent / link).resolve()
                if assets in target.parents:
                    referenced.add(target)

    published = {
        path
        for path in assets.rglob("*")
        if path.is_file() and path.suffix != ".tape" and not path.name.startswith(".")
    }
    assert remote == set(MEDIA)
    mirrored = {url.rsplit("/", 1)[1] for url in (*MEDIA, *LEGACY)}
    assert len(mirrored) == len(MEDIA) + len(LEGACY)
    assert not mirrored.intersection(path.name for path in published)
    assert published == referenced | {assets / name for name in pages - mirrored}


def test_user_docs_contain_checked_commands() -> None:
    """Guard against the doc scan silently finding nothing (e.g. after a docs restructure)."""
    locations = {location.split(":")[0] for location, _ in _doc_commands()}

    assert {
        "README.md",
        "README.zh-CN.md",
        "README.pypi.md",
        "tinyexp/examples/README.md",
        "SKILL.md",
        "docs/running-modes.md",
        "docs/experiments/image-understanding/vit_tp.md",
    } <= locations


def _unique_doc_commands() -> list[tuple[str, list[str]]]:
    commands = {}
    for location, tokens in _doc_commands():
        example, overrides = _example_and_overrides(tokens)
        cli_args = tuple(tuple(tokens[i:]) for i, token in enumerate(tokens) if token in CLI_TOOLS)
        commands.setdefault((example, tuple(overrides), cli_args), (location, tokens))
    return list(commands.values())


@pytest.mark.parametrize(
    "location, tokens", _unique_doc_commands(), ids=lambda value: value if isinstance(value, str) else ""
)
def test_documented_command_is_valid(location: str, tokens: list[str]) -> None:
    try:
        _check_command(tokens)
    except SystemExit as error:  # argparse reports invalid CLI arguments by exiting
        pytest.fail(f"{location}: invalid arguments for {tokens[0]!r}: exit {error.code}")


def test_help_applies_overrides_and_writes_only_under_output_root(tmp_path: Path) -> None:
    """Overrides are printed; a stale ``./output`` (e.g. a broken symlink) must not break runs that set
    ``output_root``, and nothing else is written to the working directory."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    (cwd / "output").symlink_to(tmp_path / "missing-target")

    result = _run_help(
        "mnist_exp",
        cwd,
        f"output_root={tmp_path / 'out'}",
        "dataloader_cfg.train_batch_size_per_device=16",
        "ray_cfg.ray_num_worker=1",
        "wandb_cfg.enable_wandb=true",
        "trackio_cfg.enable_trackio=true",
        "swanlab_cfg.enable_swanlab=true",
    )

    assert result.returncode == 0, result.stderr
    assert [path.name for path in cwd.iterdir()] == ["output"]
    output = f"{result.stdout}\n{result.stderr}"
    assert re.search(r"train_batch_size_per_device:\s*16\b", output)
    assert re.search(r"ray_num_worker:\s*1\b", output)
    for tracker in ("wandb", "trackio", "swanlab"):
        assert re.search(rf"enable_{tracker}:\s*true\b", output)


def test_cli_tools_are_project_scripts() -> None:
    pyproject = (PROJECT_ROOT / "pyproject.toml").read_text()

    for tool, module in CLI_TOOLS.items():
        assert f'{tool} = "{module}:cli"' in pyproject
