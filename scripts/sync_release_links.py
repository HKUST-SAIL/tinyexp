"""Align install-facing source links with the release prepared in pyproject.toml."""

import re
from pathlib import Path

if __name__ == "__main__":
    project = Path("pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version = "v?(\d+\.\d+\.\d+)"$', project, re.MULTILINE)
    if not version:
        message = "Expected a release version in pyproject.toml"
        raise SystemExit(message)
    tag = f"v{version[1]}"

    # Keep line citations, benchmark anchors and reproducible notebooks on their original tags.
    source = re.compile(
        r"(https://github\.com/HKUST-SAIL/tinyexp/blob/)v\d+\.\d+\.\d+"
        r'(?=/tinyexp/examples/(?:[\w/]+_exp\.py|README\.md)[)"])'
    )
    for path in [*Path().glob("README*.md"), *Path("docs").rglob("*.md")]:
        text = path.read_text(encoding="utf-8")
        updated = source.sub(rf"\g<1>{tag}", text)
        if path.name in {"getting-started.md", "getting-started.zh-CN.md"}:
            updated = re.sub(r"--branch v\d+\.\d+\.\d+", f"--branch {tag}", updated)
        if updated != text:
            path.write_text(updated, encoding="utf-8")
            print(f"{path}: {tag}")
