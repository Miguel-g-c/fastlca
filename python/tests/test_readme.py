"""Every `python` code block of the README of the package runs, and those of the README of the
repository, where the tests run in one."""

import re
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "README.md"
REPOSITORY = PACKAGE.parents[1] / "README.md"
BLOCKS = [
    pytest.param(block, id=f"{readme.parent.name}-{i}")
    for readme in (PACKAGE, REPOSITORY)
    if readme.exists()
    for i, block in enumerate(
        re.findall(
            r"^```python\n(.*?)^```$",
            readme.read_text(encoding="utf-8"),
            flags=re.DOTALL | re.MULTILINE,
        )
    )
]


def test_the_readme_has_python_blocks():
    assert len(BLOCKS) >= 2


@pytest.mark.parametrize("block", BLOCKS)
def test_a_readme_block_runs(block):
    exec(compile(block, "README.md", "exec"), {"__name__": "readme"})  # noqa: S102 - our own README
