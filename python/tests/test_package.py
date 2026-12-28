"""What the installed package says about itself."""

import importlib.metadata
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import fastlca


def test_the_version_is_the_one_of_the_installed_distribution():
    # the extension carries the version it was built with: a stale build differs
    assert fastlca.__version__ == importlib.metadata.version("fastlca")


def test_the_type_stubs_match_the_module(tmp_path):
    # names, parameters and defaults of _native.pyi against the extension
    pytest.importorskip("mypy")
    # (in tmp_path, where mypy writes its cache)
    out = subprocess.run(
        [sys.executable, "-m", "mypy.stubtest", "fastlca._native"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert out.returncode == 0, out.stdout + out.stderr


def test_a_strict_type_check_of_a_user_script_passes(tmp_path):
    pytest.importorskip("mypy")
    script = tmp_path / "user.py"
    script.write_text(
        "import fastlca\n\nversion: str = fastlca.__version__\nf: fastlca.Factorized\n"
    )
    out = subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", str(script)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert out.returncode == 0, out.stdout + out.stderr


def test_the_distribution_carries_the_license_notices():
    names = {path.name for path in importlib.metadata.files("fastlca") or ()}
    assert {"LICENSE", "LICENSE_AMD.txt", "LICENSES_rust.txt"} <= names


def test_the_notice_of_amd_is_the_one_in_the_source():
    # in a source tree only: the terms cover the port, and the binary has to carry them
    source = Path(__file__).resolve().parents[2] / "crates" / "solver" / "src" / "amd.rs"
    if not source.exists():
        pytest.skip("needs the source tree")
    text = source.read_text(encoding="utf-8")
    comment = text[text.index("// AMD, Copyright") : text.index("#![forbid(unsafe_code)]")]
    terms = "\n".join(line.removeprefix("//").removeprefix(" ") for line in comment.splitlines())
    notice = Path(__file__).resolve().parents[1] / "LICENSE_AMD.txt"
    assert terms.strip() in notice.read_text(encoding="utf-8")


def test_the_rust_notices_match_the_lock_file():
    # in a source tree with cargo only: the crates of Cargo.lock against LICENSES_rust.txt
    script = Path(__file__).resolve().parents[1] / "wheels" / "rust_notices.py"
    if shutil.which("cargo") is None or not script.exists():
        pytest.skip("needs cargo and the source tree")
    out = subprocess.run(
        [sys.executable, str(script), "--check"], capture_output=True, text=True, check=False
    )
    assert out.returncode == 0, out.stdout + out.stderr


def test_every_public_function_and_class_has_a_docstring():
    names = [name for name in fastlca.__all__ if not name.startswith("__")]
    assert not [name for name in names if not getattr(fastlca, name).__doc__]
