"""Writes python/LICENSES_rust.txt: the license of each Rust crate the extension can be built
from, for the targets of the wheels and Windows, as Cargo.lock pins them. With
--check, compares instead and exits 1 when the file is not what the lock file gives.

    python python/wheels/rust_notices.py [--check]

Needs cargo (it runs `cargo tree` and `cargo metadata`, which download the crates' sources).
"""

import hashlib
import json
import pathlib
import subprocess
import sys

PY = pathlib.Path(__file__).resolve().parents[1]
OUT = PY / "LICENSES_rust.txt"
TARGETS = [
    "aarch64-apple-darwin",
    "aarch64-unknown-linux-gnu",
    "x86_64-unknown-linux-gnu",
    "x86_64-pc-windows-msvc",
]
LICENSE_FILES = ("LICENSE", "LICENCE", "COPYING", "NOTICE", "UNLICENSE")


def cargo(*args):
    command = ["cargo", *args, "--locked", "--manifest-path", str(PY / "Cargo.toml")]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def crates():
    """The crates of the lock file that some target builds, without ours (MPL-2.0)."""
    # `cargo tree` for the extension alone: in `cargo metadata` the other crates of the workspace
    # turn on optional dependencies
    tree = ["tree", "-p", "fastlca-python", "--edges", "normal,build", "--prefix", "none"]
    used = set()
    for target in TARGETS:
        for line in cargo(*tree, "--target", target).splitlines():
            name, version = line.split()[:2]
            used.add((name, version.removeprefix("v")))
    meta = json.loads(cargo("metadata", "--format-version", "1"))
    return sorted(
        (p for p in meta["packages"] if p["source"] and (p["name"], p["version"]) in used),
        key=lambda p: (p["name"], p["version"]),
    )


def text():
    lines = [
        "The Rust crates the extension module of fastlca is built from, other than fastlca's",
        "own (MPL-2.0, the LICENSE file), with the license files of their source. Written by",
        "python/wheels/rust_notices.py from Cargo.lock; do not edit.",
    ]
    seen = {}
    for p in crates():
        folder = pathlib.Path(p["manifest_path"]).parent
        files = sorted(
            f for f in folder.iterdir() if f.is_file() and f.name.upper().startswith(LICENSE_FILES)
        )
        if not files:
            sys.exit(f"{p['name']} {p['version']} has no license file in its source")
        lines += [
            "",
            "=" * 78,
            f"{p['name']} {p['version']}",
            f"License: {p['license'] or 'see the file below'}",
        ]
        for f in files:
            body = f.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").rstrip()
            key = hashlib.sha256(body.encode()).hexdigest()
            if key in seen:
                lines += ["", f"{f.name}: the same text as {seen[key]} above."]
            else:
                seen[key] = f"{f.name} of {p['name']} {p['version']}"
                lines += ["", f"{f.name}:", "", body]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    new = text()
    if sys.argv[1:] == ["--check"]:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != new:
            sys.exit(f"{OUT} does not match Cargo.lock: run python python/wheels/rust_notices.py")
        print(f"{OUT.name} matches Cargo.lock")
    else:
        OUT.write_text(new, encoding="utf-8")
        print(f"wrote {OUT}")
