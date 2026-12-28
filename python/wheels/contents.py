"""Fails when a wheel lacks a file it has to carry, or holds one it must not.

    python contents.py WHEEL [--bundled]

--bundled: the wheel brings an OpenBLAS, and so the notices of what is in it.
"""

import sys
import zipfile

names = zipfile.ZipFile(sys.argv[1]).namelist()
bundled = "--bundled" in sys.argv[2:]

needed = ["fastlca/py.typed", "fastlca/_native.pyi"]
needed += ["fastlca/LICENSES_bundled.txt"] if bundled else []
licenses = ("LICENSE", "LICENSE_AMD.txt", "LICENSES_rust.txt")
missing = [n for n in needed if n not in names]
missing += [f for f in licenses if not any(n.endswith(f".dist-info/licenses/{f}") for n in names)]
unexpected = [n for n in names if "__pycache__" in n]
unexpected += [] if bundled else [n for n in names if n.endswith((".dylib", ".dll", ".so.0"))]
if missing or unexpected:
    sys.exit(f"missing {missing}, not expected {unexpected}")
