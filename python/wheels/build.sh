#!/bin/bash
# Builds the wheel of one platform from the committed tree (HEAD), then installs it in a
# fresh environment and runs the tests and check.py. See README.md beside this file.
#
#   python/wheels/build.sh macos OUT           on a Mac with Apple silicon
#   python/wheels/build.sh linux-aarch64 OUT   in Docker
#   python/wheels/build.sh linux-x86_64 OUT    in Docker
#   python/wheels/build.sh windows OUT         in Git Bash on Windows, x86-64
set -euo pipefail

# The OpenBLAS a wheel bundles: on Linux built from source, on Windows the release archive
# (windows.sh). The hash is the one of the source.
OPENBLAS_VERSION=${OPENBLAS_VERSION:-0.3.34}
OPENBLAS_SHA256=${OPENBLAS_SHA256:-cd7e129868320cc2d033afa920e31202dfe0b8066a5b66661900ccc0f197dfed}
MATURIN_VERSION=1.16.0
# the wheel package, which adds the notices to a repaired wheel
WHEEL_VERSION=0.48.0
# the manylinux image the wheels were last built and tested with
MANYLINUX_TAG=${MANYLINUX_TAG:-2026.12.09-1}
# the Python the Linux wheels are tested with
TEST_IMAGE=${TEST_IMAGE:-python:3.12.16-slim-trixie}
# the Python of the macOS and Windows build and test
PYTHON=${PYTHON:-python3}

usage() { echo "usage: $0 macos|linux-aarch64|linux-x86_64|windows OUT" >&2; exit 2; }
[ $# -eq 2 ] || usage
platform=$1
mkdir -p "$2"
out=$(cd "$2" && pwd)
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)

# Only what the wheel is built from, as committed: never a database of
# benchmarks/data/, never a file left in the tree.
work=$(mktemp -d "${TMPDIR:-/tmp}/fastlca-wheel.XXXXXX")
mkdir "$work/src" "$work/dist"
git -C "$repo" archive --format=tar HEAD Cargo.toml Cargo.lock rust-toolchain.toml LICENSE crates python integrations/openlca benchmarks/solvers | tar -x -C "$work/src"
if [ -n "$(find "$work/src" -name data -o -name third_party)" ]; then
    echo "the build context holds a data or third_party path" >&2
    exit 1
fi
echo "building $(git -C "$repo" rev-parse --short HEAD) in $work"

# The tests of the package and check.py, in a fresh environment of $1 (a python).
test_in_venv() {
    "$1" -m venv "$2"
    local python=$2/bin/python
    [ -e "$python" ] || python=$2/Scripts/python # Windows
    "$python" -m pip install -q --upgrade pip
    "$python" -m pip install -q "$3" numpy scipy pytest threadpoolctl mypy
    # (from the venv: nothing is written beside the tests)
    (cd "$2" && PYTHONDONTWRITEBYTECODE=1 "$python" -m pytest -p no:cacheprovider -q -rs "$4/tests")
    (cd "$2" && "$python" "$4/wheels/check.py")
}

case "$platform" in
    macos)
        [ "$(uname -s)-$(uname -m)" = "Darwin-arm64" ] || { echo "macos builds on a Mac with Apple silicon" >&2; exit 1; }
        "$PYTHON" -m venv "$work/tools"
        "$work/tools/bin/pip" install -q --upgrade pip
        "$work/tools/bin/pip" install -q "maturin==$MATURIN_VERSION"
        "$work/tools/bin/python" "$work/src/python/wheels/rust_notices.py" --check
        (cd "$work/src/python" && CARGO_TARGET_DIR="$work/target" "$work/tools/bin/maturin" build --release --locked --out "$work/dist")
        wheel=$(echo "$work"/dist/*.whl)
        # Accelerate and the system libraries only: nothing to bundle
        so=$(cd "$work" && unzip -o -q "$wheel" 'fastlca/_native*.so' -d unpacked && echo "$work"/unpacked/fastlca/_native*.so)
        if otool -L "$so" | tail -n +2 | grep -vF "$(otool -D "$so" | tail -1)" | grep -vE '^\s+(/System/Library/|/usr/lib/)'; then
            echo "the extension links a library outside the system" >&2
            exit 1
        fi
        "$work/tools/bin/python" "$work/src/python/wheels/contents.py" "$wheel"
        test_in_venv "$PYTHON" "$work/test" "$wheel" "$work/src/python"
        ;;
    linux-aarch64 | linux-x86_64)
        arch=${platform#linux-}
        docker_platform=linux/$([ "$arch" = aarch64 ] && echo arm64 || echo amd64)
        docker run --rm --platform "$docker_platform" -v "$work/src:/src:ro" -v "$work/dist:/out" \
            -e OPENBLAS_VERSION="$OPENBLAS_VERSION" -e OPENBLAS_SHA256="$OPENBLAS_SHA256" -e MATURIN_VERSION="$MATURIN_VERSION" -e WHEEL_VERSION="$WHEEL_VERSION" \
            "quay.io/pypa/manylinux_2_28_$arch:$MANYLINUX_TAG" bash /src/python/wheels/linux.sh
        wheel=$(echo "$work"/dist/*.whl)
        docker run --rm --platform "$docker_platform" -v "$work/src/python:/python:ro" -v "$work/dist:/dist:ro" "$TEST_IMAGE" \
            bash -c "$(declare -f test_in_venv); set -euo pipefail; test_in_venv python /venv /dist/$(basename "$wheel") /python"
        ;;
    windows)
        "$PYTHON" -m venv "$work/tools"
        export PATH="$work/tools/Scripts:$PATH"
        python -m pip install -q --upgrade pip
        python -m pip install -q "maturin==$MATURIN_VERSION"
        python "$work/src/python/wheels/rust_notices.py" --check
        OPENBLAS_VERSION="$OPENBLAS_VERSION" WHEEL_VERSION="$WHEEL_VERSION" \
            bash "$work/src/python/wheels/windows.sh" "$work/src" "$work" "$work/dist"
        wheel=$(echo "$work"/dist/*.whl)
        python "$work/src/python/wheels/contents.py" "$wheel" --bundled
        test_in_venv python "$work/test" "$wheel" "$work/src/python"
        ;;
    *) usage ;;
esac

cp "$wheel" "$out/"
echo "wheel: $out/$(basename "$wheel") ($(du -k "$wheel" | cut -f1) KB)"
echo "work files: $work (not needed any more)"
