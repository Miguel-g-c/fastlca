#!/bin/bash
# Runs in Git Bash on Windows (x86-64, the MSVC toolchain of Rust), started by build.sh.
# Builds the wheel against the OpenBLAS release archive, bundles its DLL with delvewheel and
# adds the license notices of what the DLL holds.
#
#   windows.sh SOURCE WORK DIST     (the python of PATH is the one of build.sh's tools)
set -euo pipefail
: "${OPENBLAS_VERSION:?}"
source=$1 work=$2 dist=$3
DELVEWHEEL_VERSION=1.13.4
WHEEL_VERSION=${WHEEL_VERSION:?}
OPENBLAS_WINDOWS_SHA256=${OPENBLAS_WINDOWS_SHA256:-e9cb6134541f36c27346d5fc5995652f060fba227cebbbabcbda5a5a44d7c76b}

# fetch URL SHA256 FILE
fetch() {
    curl -fsSL -o "$3" "$1"
    echo "$2  $3" | sha256sum -c - >/dev/null || { echo "not the expected file: $1" >&2; exit 1; }
}

echo "== OpenBLAS $OPENBLAS_VERSION"
mkdir -p "$work/openblas" "$work/notices"
fetch "https://github.com/OpenMathLib/OpenBLAS/releases/download/v$OPENBLAS_VERSION/OpenBLAS-$OPENBLAS_VERSION-x64.zip" "$OPENBLAS_WINDOWS_SHA256" "$work/openblas.zip"
python -m zipfile -e "$work/openblas.zip" "$work/openblas"  # Git Bash may have no unzip

echo "== wheel"
python -m pip install -q "delvewheel==$DELVEWHEEL_VERSION" "wheel==$WHEEL_VERSION"
(cd "$source/python" && FASTLCA_BLAS=openblas FASTLCA_BLAS_DIR=$(cygpath -w "$work/openblas/lib") \
    CARGO_TARGET_DIR="$work/target" python -m maturin build --release --locked --out "$work/raw")
python -m delvewheel repair --add-path "$(cygpath -w "$work/openblas/bin")" -w "$work/repaired" "$work"/raw/*.whl

echo "== notices"
# The DLL is linked with the runtime libraries of GCC 9.3.0 and with winpthreads (mingw-w64
# 8.0.0) inside it, so it imports nothing but Windows' own libraries.
gcc=https://raw.githubusercontent.com/gcc-mirror/gcc/releases/gcc-9.3.0
openblas=https://raw.githubusercontent.com/OpenMathLib/OpenBLAS/v$OPENBLAS_VERSION
cd "$work/notices"
fetch "$openblas/LICENSE" 190b5a9c8d9723fe958ad33916bd7346d96fab3c5ea90832bb02d854f620fcff openblas
fetch "$openblas/lapack-netlib/LICENSE" 978539245c405775bf347b1256c36df4daf8b69a64b099e94b1d53742201621e lapack
fetch "$gcc/COPYING.RUNTIME" 9d6b43ce4d8de0c878bf16b54d8e7a10d9bd42b75178153e3af6a815bdc90f74 gcc-exception
fetch "$gcc/COPYING3" 8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903 gpl
fetch "$gcc/libquadmath/COPYING.LIB" 32434afcc8666ba060e111d715bfdb6c2d5dd8a35fa4d3ab8ad67d8f850d2f2b lgpl
fetch https://raw.githubusercontent.com/mingw-w64/mingw-w64/v8.0.0/mingw-w64-libraries/winpthreads/COPYING \
    63263614cdd29f2f93cba85e992f041b31f9fc7b4033692f31269489a8a1b177 winpthreads
python -m wheel unpack -d "$work/unpacked" "$work"/repaired/*.whl
root=$(echo "$work"/unpacked/*)
bundled=("$root"/fastlca.libs/*.dll)
case "${#bundled[@]} $(basename "${bundled[0]}")" in
    "1 libopenblas"*) ;;
    *) echo "the wheel bundles ${bundled[*]}: only OpenBLAS has its notices here" >&2; exit 1 ;;
esac
file=fastlca.libs/$(basename "${bundled[0]}")
section() { # NAME LICENSE FILES...
    printf '\n----------------------------------------------------------------------\n\nName: %s\nFiles: %s\nLicense: %s\n\n' "$1" "$file" "$2"
    shift 2
    cat "$@"
}
{
    echo "This wheel of fastlca bundles the libraries below, in fastlca.libs/. Their licenses follow."
    echo "fastlca itself is under the MPL-2.0 (the LICENSE file of the distribution)."
    section "OpenBLAS $OPENBLAS_VERSION (the release archive for x64)" BSD-3-Clause openblas
    section "LAPACK (the reference LAPACK, part of OpenBLAS)" BSD-3-Clause-Open-MPI lapack
    section "GCC runtime libraries 9.3.0 (libgfortran, libgcc), in the DLL" "GPL-3.0-or-later WITH GCC-exception-3.1" gcc-exception gpl
    section "libquadmath of GCC 9.3.0, in the DLL" LGPL-2.1-or-later lgpl
    section "winpthreads of mingw-w64 8.0.0, in the DLL" "MIT AND BSD-3-Clause" winpthreads
} > "$root/fastlca/LICENSES_bundled.txt"
python -m wheel pack -d "$dist" "$root"
