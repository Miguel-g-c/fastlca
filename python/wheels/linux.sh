#!/bin/bash
# Runs in quay.io/pypa/manylinux_2_28_<arch>, started by build.sh. Builds OpenBLAS from
# source, the wheel against it, repairs the wheel with auditwheel, adds the license
# notices of what it bundles, and checks the result. /src holds the source (read only);
# the wheel goes to /out.
set -euo pipefail
: "${OPENBLAS_VERSION:?}" "${OPENBLAS_SHA256:?}" "${MATURIN_VERSION:?}" "${WHEEL_VERSION:?}"

arch=$(uname -m)
case "$arch" in
    aarch64) base=ARMV8 ;;
    x86_64) base=PRESCOTT ;;
    *) echo "no OpenBLAS base target for $arch" >&2; exit 1 ;;
esac
rust=$(sed -n 's/^channel = "\(.*\)"$/\1/p' /src/rust-toolchain.toml)

echo "== OpenBLAS $OPENBLAS_VERSION"
# pthreads (the solver's thread control acts on it); every kernel of the architecture,
# chosen at run time (DYNAMIC_ARCH); up to 64 threads (else the core count of this machine)
cd /tmp
curl -fsSL -o openblas.tar.gz "https://github.com/OpenMathLib/OpenBLAS/releases/download/v$OPENBLAS_VERSION/OpenBLAS-$OPENBLAS_VERSION.tar.gz"
echo "$OPENBLAS_SHA256  openblas.tar.gz" | sha256sum -c -
tar xzf openblas.tar.gz
make -C "OpenBLAS-$OPENBLAS_VERSION" -j"$(nproc)" USE_THREAD=1 USE_OPENMP=0 DYNAMIC_ARCH=1 TARGET="$base" NUM_THREADS=64 > /tmp/openblas.log 2>&1 || { tail -50 /tmp/openblas.log; exit 1; }
make -C "OpenBLAS-$OPENBLAS_VERSION" PREFIX=/opt/openblas install >> /tmp/openblas.log 2>&1

echo "== Rust $rust, maturin $MATURIN_VERSION"
curl -fsSL https://sh.rustup.rs | sh -s -- -y -q --profile minimal --default-toolchain "$rust" --no-modify-path
export PATH="$HOME/.cargo/bin:$PATH"
/opt/python/cp312-cp312/bin/python -m venv /tmp/venv
/tmp/venv/bin/pip install -q "maturin==$MATURIN_VERSION" "wheel==$WHEEL_VERSION"

/tmp/venv/bin/python /src/python/wheels/rust_notices.py --check

echo "== wheel"
# maturin does not repair (--auditwheel skip): its repair patches the extension in place
# in the target directory, and a second repair tool would then bundle a patched copy
cp -a /src /tmp/src
cd /tmp/src/python
FASTLCA_BLAS=openblas FASTLCA_BLAS_DIR=/opt/openblas/lib CARGO_TARGET_DIR=/tmp/target \
    /tmp/venv/bin/maturin build --release --locked --compatibility linux --auditwheel skip --out /tmp/raw

echo "== repair"
# the extension has no run-time path to /opt/openblas/lib: without LD_LIBRARY_PATH
# auditwheel would bundle whatever OpenBLAS the loader finds first (a system one)
LD_LIBRARY_PATH=/opt/openblas/lib auditwheel repair --plat "manylinux_2_28_$arch" -w /tmp/repaired /tmp/raw/*.whl

echo "== notices"
/tmp/venv/bin/wheel unpack -d /tmp/unpacked /tmp/repaired/*.whl
root=$(echo /tmp/unpacked/*)
notices="$root/fastlca/LICENSES_bundled.txt"
src="/tmp/OpenBLAS-$OPENBLAS_VERSION"
licenses=/usr/share/licenses
# the AlmaLinux package of a GCC runtime library, from the file the loader finds for
# OpenBLAS with the LD_LIBRARY_PATH of the repair: the file auditwheel copied
package_of() {
    rpm -qf "$(readlink -f "$(LD_LIBRARY_PATH=/opt/openblas/lib ldd /opt/openblas/lib/libopenblas.so | awk -v lib="$1" '$1 == lib {print $3}')")"
}
{
    echo "This wheel of fastlca bundles the libraries below, in fastlca.libs/. Their licenses follow."
    echo "fastlca itself is under the MPL-2.0 (the LICENSE file of the distribution)."
} > "$notices"
section() { printf '\n%s\n' "----------------------------------------------------------------------" >> "$notices"; }
openblas=""
for lib in "$root"/fastlca.libs/*; do
    file="fastlca.libs/$(basename "$lib")"
    case "$(basename "$lib")" in
        libopenblas*)
            openblas="$lib"
            section
            printf 'Name: OpenBLAS\nVersion: %s\nFiles: %s\nSource: https://github.com/OpenMathLib/OpenBLAS, built from the release source (pthreads, DYNAMIC_ARCH)\nLicense: BSD-3-Clause\n\n' "$OPENBLAS_VERSION" "$file" >> "$notices"
            cat "$src/LICENSE" >> "$notices"
            section
            printf 'Name: LAPACK (the reference LAPACK, part of OpenBLAS)\nFiles: %s\nLicense: BSD-3-Clause-Open-MPI\n\n' "$file" >> "$notices"
            cat "$src/lapack-netlib/LICENSE" >> "$notices"
            ;;
        libgfortran*)
            package=$(package_of libgfortran.so.5)
            section
            printf 'Name: GCC runtime library libgfortran\nVersion: %s (the AlmaLinux 8 package)\nFiles: %s\nLicense: GPL-3.0-or-later WITH GCC-exception-3.1\n\n' "$package" "$file" >> "$notices"
            cat "$licenses/libgcc/COPYING.RUNTIME" >> "$notices"
            printf '\n' >> "$notices"
            cat "$licenses/libgcc/COPYING3" >> "$notices"
            ;;
        libquadmath*)
            package=$(package_of libquadmath.so.0)
            section
            printf 'Name: GCC quad-precision math library libquadmath\nVersion: %s (the AlmaLinux 8 package)\nFiles: %s\nLicense: LGPL-2.1-or-later\n\n' "$package" "$file" >> "$notices"
            cat "$licenses/libquadmath/COPYING.LIB.libquadmath" >> "$notices"
            ;;
        *)
            echo "the wheel bundles $file, which has no notice here" >&2
            exit 1
            ;;
    esac
done
mkdir /tmp/final
/tmp/venv/bin/wheel pack -d /tmp/final "$root"

echo "== checks"
wheel=$(echo /tmp/final/*.whl)
# the bundled OpenBLAS is the one built here: its version, every kernel, 64 threads at
# most, pthreads
config=$(/tmp/venv/bin/python - "$openblas" <<'EOF'
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
lib.openblas_get_config.restype = ctypes.c_char_p
print(lib.openblas_get_config().decode(), "parallel=%d" % lib.openblas_get_parallel())
EOF
)
echo "bundled: $(basename "$openblas"): $config"
case "$config" in
    "OpenBLAS $OPENBLAS_VERSION "*DYNAMIC_ARCH*MAX_THREADS=64*parallel=1) ;;
    *) echo "the bundled OpenBLAS is not the one built here" >&2; exit 1 ;;
esac
/tmp/venv/bin/python /src/python/wheels/contents.py "$wheel" --bundled
cp "$wheel" /out/
echo "built $(basename "$wheel")"
