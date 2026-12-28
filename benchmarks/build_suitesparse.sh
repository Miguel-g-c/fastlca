#!/bin/bash
# Builds the SuiteSparse (KLU, UMFPACK) that fastlca-benchmark links on macOS, from source,
# into third_party/ beside this script, which git ignores.
#
#   bash benchmarks/build_suitesparse.sh              on Accelerate, the default of the benchmark
#   bash benchmarks/build_suitesparse.sh openblas     on Homebrew's OpenBLAS (FASTLCA_BLAS=openblas)
#
# Needs cmake, git and the Xcode command line tools. FASTLCA_THIRD_PARTY_DIR names another
# directory in place of third_party/, for the build and for the benchmark alike.
# Linux and Windows take SuiteSparse from a package: see benchmarks/README.md.
set -euo pipefail
tag=v7.14.1
blas=${1:-accelerate}
dir=${FASTLCA_THIRD_PARTY_DIR:-$(cd "$(dirname "$0")" && pwd)/third_party}

case $blas in
accelerate) prefix=$dir/suitesparse-install options=(-DBLA_VENDOR=Apple) ;;
openblas) prefix=$dir/suitesparse-openblas options=(-DBLA_VENDOR=OpenBLAS "-DCMAKE_PREFIX_PATH=$(brew --prefix openblas)") ;;
*) echo "usage: $0 [accelerate|openblas]" >&2; exit 2 ;;
esac
if [ -e "$prefix" ]; then
    echo "$prefix exists: remove it to build again" >&2
    exit 1
fi

mkdir -p "$dir"
if [ ! -d "$dir/SuiteSparse" ]; then
    git clone --quiet --depth 1 --branch "$tag" https://github.com/DrTimothyAldenDavis/SuiteSparse.git "$dir/SuiteSparse"
fi
# static, with 32-bit BLAS integers, and only the libraries the benchmark links; no OpenMP, so
# that the BLAS is the only thing in KLU and UMFPACK that can use threads
cmake -S "$dir/SuiteSparse" -B "$dir/build-$blas" "${options[@]}" \
    -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_BUILD_TYPE=Release \
    "-DSUITESPARSE_ENABLE_PROJECTS=suitesparse_config;amd;camd;colamd;ccolamd;btf;cholmod;klu;umfpack" \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_STATIC_LIBS=ON \
    -DSUITESPARSE_USE_64BIT_BLAS=OFF -DSUITESPARSE_USE_OPENMP=OFF -DSUITESPARSE_USE_CUDA=OFF \
    -DSUITESPARSE_USE_FORTRAN=OFF -DSUITESPARSE_USE_PYTHON=OFF -DSUITESPARSE_DEMOS=OFF
cmake --build "$dir/build-$blas" --parallel
cmake --install "$dir/build-$blas"
echo "installed in $prefix; $dir/build-$blas can be removed"
