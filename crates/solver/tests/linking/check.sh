#!/bin/bash
# How the solver links its BLAS (crates/solver/BLAS.md), checked from outside the
# workspace: a program that depends on the solver (dep/), on a Mac and in Linux
# containers. Run it after a change to crates/solver/build.rs or src/blas_threads.rs. Local
# only, not in CI. One line per check: OK, FAIL (with the end of the output) or SKIP
# (Docker or Homebrew's OpenBLAS missing). Exits 1 if a check failed.
#
# The Linux checks test the last commit: the containers see a copy of it, read-only, and no
# other file of the repository. The macOS checks use the working tree. The cargo targets and
# registries are in Docker volumes (fastlca-linking-*), and the copy is in a temporary
# folder, which the script names and does not remove.
set -u
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
failed=0

# check <name> <regex the output must match> <command...>
check() {
    local name=$1 want=$2 out
    shift 2
    out=$("$@" 2>&1)
    if grep -qE -- "$want" <<<"$out"; then
        echo "OK    $name"
    else
        echo "FAIL  $name"
        tail -5 <<<"$out" | sed 's/^/      /'
        failed=1
    fi
}

# container <image> <script>: runs the script with bash in a container of the image
container() {
    docker run --rm -v "$source:/src:ro" \
        -v "fastlca-linking-target-$1:/target" -v "fastlca-linking-registry-$1:/opt/cargo/registry" \
        -e CARGO_TERM_COLOR=never "fastlca-linking:$1" bash -c "$2"
}

# In a container: dep <target name> <features or ""> <environment...> builds the program
# into /target/<name>, then runs it.
dep='dep() { t=$1 f=$2; shift 2; (cd /src/crates/solver/tests/linking/dep && env "$@" CARGO_TARGET_DIR=/target/$t cargo build -q --locked --release ${f:+--features $f} 2>&1) && /target/$t/release/linking-check; }; dep'
# moves the OpenBLAS of the Ubuntu image out of the system's directories, to /opt/ob/lib
move='mkdir -p /opt/ob/lib && cp "$(readlink -f /usr/lib/*-linux-gnu/libopenblas.so)" /opt/ob/lib/libopenblas.so.0 && ln -s libopenblas.so.0 /opt/ob/lib/libopenblas.so && rm -f /usr/lib/*-linux-gnu/libopenblas.so* /usr/lib/*-linux-gnu/openblas-pthread/libopenblas* && ldconfig'
several='threads ([2-9]|[1-9][0-9]+)$'

if docker info >/dev/null 2>&1; then
    # the whole commit: cargo reads the manifest of every member of the workspace
    tmp=${TMPDIR:-/tmp}
    source=$(mktemp -d "${tmp%/}/fastlca-linking.XXXXXX") &&
        (set -o pipefail; git -C "$repo" archive --format=tar HEAD | tar -x -C "$source") ||
        { echo "FAIL  the copy of the last commit"; exit 1; }
    echo "Linux: testing $(git -C "$repo" rev-parse --short HEAD), copied to $source"
    docker build -q -t fastlca-linking:noblas -f "$here/noblas.Dockerfile" "$here" >/dev/null &&
        docker build -q -t fastlca-linking:ubuntu -f "$here/ubuntu.Dockerfile" "$here" >/dev/null &&
        docker build -q -t fastlca-linking:fedora -f "$here/fedora.Dockerfile" "$here" >/dev/null ||
        { echo "FAIL  docker build"; exit 1; }
    check "no BLAS: the docs build" "^documented$" container noblas "cargo doc -q --locked -p fastlca-solver --no-deps && echo documented"
    check "no BLAS: the library builds" "^built$" container noblas "cargo build -q --locked --release -p fastlca-solver && echo built"
    check "no BLAS: a test fails to link, with a message of BLAS.md" "cannot find -lopenblas|unable to find library -lopenblas" \
        container noblas "cargo test -q --locked --release -p fastlca-solver --lib --no-run"
    check "Ubuntu: default, threaded OpenBLAS" "control openblas, $several" container ubuntu "$dep default ''"
    check "Ubuntu: FASTLCA_BLAS_DIR without an rpath fails to load" "libopenblas.so.0: cannot open shared object file" \
        container ubuntu "$move && $dep dir '' FASTLCA_BLAS_DIR=/opt/ob/lib"
    check "Ubuntu: FASTLCA_BLAS_DIR with the two rpath lines" "control openblas" \
        container ubuntu "$move && $dep rpath rpath FASTLCA_BLAS_DIR=/opt/ob/lib"
    check "Ubuntu: none without a provider fails to link" "undefined reference to .cblas_" container ubuntu "$dep none '' FASTLCA_BLAS=none"
    check "Ubuntu: none with an OpenBLAS of its own" "control openblas" container ubuntu "$dep own own-blas FASTLCA_BLAS=none"
    check "Fedora: default, the serial OpenBLAS" "control openblas, threads 1$" container fedora "$dep default ''"
    check "Fedora: FASTLCA_BLAS_LIBS=openblasp, threaded" "control openblas, $several" container fedora "$dep openblasp '' FASTLCA_BLAS_LIBS=openblasp"
else
    echo "SKIP  Linux containers: no Docker"
fi

# mac <target name> <features or ""> <environment...>: builds the program, prints the BLAS
# it links (otool -L) on one line, then runs it
mac() {
    local t=$1 f=$2 bin="$repo/target/linking/$1/release/linking-check"
    shift 2
    (cd "$here/dep" && env "$@" CARGO_TARGET_DIR="$repo/target/linking/$t" cargo build -q --locked --release ${f:+--features $f} 2>&1) || return
    echo "links: $(otool -L "$bin" | grep -oE 'Accelerate|openblas' | sort -u | tr '\n' ' ')"
    "$bin"
}

if [ "$(uname)" = Darwin ]; then
    check "macOS: default links Accelerate only" "^links: Accelerate $" mac default ""
    if [ -e /opt/homebrew/opt/openblas/lib/libopenblas.dylib ]; then
        check "macOS: openblas links OpenBLAS only" "^links: openblas $" mac openblas "" FASTLCA_BLAS=openblas
        # Homebrew builds OpenBLAS with OpenMP, which the solver leaves alone (BLAS.md);
        # a pthreads build gets the thread control.
        if otool -L /opt/homebrew/opt/openblas/lib/libopenblas.dylib | grep -q libomp; then
            check "macOS: an OpenMP OpenBLAS is left alone" "control none, threads 0$" mac openblas "" FASTLCA_BLAS=openblas
        else
            check "macOS: openblas has the thread control" "control openblas, $several" mac openblas "" FASTLCA_BLAS=openblas
        fi
    else
        echo "SKIP  macOS: openblas (no Homebrew OpenBLAS)"
    fi
    check "macOS: none without a provider fails to link" "_cblas_" mac none "" FASTLCA_BLAS=none
    check "macOS: none with Accelerate of its own" "^solved" mac own own-blas FASTLCA_BLAS=none
else
    echo "SKIP  macOS: not a Mac"
fi
exit $failed
