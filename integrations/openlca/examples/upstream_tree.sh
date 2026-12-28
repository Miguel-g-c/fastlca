#!/bin/bash
# Times upstream trees in olca-core with UMFPACK, the sparse solver of openLCA, and with fastLCA.
# README.md, beside this file, says what is measured. Needs Docker and network access.
#
#   integrations/openlca/examples/upstream_tree.sh DATABASE.zolca METHOD_UUID [--repetitions N] [--graph FILE.svg] [--machine NAME]
#
# The database is read inside a container that is removed at the end, so no copy of it stays.
# The two images stay, for the next run.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
source "$here/../test/image.sh"
usage() { sed -n 's/^#   integ/integ/p' "$0" >&2; exit 2; }
absolute() { echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; }

repetitions=1
graph=
machine=$(uname -m)
arguments=()
while [ $# -gt 0 ]; do
    case "$1" in
        --repetitions) [ $# -ge 2 ] || usage; repetitions=$2; shift 2 ;;
        --graph) [ $# -ge 2 ] || usage; graph=$(absolute "$2"); shift 2 ;;
        --machine) [ $# -ge 2 ] || usage; machine=$2; shift 2 ;;
        -*) usage ;;
        *) arguments+=("$1"); shift ;;
    esac
done
[ ${#arguments[@]} -eq 2 ] || usage
database=${arguments[0]} method=${arguments[1]}
[ -f "$database" ] || { echo "no file $database" >&2; exit 2; }

work=$(mktemp -d "${TMPDIR:-/tmp}/fastlca-openlca-example.XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir "$work/src" "$work/out"
copy_committed_source "$work/src"

platform=linux/$(docker version -f '{{.Server.Arch}}')
build_test_image "$platform"
test_image=$image
image=${test_image/openlca-test/openlca-examples}
echo "== image $image"
docker build -q --platform "$platform" -t "$image" --build-arg TEST_IMAGE="$test_image" - \
    < "$here/Dockerfile" > /dev/null

# one thread for both libraries, in the analysis of the matrix and in the BLAS too
docker run --rm --platform "$platform" \
    -v "$here:/examples:ro" -v "$here/../test:/test:ro" -v "$work/src:/src:ro" \
    -v "$repo/benchmarks/src:/benchmarks:ro" -e PYTHONPATH=/benchmarks -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$work/out:/out" -v "$(absolute "$database"):/database.zolca:ro" \
    -e FASTLCA_ANALYSIS_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
    -e VECLIB_MAXIMUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    "$image" bash /examples/in_container.sh "$method" "$repetitions" "$machine"
if [ -n "$graph" ]; then
    cp "$work/out/upstream_tree.svg" "$graph"
    cp "$work/out/upstream_tree-dark.svg" "${graph%.svg}-dark.svg"
fi
