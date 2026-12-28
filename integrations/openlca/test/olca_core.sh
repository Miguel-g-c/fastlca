#!/bin/bash
# Runs openLCA's own Java tests against libfastlca_openlca.so in a Linux container: the
# olca-core suite of olca-modules (870 tests) and olca-native's suite (11), then
# SparseCheck.java, which solves sparse systems of order 2,000 and 20,000 through
# olca-core. The library is built from the committed tree (HEAD); the files of
# integrations/openlca/test are used as they are in the working tree. Local only; needs
# Docker and network access (the crates are downloaded at each run). See the README of
# the folder above.
#
#   integrations/openlca/test/olca_core.sh [--platform linux/amd64] [--expected FILE] [--no-library]
#
#   --platform    the container's platform (default: the Docker host's Linux architecture;
#                 linux/amd64 on an Apple silicon Mac runs under emulation)
#   --expected    the list of expected failures and must-pass classes (default:
#                 expected.txt beside this script)
#   --no-library  runs the tests without the library: the run must then fail
#
# Exit 0 when the test counts are those of the expected list, every failed test is on it
# for the architecture with its message, every must-pass class there passed, and the
# sparse check passed. The last line of the check is the summary. The image it
# builds stays (its name is printed at the end), and so does a temporary folder with the
# logs and reports: the script names it at the end and removes nothing.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
source "$here/image.sh"
platform=linux/$(docker version -f '{{.Server.Arch}}')
expected=$here/expected.txt
no_library=
usage() { grep -m1 '^#   integrations/openlca/test/olca_core.sh' "$0" | sed 's/^# *//' >&2; exit 2; }
while [ $# -gt 0 ]; do
    case "$1" in
        --platform) [ $# -ge 2 ] || usage; platform=$2; shift 2 ;;
        --expected) [ $# -ge 2 ] || usage; expected=$(cd "$(dirname "$2")" && pwd)/$(basename "$2"); shift 2 ;;
        --no-library) no_library=--no-library; shift ;;
        *) usage ;;
    esac
done
[ -f "$expected" ] || { echo "no expected list at $expected" >&2; exit 2; }

tmp=${TMPDIR:-/tmp}
work=$(mktemp -d "${tmp%/}/fastlca-openlca.XXXXXX")
mkdir "$work/src" "$work/out"
echo "testing $(git -C "$repo" rev-parse --short HEAD) on $platform, work files in $work"
copy_committed_source "$work/src"
build_test_image "$platform"

status=0
docker run --rm --platform "$platform" \
    -v "$work/src:/src:ro" -v "$here:/test:ro" -v "$expected:/expected:ro" -v "$work/out:/out" \
    -e HOST_OUT="$work/out" \
    "$image" bash /test/in_container.sh $no_library 2>&1 | tee "$work/run.log" || status=$?
echo "wall time ${SECONDS} s, exit $status"
echo "image: $image"
echo "work files: $work (source copy, logs, surefire reports; not needed any more)"
exit "$status"
