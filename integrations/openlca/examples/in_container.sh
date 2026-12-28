#!/bin/bash
# Runs in the image of the Dockerfile beside it, started by upstream_tree.sh:
#   in_container.sh METHOD_UUID REPETITIONS MACHINE
set -euo pipefail

class_path=/tmp/classes:/olca-modules/olca-core/target/classes:$(cat /olca-core.classpath)
mkdir /tmp/classes
javac -cp "$class_path" -d /tmp/classes /examples/UpstreamTreeTiming.java
method=$1 repetitions=$2 machine=$3
timing() { java --enable-native-access=ALL-UNNAMED -cp "$class_path" UpstreamTreeTiming "$@"; }

# UMFPACK has to work before it is timed: openLCA's own tests of its solvers, with the classes and
# the counts of expected.txt, and the sparse check. Without the library these tests are skipped or
# fewer, so the count says if it was there.
echo "== openLCA's tests of its solvers, with UMFPACK"
ln -s /umfpack "$HOME/openLCA-data-1.4"
solver_tests=$(awk '$2 == "pass" && $3 ~ /matrix\.solvers\./ { print $3, $4 }' /test/expected.txt)
classes=$(cut -d' ' -f1 <<< "$solver_tests" | paste -sd, -)
expected=$(awk '{ n += $2 } END { print n }' <<< "$solver_tests")
(cd /olca-modules/olca-core && mvn -B -o test -Dtest="$classes") > /tmp/tests.log 2>&1 ||
    { grep -E 'ERROR|crashed' /tmp/tests.log | head -20 >&2; exit 1; }
passed=$(sed -n 's/^\[[A-Z]*\] Tests run: \([0-9]*\), Failures: 0, Errors: 0, Skipped: \([0-9]*\)$/\1 \2/p' /tmp/tests.log |
    tail -1 | awk '{ print $1 - $2 }')
echo "$passed passed, $expected expected"
[ "$passed" = "$expected" ]
java --enable-native-access=ALL-UNNAMED -cp "$class_path" /test/SparseCheck.java | tail -1

echo "== fastLCA (the crates are downloaded)"
folder=/tmp/fastlca/$(cd /umfpack && echo olca-native/0.0.1/*)
mkdir -p "$folder"
CARGO_TARGET_DIR=/tmp/target cargo build --release --locked -q --manifest-path /src/integrations/openlca/Cargo.toml
cp /tmp/target/release/libfastlca_openlca.so "$folder"
echo '{ "modules": ["blas", "umfpack"], "libraries": ["libfastlca_openlca.so"] }' > "$folder/olca-native.json"

echo "== ten upstream trees with each library, in the order A B A B, repetitions: $repetitions"
timing unzip /database.zolca /tmp/database
for turn in 1 2; do
    for library in umfpack fastlca; do
        folder=/$library
        [ $library = umfpack ] || folder=/tmp/fastlca
        timing time /tmp/database "$folder" "$method" "$repetitions" "/tmp/$library.trees" |
            sed "s/^/$library\t$turn\t/" >> /tmp/times.tsv
    done
done
timing compare /tmp/umfpack.trees /tmp/fastlca.trees

system="$machine, $(uname -sm) in Docker"
echo "$system, Java $(java -version 2>&1 | sed -n 's/.*version "\(.*\)".*/\1/p'), one thread"
dpkg-query -W -f '${Package} ${Version}\n' libumfpack6 libopenblas64-0-pthread libopenblas0-pthread 2> /dev/null || true
python3 /examples/summarize.py /tmp/times.tsv "$system" /out/upstream_tree.svg
