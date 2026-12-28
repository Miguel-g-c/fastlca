#!/bin/bash
# Runs in the image of the Dockerfile beside it, started by olca_core.sh: builds
# libfastlca_openlca.so, puts it where openLCA looks for it, runs the tests of olca-core and
# olca-native and SparseCheck.java, and compares them with the expected list.
#   /src       the committed tree (read only)
#   /test      this folder (read only)
#   /expected  the expected list (read only)
#   /out       receives the logs and the surefire reports ($HOST_OUT on the host)
# With --no-library the library is not put in place (the check must then fail).
set -euo pipefail
out=${HOST_OUT:-/out}

case "$(uname -m)" in
    aarch64) arch=arm64 ;;
    x86_64) arch=x64 ;;
    *) echo "no openLCA folder name for $(uname -m)" >&2; exit 1 ;;
esac
echo "== $(uname -m), $(rustc -V), Java $(java -version 2>&1 | sed -n 's/.*version "\(.*\)".*/\1/p'), $(mvn -v | head -1 | cut -d' ' -f1-3)"
echo "OpenBLAS: $(dpkg-query -W -f '${Package} ${Version}' libopenblas0-pthread)"
echo "olca-modules $(git -C /olca-modules rev-parse HEAD), olca-native $(git -C /olca-native rev-parse HEAD)"

# openLCA's loader reads <data dir>/olca-native/0.0.1/<arch>/olca-native.json and loads its
# "libraries" in order. The sparse calls go to the library only if "umfpack" is a module.
lib=$HOME/openLCA-data-1.4/olca-native/0.0.1/$arch
if [ "${1:-}" = --no-library ]; then
    echo "== no library in $lib"
else
    echo "== libfastlca_openlca.so (the crates are downloaded)"
    CARGO_TARGET_DIR=/tmp/target cargo build --release --locked -q --manifest-path /src/integrations/openlca/Cargo.toml
    mkdir -p "$lib"
    cp /tmp/target/release/libfastlca_openlca.so "$lib/"
    echo '{ "modules": ["blas", "umfpack"], "libraries": ["libfastlca_openlca.so"] }' > "$lib/olca-native.json"
    ls -l "$lib"
fi

# Maven runs offline: the image holds every dependency. Test failures do not stop Maven;
# check.py reads them from the reports. A crash of the forked JVM or a run longer than
# surefire.timeout does stop it. The classes run in alphabetical order: surefire's default
# is the order of the file system, and some results of olca-core depend on the order (the
# first class that loads the library switches every later class to it).
run_suite() {
    local name=$1 dir=$2 status=0 line
    echo "== $name tests"
    (cd "$dir" && mvn -B -o test -Dsurefire.runOrder=alphabetical -Dsurefire.timeout=600 \
        -Dmaven.test.failure.ignore=true) > "/out/$name.log" 2>&1 || status=$?
    # kept in every case: the reports, and the crash files of the JVM
    if [ -d "$dir/target/surefire-reports" ]; then cp -r "$dir/target/surefire-reports" "/out/$name"; fi
    find "$dir" -maxdepth 1 -name 'hs_err*.log' -exec cp {} /out/ \;
    if [ "$status" -ne 0 ]; then
        echo "$name: Maven failed (exit $status). Log: $out/$name.log" >&2
        if grep -E 'forked VM terminated|crashed|There was a timeout|There was an error in the forked process|hs_err' "/out/$name.log" >&2; then
            :
        else
            tail -40 "/out/$name.log" >&2
        fi
        exit 1
    fi
    line=$(grep -E '^\[(INFO|WARNING|ERROR)\] Tests run: [0-9]+, Failures: [0-9]+, Errors: [0-9]+, Skipped: [0-9]+$' "/out/$name.log" | tail -1) || true
    if [ -z "$line" ]; then
        echo "$name: no \"Tests run:\" summary in $out/$name.log" >&2
        exit 1
    fi
    echo "$line"
}
run_suite olca-core /olca-modules/olca-core
run_suite olca-native /olca-native/olca-native

# The sparse solver at a real size: olca-core's suite reaches it only on tiny matrices.
echo "== sparse check"
timeout 600 java --enable-native-access=ALL-UNNAMED \
    -cp "/olca-modules/olca-core/target/classes:$(cat /olca-core.classpath)" \
    /test/SparseCheck.java > /out/sparse.log 2>&1 || echo "sparse check: exit $? (124: timeout). Log: $out/sparse.log" >&2
grep '^sparse' /out/sparse.log || true

echo "== check against the expected list"
python3 /test/check.py "$arch" /expected olca-core=/out/olca-core olca-native=/out/olca-native sparse=/out/sparse.log
