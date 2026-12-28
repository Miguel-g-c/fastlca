# What olca_core.sh and ../examples/upstream_tree.sh share: the pinned versions, the image of the
# Dockerfile beside this file, and the copy of the source that the library is built from. Sourced.

# master of 2026-12-04 (2.7.2-SNAPSHOT, after release v2.7.1); its olca-core pins olca-native 0.0.2
OLCA_MODULES_SHA=5eb451b0baa9659e2bed9580daee831ed77f0cf2
# main of 2022-12-08, olca-native 0.0.2
OLCA_NATIVE_SHA=bfbb3ee45012197ff48ee353325b75c648d1c37f

test_folder=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$test_folder" rev-parse --show-toplevel)

# build_test_image PLATFORM: builds the image and sets `image` to its name. No build context: the
# Dockerfile comes on stdin, so no file of the repository enters the image. Cached after the first
# build.
build_test_image() {
    local rust
    rust=$(sed -n 's/^channel = "\(.*\)"$/\1/p' "$repo/rust-toolchain.toml")
    image=fastlca-openlca-test:${OLCA_MODULES_SHA:0:7}-rust$rust-${1#linux/}
    echo "== image $image"
    docker build -q --platform "$1" -t "$image" \
        --build-arg RUST_VERSION="$rust" \
        --build-arg OLCA_MODULES_SHA="$OLCA_MODULES_SHA" \
        --build-arg OLCA_NATIVE_SHA="$OLCA_NATIVE_SHA" \
        - < "$test_folder/Dockerfile" > /dev/null
}

# copy_committed_source FOLDER: only the members of the Cargo workspace, as committed. Never a
# database of benchmarks/data/, and never a file left in the tree.
copy_committed_source() {
    local changed
    git -C "$repo" archive --format=tar HEAD Cargo.toml Cargo.lock rust-toolchain.toml LICENSE crates python integrations/openlca benchmarks/solvers | tar -x -C "$1"
    if [ -n "$(find "$1" -name data -o -name third_party)" ]; then
        echo "the source copy holds a data or third_party path" >&2
        exit 1
    fi
    changed=$(git -C "$repo" status --porcelain -- Cargo.toml Cargo.lock rust-toolchain.toml crates integrations/openlca)
    if [ -n "$changed" ]; then
        echo "WARNING: uncommitted changes. The library is built from HEAD without them; the scripts" >&2
        echo "of integrations/openlca are used as they are in the working tree:" >&2
        echo "$changed" >&2
    fi
}
