# The image of upstream_tree.sh: the image of ../test/Dockerfile, with openLCA's own sparse library
# in /umfpack, where openLCA's loader finds it. Built with no build context, so no file of the
# repository enters it.
ARG TEST_IMAGE
FROM ${TEST_IMAGE}

ARG RELEASE=https://github.com/GreenDelta/olca-native/releases/download/v0.0.1
ARG RELEASE_SHA256=59bf41e3dcb33081562fa9c4099c951d8a7987b6546a064b8146a30ff9ecaeba

# x86-64: the package that openLCA downloads.
#
# ARM: openLCA has no package, so this builds one from its source with UMFPACK and OpenBLAS of
# Ubuntu. Ubuntu's OpenBLAS with 64-bit integers gives its functions the plain names (dgemv_), as the
# one with 32-bit integers that UMFPACK uses does, and the first library loaded answers for a name.
# So libumfpack comes first in olca-native.json: loaded after, it would call the 64-bit functions and
# crash. This depends on the order in which glibc looks up names.
RUN set -eu; \
    case "$(uname -m)" in \
    x86_64) \
      folder=/umfpack/olca-native/0.0.1/x64; mkdir -p "$folder"; cd /tmp; \
      curl -sSfL -o olca.zip "$RELEASE/olca-native-umfpack-linux-x64.zip"; \
      echo "$RELEASE_SHA256  olca.zip" | sha256sum -c; \
      python3 -m zipfile -e olca.zip olca; \
      cp olca/olca-native-umfpack-linux-x64/src/main/resources/org/openlca/nativelib/* "$folder"; \
      rm -r olca olca.zip ;; \
    aarch64) \
      folder=/umfpack/olca-native/0.0.1/arm64; mkdir -p "$folder"; \
      apt-get update; \
      apt-get install -y --no-install-recommends libsuitesparse-dev libopenblas64-pthread-dev; \
      rm -rf /var/lib/apt/lists/*; \
      cp -r /olca-native /tmp/olca; cd /tmp/olca; \
      sed -i -e 's/link(name = "openblas64_")/link(name = "openblas64")/' \
             -e 's/link_name = "\(d[a-z]*\)_64_"/link_name = "\1_"/' src/blas.rs; \
      echo "linux-julia-lib-dir = /usr/lib/aarch64-linux-gnu" > config; \
      RUSTFLAGS="--cfg umfpack -C target-feature=-crt-static" cargo build --release; \
      cp target/release/libolcar.so /usr/lib/aarch64-linux-gnu/libumfpack.so.6 "$folder"; \
      echo '{"modules":["blas","umfpack"],"libraries":["libumfpack.so.6","libolcar.so"]}' \
        > "$folder/olca-native.json"; \
      rm -r /tmp/olca ;; \
    *) echo "no library for $(uname -m)" >&2; exit 1 ;; \
    esac
