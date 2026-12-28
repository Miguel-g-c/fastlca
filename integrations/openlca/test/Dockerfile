# The image of olca_core.sh: openLCA's Java tests, built and ready to run, plus what
# builds libfastlca_openlca.so. Built with no build context (docker build - < Dockerfile), so no
# file of the repository can enter it. The build arguments come from image.sh.
#
# Maven 3.9.16 and Temurin JDK 25 on Ubuntu 24.04, the Java of olca-core since v2.7.0.
FROM maven:3.9.16-eclipse-temurin-25-noble

# The distribution's OpenBLAS, pthreads build (the one the solver's thread control acts on)
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential ca-certificates curl git libopenblas-pthread-dev python3 \
 && rm -rf /var/lib/apt/lists/*

# Rust: the version in rust-toolchain.toml
ARG RUST_VERSION
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal --default-toolchain "$RUST_VERSION" --no-modify-path

# olca-modules and olca-native at pinned commits. A fetch by sha gets that commit or fails;
# the check after it says which commit was checked out.
ARG OLCA_MODULES_SHA
ARG OLCA_NATIVE_SHA
RUN for repo in olca-modules:$OLCA_MODULES_SHA olca-native:$OLCA_NATIVE_SHA; do \
      name=${repo%%:*}; sha=${repo#*:}; \
      git init -q /$name \
      && git -C /$name fetch -q --depth 1 https://github.com/GreenDelta/$name.git "$sha" \
      && git -C /$name -c advice.detachedHead=false checkout -q FETCH_HEAD \
      && test "$(git -C /$name rev-parse HEAD)" = "$sha" || exit 1; \
    done

# Builds olca-core and olca-native and downloads every dependency of their tests, so
# Maven needs no network during a run (cargo still does: the image holds no crates).
# Surefire fetches its JUnit provider only when a test runs, so one class per suite runs
# here. Its report is removed, and so is the data folder: with no library there,
# olca-native's test unpacks the Windows libraries of its test classpath.
# /olca-core.classpath is the class path of SparseCheck.java.
RUN cd /olca-modules \
 && mvn -B -q -pl olca-core -am -DskipTests install \
 && mvn -B -q -pl olca-core test -Dtest=BlasTest \
 && mvn -B -q -pl olca-core dependency:build-classpath -Dmdep.includeScope=runtime -Dmdep.outputFile=/olca-core.classpath \
 && cd /olca-native/olca-native \
 && mvn -B -q test -Dtest=NativeLibTest \
 && rm -r /olca-modules/olca-core/target/surefire-reports target/surefire-reports /root/openLCA-data-1.4
