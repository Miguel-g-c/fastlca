# Fedora with openblas-devel, whose libopenblas.so is the serial OpenBLAS.
FROM fedora:45
RUN dnf install -y gcc openblas-devel && dnf clean all
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.100.1
ENV CARGO_TARGET_DIR=/target
WORKDIR /src
