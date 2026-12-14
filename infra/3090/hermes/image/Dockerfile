# hermes-runtime:1 — Hermes Agent (Nous Research, MIT) as the 3090 box's orchestrator.
#
# Build context = a folder install.sh assembles:
#   hermes/      this directory's Cargo project (hermes-gate, box-mcp)
#   breeze/      Breeze-TTS-2.cpp checkout (TTS)
#   transcribe/  transcribe.cpp checkout (Qwen3-ASR)
#
# Stages: rust (our binaries) + voice (CPU-only TTS/ASR builds) on top of the official,
# digest-pinned hermes-agent v1.0.3 image (Python 3.14 venv, prebuilt webapp, ffmpeg, node, docker CLI).
ARG HERMES_IMAGE=nousresearch/hermes-agent:v1.0.3@sha256:a573bcc2879965f535d2f4be4dae7165df041f162872afde5ad5d87064682761

FROM rust:1.100-slim-trixie AS rust
WORKDIR /src
COPY hermes/Cargo.toml hermes/Cargo.lock ./
COPY hermes/src ./src
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked && \
    install -D -m755 target/release/hermes-gate /out/hermes-gate && \
    install -D -m755 target/release/box-mcp /out/box-mcp

# Same base as the runtime, so the C++ builds match its glibc/libstdc++.
FROM ${HERMES_IMAGE} AS voice
COPY breeze /src/breeze
COPY transcribe /src/transcribe
RUN cmake -S /src/breeze -B /b/breeze -DCMAKE_BUILD_TYPE=Release -DBREEZE_VULKAN=OFF -DBREEZE_CUDA=OFF \
        -DBREEZE_BUILD_SERVER=OFF -DBREEZE_BUILD_SHARED=OFF -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
        -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON && \
    cmake --build /b/breeze -j"$(nproc)" --target breeze-cli && \
    cmake -S /src/transcribe -B /b/tr -DCMAKE_BUILD_TYPE=Release -DTRANSCRIBE_CUDA=OFF -DTRANSCRIBE_BUILD_EXAMPLES=ON \
        -DTRANSCRIBE_BUILD_TESTS=OFF -DTRANSCRIBE_BUILD_TOOLS=OFF -DTRANSCRIBE_BUILD_SHARED=OFF -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON && \
    cmake --build /b/tr -j"$(nproc)" --target transcribe-cli && \
    mkdir -p /out && cp "$(find /b/breeze -name breeze-cli -type f -perm -u+x | head -1)" /out/ && \
    cp "$(find /b/tr -name transcribe-cli -type f -perm -u+x | head -1)" /out/ && \
    (ldd /out/* | grep 'not found' && exit 1 || true)

FROM ${HERMES_IMAGE}
# journalctl for the ops "logs" tool (reads the host journal, mounted read-only).
RUN apt-get -o Acquire::Retries=3 update && \
    apt-get -o Acquire::Retries=3 install -y --no-install-recommends systemd && \
    rm -rf /var/lib/apt/lists/*
COPY --from=rust /out/ /opt/hermes-box/bin/
COPY --from=voice /out/ /opt/voice/bin/
COPY hermes/bin/ /opt/hermes-box/bin/
ENV PATH=/opt/hermes-box/bin:${PATH} \
    HERMES_HOME=/state \
    HERMES_WRITE_SAFE_ROOT=/state \
    BREEZE_CLI=/opt/voice/bin/breeze-cli \
    ASR_CLI=/opt/voice/bin/transcribe-cli
# Kiri runs it as 1000:1000 with its own init (compose init: true); s6 is not used.
ENTRYPOINT ["/opt/hermes-box/bin/start.sh"]
