# EmbodiedRT Pure-Rust Multi-Arch Container (linux/amd64 & linux/arm64)
# Zero CMake, zero C++, zero LLVM, zero Python runtime required.
FROM rust:1-bookworm AS builder

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY configs ./configs
COPY crates ./crates

RUN cargo build --release -p ert-cli

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/target/release/ert-cli /usr/local/bin/embodiedrt

LABEL org.opencontainers.image.source="https://github.com/wikieden/EmbodiedRT" \
      org.opencontainers.image.description="Rust-first deterministic inference engine for embodied AI (VLA / WAM / GR00T / Motus 2.0)" \
      org.opencontainers.image.licenses="Apache-2.0"

ENTRYPOINT ["/usr/local/bin/embodiedrt"]
CMD ["demo"]
