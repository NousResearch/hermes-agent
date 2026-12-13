# Multi-stage hardened OCI build for Hermes Agent (Rust 1.100 + React 19 Web Dashboard, non-root runtime).
FROM rust:1.100-slim-bookworm AS builder

WORKDIR /src
RUN apt-get update \
    && apt-get install -y --no-install-recommends pkg-config ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /var/lib/hermes /workspace \
    && chown 65532:65532 /var/lib/hermes /workspace

COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates
COPY src ./src

RUN cargo build --release --locked --bin hermes \
    && strip target/release/hermes

FROM --platform=$BUILDPLATFORM node:22-slim AS web-builder

WORKDIR /web
COPY web/package.json web/package-lock.json ./
COPY web/vendor ./vendor
RUN npm ci

COPY web/index.html web/tsconfig.json web/vite.config.ts web/biome.json ./
COPY web/public ./public
COPY web/src ./src
RUN npm run build

FROM gcr.io/distroless/cc-debian12:nonroot AS runtime

ENV HERMES_HOME=/var/lib/hermes \
    HERMES_SKILLS_DIR=/usr/share/hermes/skills \
    HERMES_LOCALES_DIR=/usr/share/hermes/locales \
    HERMES_WEB_DIST_DIR=/usr/share/hermes/web \
    RUST_LOG=hermes=info

WORKDIR /workspace
COPY --from=builder --chown=65532:65532 /var/lib/hermes /var/lib/hermes
COPY --from=builder --chown=65532:65532 /workspace /workspace
COPY --from=builder --chmod=0755 /src/target/release/hermes /usr/local/bin/hermes
COPY --from=web-builder --chown=65532:65532 /web/dist /usr/share/hermes/web
COPY --chmod=0644 SOUL.md cli-config.yaml.example /etc/hermes/
COPY skills /usr/share/hermes/skills
COPY locales /usr/share/hermes/locales

USER 65532:65532
EXPOSE 8642
ENTRYPOINT ["/usr/local/bin/hermes"]
CMD ["gateway", "serve", "--bind", "0.0.0.0", "--port", "8642"]
