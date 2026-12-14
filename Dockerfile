# Optional: bake beam into an image instead of bind-mounting it at runtime.
# The supported path is the bind mount (see README / test/dgx) which needs no
# rebuild; this is here for those who want an immutable image.
#
#   docker build -t vllm-beam .
#   docker build --build-arg BASE=vllm/vllm-openai:v0.23.0 -t vllm-beam .
#
# Default to the version validated in docs/OPERATIONS.md. Override BASE to
# test a different release; record its digest for byte-identical rebuilds.
ARG BASE=vllm/vllm-openai:v0.23.0

# uv is the build tool, pinned by version and digest: the same version the
# Makefile and both workflows pin. Bump the tag and digest together.
FROM ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 AS uv

FROM ${BASE}

COPY python /opt/beam/python
COPY examples /opt/beam/examples

# Install the shim as the `ray` package (import ray + the `ray` command), then
# smoke-test that every symbol vLLM needs resolves. uv is mounted for this step
# only, so it never lands in an image layer.
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    uv pip install --system --no-cache /opt/beam/python \
    && python3 /opt/beam/examples/import_check.py

LABEL org.opencontainers.image.title="beam" \
      org.opencontainers.image.source="https://github.com/maci0/beam" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later"

# vLLM's entrypoint is inherited from the base image; cluster nodes override it
# with `ray start ...` (see docker/run_cluster style usage in test/dgx).
