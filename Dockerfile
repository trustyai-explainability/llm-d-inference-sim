# Build Stage: build tokenizers lib
FROM scratch AS tokenizers-src

# Ensure that the TOKENIZER_VERSION matches the one used in the imported llm-d-kv-cache-manager version
ARG TOKENIZER_VERSION=v1.22.1
ADD https://github.com/daulet/tokenizers.git#${TOKENIZER_VERSION} tokenizers/

FROM rust:1.87 AS builder-rust
ARG TARGETPLATFORM
WORKDIR /workspace
COPY --from=tokenizers-src tokenizers/benches ./benches
COPY --from=tokenizers-src tokenizers/src ./src
COPY --from=tokenizers-src tokenizers/Cargo.toml ./Cargo.toml
COPY --from=tokenizers-src tokenizers/Cargo.lock ./Cargo.lock
RUN cargo build --release

# Build Stage: using Go 1.24.1 image
FROM quay.io/projectquay/golang:1.24 AS builder
ARG TARGETOS
ARG TARGETARCH

# Install build tools
# The builder is based on UBI8, so we need epel-release-8.
RUN dnf install -y 'https://dl.fedoraproject.org/pub/epel/epel-release-latest-8.noarch.rpm' && \
    dnf install -y gcc-c++ libstdc++ libstdc++-devel clang zeromq-devel pkgconfig && \
    dnf clean all

WORKDIR /workspace
# Copy the Go Modules manifests
COPY go.mod go.mod
COPY go.sum go.sum
# cache deps before building and copying source so that we don't need to re-download as much
# and so that source changes don't invalidate our downloaded layer
RUN go mod download

# Copy the go source
COPY cmd/llm-d-inference-sim/main.go cmd/cmd.go
COPY . .

# HuggingFace tokenizer bindings
RUN mkdir -p lib

COPY --from=builder-rust \
    /workspace/target/release/libtokenizers.a \
    ./lib/

RUN ranlib lib/*.a

# Build
# the GOARCH has not a default value to allow the binary be built according to the host where the command
# was called. For example, if we call make image-build in a local env which has the Apple Silicon M1 SO
# the docker BUILDPLATFORM arg will be linux/arm64 when for Apple x86 it will be linux/amd64. Therefore,
# by leaving it empty we can ensure that the container and binary shipped on it will have the same platform.
ENV CGO_ENABLED=1
ENV GOOS=${TARGETOS:-linux}
ENV GOARCH=${TARGETARCH}
RUN go build -a -o bin/llm-d-inference-sim -ldflags="-extldflags '-L$(pwd)/lib'" cmd/cmd.go

# Use ubi9 as a minimal base image to package the manager binary
# Refer to https://catalog.redhat.com/software/containers/ubi9/ubi-minimal/615bd9b4075b022acc111bf5 for more details
FROM registry.access.redhat.com/ubi9/ubi-minimal:latest

WORKDIR /

# Install zeromq runtime library needed by the manager.
# The final image is UBI9, so we need epel-release-9.
USER root
RUN microdnf install -y dnf && \
    dnf install -y 'https://dl.fedoraproject.org/pub/epel/epel-release-latest-9.noarch.rpm' && \
    dnf install -y zeromq && \
    dnf clean all && \
    rm -rf /var/cache/dnf /var/lib/dnf

COPY --from=builder /workspace/bin/llm-d-inference-sim /app/llm-d-inference-sim
COPY --chown=65532:65532 ./db.sqlite /db/db.sqlite

USER 65532:65532

ENTRYPOINT ["/app/llm-d-inference-sim"]
