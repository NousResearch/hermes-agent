FROM ubuntu:22.04 AS floor
ARG UID_BUILDER
ARG GID_BUILDER
ENV DEBIAN_FRONTEND=noninteractive BOOTSTRAP_PYTHON=python3.11 ALSA_PACKAGE=libasound2
# apt retries 3 times by default; 5 rides out a longer mirror blip.
RUN printf 'Acquire::Retries "5";\n' > /etc/apt/apt.conf.d/80-retries
COPY install.sh /install.sh
RUN bash -eo pipefail /install.sh && apt-get install -yqq --no-install-recommends strace xvfb xauth fonts-dejavu-core && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /work /build-home && chown "$UID_BUILDER:$GID_BUILDER" /work /build-home

FROM floor AS builder
# The pilk sdist uses Clang; it is not a dependency of the packaged runtime.
RUN apt-get update -qq && apt-get install -yqq --no-install-recommends clang && rm -rf /var/lib/apt/lists/*

FROM ubuntu:24.04 AS gpu
ARG UID_BUILDER
ARG GID_BUILDER
ENV DEBIAN_FRONTEND=noninteractive
# apt retries 3 times by default; 5 rides out a longer mirror blip.
RUN printf 'Acquire::Retries "5";\n' > /etc/apt/apt.conf.d/80-retries
RUN apt-get update -qq && apt-get install -yqq --no-install-recommends ca-certificates python3 libstdc++6 libssl3t64 git xz-utils strace && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /work /build-home && chown "$UID_BUILDER:$GID_BUILDER" /work /build-home
