FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS build

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        pkg-config \
        libavcodec-dev \
        libavformat-dev \
        libavutil-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Makefile ./
COPY include ./include
COPY src ./src
COPY tests ./tests
RUN make -j"$(nproc)" all test

FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        libavcodec60 \
        libavformat60 \
        libavutil58 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 appnz

COPY --from=build /src/build/fast-vfx-c /usr/local/bin/fast-vfx-c

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,video,utility \
    PORT=5000
USER appnz
EXPOSE 5000
ENTRYPOINT ["/usr/local/bin/fast-vfx-c"]
CMD ["serve"]
