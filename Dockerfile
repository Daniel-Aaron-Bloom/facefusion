# Runtime image for the Linux CPU build. It does not compile anything: the release workflow builds the binaries on
# native runners and unpacks them into dist/linux-amd64 and dist/linux-arm64, which keeps multi-architecture builds fast.
#
#   docker run --rm -p 127.0.0.1:7860:7860 -v facefusion:/data ghcr.io/daniel-aaron-bloom/facefusion
#
# Models, jobs and outputs live in /data. There is no VOLUME on purpose: mount one (as above) to keep the downloaded
# models between runs, or leave it out for a throwaway container. The server has no authentication, so publish the port
# to localhost only.
# Ubuntu 24.04 matches the runner the binaries are built on (they need glibc 2.39 and the GCC 13 C++ runtime).
FROM ubuntu:24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ARG TARGETARCH
COPY dist/linux-${TARGETARCH}/ /opt/facefusion/

ENV FACEFUSION_ADDR=0.0.0.0:7860
WORKDIR /data
EXPOSE 7860
ENTRYPOINT ["/opt/facefusion/facefusion"]
