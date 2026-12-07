FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build git gdb valgrind \
    python3 python3-dev python3-numpy python3-pytest \
    libboost-python-dev libgtest-dev \
    && rm -rf /var/lib/apt/lists/*

USER ubuntu
WORKDIR /work
CMD ["bash"]
