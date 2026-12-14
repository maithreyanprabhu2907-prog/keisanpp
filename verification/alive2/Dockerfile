# Reproducible container build for Alive2 (AliveToolkit/alive2) using prebuilt Arch LLVM + Z3
FROM docker.io/archlinux:latest
RUN pacman -Syu --noconfirm --needed base-devel cmake ninja git re2c python llvm clang z3
WORKDIR /opt
RUN git clone --depth 1 https://github.com/AliveToolkit/alive2.git && \
    cmake -B alive2-build -S alive2 -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_TV=1 && \
    cmake --build alive2-build --target alive-tv
ENV PATH="/opt/alive2-build:${PATH}"
