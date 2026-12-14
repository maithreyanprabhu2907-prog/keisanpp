# Reproducible container build for FPTaylor (soarlab/FPTaylor)
FROM docker.io/ocaml/opam:ubuntu-24.04-ocaml-4.14
USER root
RUN apt-get update && apt-get install -y --no-install-recommends git make m4 && rm -rf /var/lib/apt/lists/*
USER opam
WORKDIR /home/opam
RUN opam install -y num && \
    git clone --depth 1 https://github.com/soarlab/FPTaylor.git && \
    cd FPTaylor && \
    eval $(opam env) && \
    make
ENV PATH="/home/opam/FPTaylor:${PATH}"
