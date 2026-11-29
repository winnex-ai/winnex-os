#!/usr/bin/env bash
# build_wheel.sh — a wheel that carries the engine.
#
# WHY A CONTAINER
# ---------------
# The engine links against libssl.so.3. There are two OpenSSL ABI generations in
# use -- 1.1 and 3.0 -- and a binary linked against one does not load with the
# other. Measured: a wheel built in manylinux_2_28 (OpenSSL 1.1.1) installed on
# Ubuntu 22.04 (OpenSSL 3.0) and failed with "libssl.so.1.1: cannot open shared
# object file". The wheel was correct and unusable.
#
# manylinux_2_34 is AlmaLinux 9: glibc 2.34 and OpenSSL 3. That is the floor
# every distribution released since late 2021 meets, and it matches the OpenSSL
# ABI the target machines have.
#
# WHAT SHIPS
# ----------
#   winnex_code/bin/winnex-code   the engine, stripped
#   winnex_code/*.py              the front end
#
# There is no dependency at runtime: the engine is a binary and the front end is
# Python with an optional Rich.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(dirname "$HERE")"

say() { printf '\033[1;36mwheel\033[0m %s\n' "$*"; }
die() { printf '\033[1;31mwheel\033[0m %s\n' "$*" >&2; exit 1; }

command -v docker >/dev/null || die "docker is needed to build a portable wheel"

say "building the engine inside manylinux_2_34"
docker run --rm \
    -v "$PROJECT:/src" \
    -w /src \
    quay.io/pypa/manylinux_2_34_x86_64 \
    bash -c '
        set -euo pipefail
        dnf install -y --setopt=install_weak_deps=False \
            cmake ninja-build openssl-devel gcc-c++ >/dev/null
        rm -rf build-wheel
        cmake -S . -B build-wheel -G Ninja -DCMAKE_BUILD_TYPE=Release \
            > /dev/null
        cmake --build build-wheel --target winnex -j"$(nproc)" >/dev/null
        strip build-wheel/winnex-code
        cp build-wheel/winnex-code python/winnex_code/bin/winnex-code
        chmod +x python/winnex_code/bin/winnex-code
        echo "engine: $(du -h python/winnex_code/bin/winnex-code | cut -f1)"
        # What it links against is the contract with the user. Printed so a
        # build that picks up a newer symbol fails here, not on their machine.
        echo "linked against:"
        ldd python/winnex_code/bin/winnex-code | sed "s/^/  /"
    '

say "building the wheel"
rm -rf "$PROJECT/dist"
python3 -m pip install --quiet --upgrade build
(cd "$HERE" && python3 -m build --wheel --outdir "$PROJECT/dist")

say "done"
ls -la "$PROJECT/dist"/*.whl
