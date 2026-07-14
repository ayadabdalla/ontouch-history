#!/usr/bin/env bash
# Runs once on container creation (see devcontainer.json postCreateCommand).
# Re-installs ontouch in editable mode (the bind-mount shadows the image's COPY)
# and builds the pyorbbecsdk C++ extension against the bind-mounted submodule,
# since its install/lib output lives on the host and must survive across images.
set -euo pipefail

pip install -e /ontouch

PYORBBECSDK_DIR=/ontouch/pyorbbecsdk
if ! compgen -G "$PYORBBECSDK_DIR/install/lib/pyorbbecsdk*.so" > /dev/null; then
  cmake -S "$PYORBBECSDK_DIR" -B "$PYORBBECSDK_DIR/build" \
    -Dpybind11_DIR="$(python -c 'import pybind11; print(pybind11.get_cmake_dir())')"
  cmake --build "$PYORBBECSDK_DIR/build" --parallel "$(nproc)"
  cmake --install "$PYORBBECSDK_DIR/build"
else
  echo "pyorbbecsdk already built, skipping."
fi
