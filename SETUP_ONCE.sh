#!/usr/bin/env bash
# Installs what the build needs beyond a C++17 compiler and make.
#
# Run once before `make exe`:
#
#     bash SETUP_ONCE.sh
#
# The digit reader itself needs nothing but the standard library: the image
# decoder is vendored under external/. GLFW is only for the loss plot that the
# XNOR demo draws, so if it cannot be installed the reader still builds and
# runs; `make exe` does not link it.

set -u

echo "== checking for GLFW (needed only by the optional loss plot) =="

if pkg-config --exists glfw3 2>/dev/null; then
    echo "   already present: $(pkg-config --modversion glfw3)"
    exit 0
fi

if command -v apt-get >/dev/null 2>&1; then
    echo "   installing libglfw3-dev with apt"
    sudo apt-get update -qq && sudo apt-get install -y libglfw3-dev
elif command -v brew >/dev/null 2>&1; then
    echo "   installing glfw with brew"
    brew install glfw
else
    echo "   no apt-get or brew found; skipping"
fi

if pkg-config --exists glfw3 2>/dev/null; then
    echo "   GLFW ready"
else
    echo "   GLFW not available. This is not fatal:"
    echo "   'make exe' and './bin/main' do not need it. Only 'make plot',"
    echo "   which draws the XNOR training curve, does."
fi

exit 0
