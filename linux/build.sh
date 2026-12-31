#!/bin/sh
# Builds bin/StyxLinuxLoader.addon64 with mingw-w64.
set -e
cd "$(dirname "$0")/.."
mkdir -p bin
x86_64-w64-mingw32-gcc -shared -O2 -s -Wall -Wextra -o bin/StyxLinuxLoader.addon64 linux/loader.c
echo "Build OK: bin/StyxLinuxLoader.addon64"
