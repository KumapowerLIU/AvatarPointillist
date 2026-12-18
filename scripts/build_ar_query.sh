#!/usr/bin/env bash
# Build the optional, numerically matched SM90 / torch 2.6.0+cu124 decode kernel.
# Only the resulting library path is printed to stdout.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
src="$root/avatarpointillist/argeometry/Transformer/single_query.cu"
target=${1:-"$root/outputs/ar-native"}
nvcc=${NVCC:-${CUDA_HOME:-/usr/local/cuda}/bin/nvcc}
if [[ ! -x "$nvcc" ]]; then nvcc=$(command -v nvcc); fi
if ! "$nvcc" --version | grep -q 'release 12\.4,'; then
    echo 'The tested single-query build requires CUDA toolkit 12.4' >&2
    exit 1
fi
mkdir -p "$target"
target=$(cd "$target" && pwd)
# Bash before 4.4 treats an empty array as unset under nounset. Positional
# parameters preserve a compiler path containing spaces and also allow no flag.
set --
if [[ -n "${CXX:-}" ]]; then set -- -ccbin "$CXX"; fi
tmp=$(mktemp -d "$target/build.XXXXXXXX")
trap 'rm -f "$tmp/libap_query.so"; rmdir "$tmp"' EXIT
"$nvcc" "$@" -O3 -std=c++17 --fmad=false -arch=sm_90 -Xcompiler -fPIC \
    --shared --cudart=shared "$src" -o "$tmp/libap_query.so"
digest=$(sha256sum "$tmp/libap_query.so" | cut -d' ' -f1)
output="$target/libap_query-$digest.so"
mv "$tmp/libap_query.so" "$output"
printf '%s\n' "$output"
