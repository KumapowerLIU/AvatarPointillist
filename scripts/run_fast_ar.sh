#!/usr/bin/env bash
# Same arguments as test_ar.py. Use a fresh --output_dir and a single allocated H100.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${PYTHON:-python}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    exec "$python_bin" "$root/test_ar.py" --help
fi
if [[ "${AP_AR_GRAPH:-0}" == 1 ]]; then
    echo 'Disable AP_AR_GRAPH before using the ring cache' >&2
    exit 2
fi
if [[ -z "${AP_AR_QUERY_LIB:-}" ]]; then
    AP_AR_QUERY_LIB=$(bash "$root/scripts/build_ar_query.sh")
fi
export AP_AR_QUERY_LIB AP_AR_FIX=1 AP_STABLE_INTERP=1
# Detect incompatible runtimes before loading the checkpoints or generating the prefix.
"$python_bin" - "$root" <<'PY'
import os, sys
sys.path.insert(0, sys.argv[1])
import torch
from avatarpointillist.argeometry.Transformer.single_query import SingleQuery
if torch.cuda.device_count() != 1:
    raise SystemExit('Expose a single allocated H100 through CUDA_VISIBLE_DEVICES')
SingleQuery(torch.device('cuda', 0), os.environ['AP_AR_QUERY_LIB'])
PY
exec "$python_bin" "$root/test_ar.py" --fast_ar "$@"
