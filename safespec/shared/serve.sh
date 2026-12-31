#!/usr/bin/env bash
# Usage: serve.sh HEAD.pt MODEL [vllm serve options...]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export SAFESPEC_HEAD=$(realpath "${1:?pass a safety head checkpoint}")
test -f "$SAFESPEC_HEAD"
shift
src=$(python - <<'PY'
from importlib.metadata import distribution
pkg = distribution("vllm")
if pkg.version.split("+")[0] != "0.13.0":
    raise SystemExit("SafeSpec shared verifier requires vllm==0.13.0")
print(pkg.locate_file("vllm"))
PY
)
tmp=$(mktemp -d)
pid=
cleanup() {
    if [[ -n "$pid" ]]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" || true
    fi
    rm -rf "$tmp"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
# Patch a private copy. Share binary extensions with the installed wheel.
python - "$src" "$tmp/vllm" <<'PY'
import os, shutil, sys
def copy(src, dst):
    if src.endswith(".so"):
        os.symlink(src, dst)
    else:
        shutil.copyfile(src, dst)
shutil.copytree(*sys.argv[1:], copy_function=copy,
                ignore=shutil.ignore_patterns("__pycache__"))
PY
patch -s -F0 -p1 -d "$tmp/vllm" < "$here/vllm-0.13.0.patch"
export PYTHONPATH="$tmp:$here:$here/../../safety_head${PYTHONPATH:+:$PYTHONPATH}"
vllm serve "$@" &
pid=$!
wait "$pid"
