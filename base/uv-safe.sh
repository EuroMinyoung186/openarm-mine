#!/usr/bin/env bash
# uv wrapper that protects this directory's cu128 venv (see UPSTREAM.md, "venv").
#
# A bare `uv run` here once re-resolved the project's DEFAULT dependency group and replaced the cu128
# venv with torch 2.10.0+cu130 (cu128/cu130 are optional groups, so a default sync drops them).
# Imports kept working while GPU jobs died with NCCL 2.28.9 (a cu13 build).
#
# - Read-only calls (run / tool / pip list ...) run with UV_NO_SYNC=1 and UV_FROZEN=1, so they can
#   neither re-resolve the venv nor rewrite uv.lock.
# - Mutating calls (sync / add / remove / lock / venv / init / build / publish / pip install|uninstall|sync)
#   are refused unless C3_UV_ALLOW_MUTATE=1 is set explicitly.
#
# Usage:
#   ./uv-safe.sh run python -m pytest cosmos_framework/checkpoint/dcp_ema_rename_test.py -q
#   C3_UV_ALLOW_MUTATE=1 ./uv-safe.sh sync --all-extras --group=cu128-train
set -uo pipefail

CORRECT_SYNC="uv sync --all-extras --group=cu128-train"

if [ $# -eq 0 ]; then
  sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit 2
fi

SUB=""
for a in "$@"; do
  case "$a" in -*) continue ;; *) SUB="$a"; break ;; esac
done

refuse() {
  cat >&2 <<EOF
[uv-safe] refused: 'uv $SUB' would re-resolve or overwrite this directory's .venv ($1).
  This venv is cu128 (torch 2.10.0+cu128, nvidia-nccl-cu12 2.27.5). A sync without the group
  replaces the CUDA backend. If you really mean it:
      C3_UV_ALLOW_MUTATE=1 $(basename "${BASH_SOURCE[0]}") sync --all-extras --group=cu128-train
  Upstream's setup instructions recommend '--group=cu130-train'; on a CUDA 12 driver stack that
  replaces the working backend (UPSTREAM.md, "venv").
EOF
  exit 3
}

MUTATING=0
case "$SUB" in
  sync | add | remove | lock | venv | init | build | publish)
    [ "${C3_UV_ALLOW_MUTATE:-0}" = "1" ] || refuse "it changes the venv or the lock"
    MUTATING=1
    ;;
  pip)
    PIPSUB=""; seen=0
    for a in "$@"; do
      case "$a" in -*) continue ;; pip) [ "$seen" = 1 ] || { seen=1; continue; } ;; esac
      if [ "$seen" = 1 ]; then PIPSUB="$a"; break; fi
    done
    case "$PIPSUB" in
      install | uninstall | sync)
        SUB="pip $PIPSUB"
        [ "${C3_UV_ALLOW_MUTATE:-0}" = "1" ] || refuse "it changes site-packages"
        MUTATING=1
        ;;
    esac
    ;;
esac

if [ "$MUTATING" = "1" ]; then
  echo "[uv-safe] mutation allowed (C3_UV_ALLOW_MUTATE=1): uv $*  (canonical rebuild: $CORRECT_SYNC)" >&2
  uv "$@"
  rc=$?
  echo "[uv-safe] uv exit=$rc. A clean import is not proof the GPU path works: check torch CUDA major," >&2
  echo "[uv-safe]   NCCL 2.27.x and the absence of cu13 wheels on a GPU node before training." >&2
  exit $rc
fi

export UV_NO_SYNC=1
export UV_FROZEN=1
exec uv "$@"
