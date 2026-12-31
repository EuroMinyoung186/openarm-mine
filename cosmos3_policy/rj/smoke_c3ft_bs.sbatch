#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --exclude=worker-node100,worker-node1000
# c3pr 12-29: 1-GPU test of the four fine-tunes (12 steps each, half / all windows rollouts), then checks what changed in the
# checkpoint and loads one run of each input type in the policy server. No training result is used.
set -uo pipefail
mkdir -p -- "${CODE_OUTPUT_DIR:-/tmp}"
V=/rlwrld-unified-checkpoints/minyoung/vwam; cd $V/vwam_c3pr; RR=$V/rj_runs/cosmos3_policy/openarm
export NPROC_PER_NODE=1 GBS=8 MAX_ITER=12 SAVE_ITER=12; rc=0
i=0
for M in idm rgbdrop; do for MODE in renderrgbcur rgbonly; do
  i=$((i + 1)); export RUN_NAME=smoke1229b_${MODE}_$M MASTER_PORT=$((21000 + SLURM_JOB_ID % 20000 + i)) MORE="trainer.logging_iter=1 scheduler.warm_up_steps=[2]"
  export ROLL_BALANCE=uniform,roll=$([ $MODE = rgbonly ] && echo 1.0 || echo 0.5)
  bash rj/train_c3ft_bs.sbatch $MODE $M > /tmp/$RUN_NAME.log 2>&1; r=$?; [ $r = 0 ] || rc=1
  echo "===== $MODE $M exit $r"
  grep -aE "c3-lora|rj-c3p|Traceback|Error|error:|missing|unexpected|C3FT_|iter_speed|MFU|mfu|[Ll]oss|recaption" /tmp/$RUN_NAME.log | cut -c1-260 | awk '!s[$0]++' | head -60
  [ $r = 0 ] || tail -40 /tmp/$RUN_NAME.log | cut -c1-300
done; done
.venv/bin/python - <<'P' || rc=1
import torch, torch.distributed.checkpoint as dcp
R='/rlwrld-unified-checkpoints/minyoung/vwam/rj_runs/cosmos3_policy/openarm/'
def load(p, pick):
    rd=dcp.FileSystemReader(p); md=rd.read_metadata().state_dict_metadata
    sd={k:torch.empty(v.size,dtype=v.properties.dtype) for k,v in md.items() if hasattr(v,'size') and pick(k)}
    dcp.load(sd,storage_reader=rd,no_dist=True); return sd,md
for mode in ('renderrgbcur','rgbonly'):
    src=R+f'c3edge_v5sq20_{mode}_b32_60k/checkpoints/iter_000060000/model'
    for m in ('idm','rgbdrop'):
        try: new,md=load(R+f'smoke1229b_{mode}_{m}/checkpoints/iter_000000012/model',lambda k:k.startswith('net.'))
        except Exception as e: print(mode,m,'no checkpoint',repr(e)[:200]); continue
        old,_=load(src,lambda k:k.startswith('net.'))
        ch=[k for k in old if k in new and not torch.equal(old[k],new[k])]; miss=[k for k in old if k not in new]
        lb=[k for k in new if 'lora_B' in k]; 
        print(f'{mode} {m}: base tensors {len(old)} changed {len(ch)} {ch[:8]} missing {len(miss)} | lora_B {len(lb)} nonzero {sum(bool(new[k].any()) for k in lb)}', flush=True)
P
for MODE in renderrgbcur rgbonly; do
  P=$((8300 + SLURM_JOB_ID % 90)); RUN=$RR/smoke1229b_${MODE}_idm
  timeout 900 .venv/bin/python rj/policy_server_c3policy.py --run $RUN --iter 12 --port $P --weights net --no-compile > /tmp/srv_$MODE.log 2>&1 & S=$!
  for t in $(seq 80); do grep -q "ready on" /tmp/srv_$MODE.log && break; kill -0 $S 2>/dev/null || break; sleep 5; done
  echo "===== server $MODE"; grep -aE "c3policy-server|c3-lora|Error|error" /tmp/srv_$MODE.log | cut -c1-300 | tail -12; grep -q "ready on" /tmp/srv_$MODE.log || { rc=1; tail -15 /tmp/srv_$MODE.log | cut -c1-300; }
  kill $S 2>/dev/null; wait $S 2>/dev/null
done
echo "SMOKE_DONE rc=$rc $(date -Is)"; exit $rc
