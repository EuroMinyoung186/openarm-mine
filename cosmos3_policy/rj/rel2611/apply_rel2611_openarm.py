"""rj 11-26: OpenArm on the release-2026-11 (no long video) recipe, in the vwam_rj2 worktree.

User (11-26): "suhyeok/release-2026-11-no-long-video 의 아키텍쳐, fine tuning 전(Cosmos3-Nano)에서 시작, stride 등은
OpenArm 에 맞게 / 쥐는 구간 샘플링은 오른손 닫힘으로 켬 / 일단 세팅만". What the release recipe sets on the reference,
carried over (examples/_vwam_robodojo.sh): ActionDiT 30 blocks on backbone layers 0..29, the action's own sigma
(independent_action_schedule), detach_backbone_kv (the action loss trains the ActionDiT only), init scratch from
Cosmos3-Nano, critical-phase window density + task balance on the training stream. Stays OpenArm: 32 actions at 20 Hz,
every 4th frame (9-frame clip), 256 tier, our rgb aug (crop_weak), the render stream / block_action_rgb / item embed.
"""
from pathlib import Path

R = Path("/rlwrld-unified-checkpoints/minyoung/vwam/vwam_rj2")


def edit(rel, old, new, count=1):
    p = R / rel
    s = p.read_text()
    assert s.count(old) == count, (rel, old[:70], s.count(old))
    p.write_text(s.replace(old, new))
    print("edited", rel)


DS = "cosmos_framework/data/generator/action/datasets/openarm_render_dataset.py"
edit(DS,
     "        rgb_aug: str | None = None,\n    ) -> None:",
     "        rgb_aug: str | None = None,\n"
     "        critical_phase: bool = False,\n"
     "        task_balance: str | None = None,\n"
     "        hand_npz: str | None = None,\n"
     "    ) -> None:")
edit(DS,
     "        self._win_offsets = np.concatenate([[0], np.cumsum(n_win)])  # [E+1]\n",
     "        self._win_offsets = np.concatenate([[0], np.cumsum(n_win)])  # [E+1]\n"
     "        self._init_sampling_weights(index_path, n_win, bool(critical_phase), task_balance, hand_npz)\n"
     "\n"
     "    # ---- release-2026-11 training-stream options (rj 11-26) -------------------------------------------------\n"
     "    def _task_of(self, ep: dict) -> str:\n"
     "        \"\"\"Task = source + object: sim_<obj> (sim_left_<obj> for the mirrored left-hand set) or v3_<obj>.\"\"\"\n"
     "        parts = Path(self._roots[ep[\"root\"]][\"data\"]).parts\n"
     "        obj = parts[-2] if parts[-1] == \"lerobot\" else parts[-1]\n"
     "        path = \"/\".join(parts)\n"
     "        src = \"v3\" if \"teleop_v3\" in path else (\"sim_left\" if \"s2l_left\" in path else \"sim\")\n"
     "        return f\"{src}_{obj}\"\n"
     "\n"
     "    def _init_sampling_weights(self, index_path, n_win, critical_phase, task_balance, hand_npz) -> None:\n"
     "        \"\"\"critical_phase.py on OpenArm: window density from the hands' closing / opening (the release weights\n"
     "        RoboDojo's gripper transitions), block weights for equal windows per task. Both None when off; deterministic\n"
     "        numpy, so every rank and worker gets the same arrays.\"\"\"\n"
     "        from cosmos_framework.data.generator.action.critical_phase import (critical_phase_scores, parse_task_balance,\n"
     "                                                                         task_block_weights, window_density)\n"
     "\n"
     "        self._window_density = self._block_weight = None\n"
     "        task_balance = parse_task_balance(task_balance)\n"
     "        if not (critical_phase or task_balance):\n"
     "            return\n"
     "        eps, msg = self._episodes, [f\"{len(n_win)} episode blocks, {int(n_win.sum())} windows\"]\n"
     "        if task_balance:\n"
     "            tasks = np.asarray([self._task_of(e) for e in eps])\n"
     "            self._block_weight = task_block_weights(tasks, n_win)\n"
     "            uniq = {t: round(float(self._block_weight[tasks == t][0]), 3) for t in np.unique(tasks)}\n"
     "            msg.append(f\"task_balance=uniform weight per task {uniq}\")\n"
     "        if critical_phase:\n"
     "            npz = np.load(hand_npz or str(Path(index_path).with_name(Path(index_path).stem + \"_hand.npz\")))\n"
     "            row = {k: i for i, k in enumerate(npz[\"keys\"].tolist())}\n"
     "            off, tr = npz[\"offsets\"], npz[\"trace\"]\n"
     "            sig, starts, counts, s0 = [], [], [], 0\n"
     "            for e in eps:   # the window rows [start, length): windows = n - chunk, as critical_phase_scores counts them\n"
     "                i = row[f\"{e['root']}:{int(e['episode_index'])}\"]\n"
     "                t = tr[off[i] + int(e.get(\"start\", 0)) : off[i] + int(e[\"length\"])]\n"
     "                sig.append(t), starts.append(s0), counts.append(len(t))\n"
     "                s0 += len(t)\n"
     "            scores, first_k, n_events = critical_phase_scores(np.concatenate(sig), starts, counts, self._chunk_length)\n"
     "            assert scores.size == int(n_win.sum()), (scores.size, int(n_win.sum()))\n"
     "            density, st = window_density(scores, first_k, block_lengths=n_win, block_weights=self._block_weight)\n"
     "            self._window_density = None if bool((density == 1.0).all()) else density\n"
     "            msg.append(f\"critical_phase hands events/episode={n_events / len(eps):.2f} scored={st['frac_scored']:.3f} \"\n"
     "                       f\"rho={st['rho']:.3f} density min/median/max={density.min():.2f}/{np.median(density):.2f}/\"\n"
     "                       f\"{density.max():.2f} fallback={st['fallback']}\")\n"
     "        print(\"[rj] OpenArmRenderDataset sampling: \" + \" | \".join(msg), flush=True)\n"
     "\n"
     "    def get_window_density(self):\n"
     "        return self._window_density\n"
     "\n"
     "    def get_block_weights(self):\n"
     "        return self._block_weight\n")

SFT = "cosmos_framework/data/generator/action/datasets/action_sft_dataset.py"
edit(SFT,
     "    iterable_shuffle: bool = True,\n    episode_shuffle_seed: int = 42,\n) -> Dataset:\n"
     "    \"\"\"``OpenArmRenderDataset`` through ``ActionTransformPipeline``, as ``get_action_an24_render_sft_dataset``.\"\"\"",
     "    iterable_shuffle: bool = True,\n    episode_shuffle_seed: int = 42,\n"
     "    critical_phase: bool = False,\n    task_balance: str | None = None,\n) -> Dataset:\n"
     "    \"\"\"``OpenArmRenderDataset`` through ``ActionTransformPipeline``, as ``get_action_an24_render_sft_dataset``.\"\"\"")
edit(SFT,
     "        state_prefix=state_prefix,\n        use_render=use_render,\n    )\n    transform = ActionTransformPipeline(",
     "        state_prefix=state_prefix,\n        use_render=use_render,\n"
     "        critical_phase=critical_phase,\n        task_balance=task_balance,\n"
     "    )\n    transform = ActionTransformPipeline(")

EXP = "cosmos_framework/configs/base/experiment/action/posttrain_config/action_expert_openarm_rj_nano.py"
edit(EXP,
     "_RATIO = int(os.environ.get(\"OA_ACTION_VIDEO_FREQ_RATIO\", \"4\"))\n",
     "_RATIO = int(os.environ.get(\"OA_ACTION_VIDEO_FREQ_RATIO\", \"4\"))\n"
     "# rj 11-26 release-2026-11: training-stream options (rj/train_openarm.sh sets them for OA_RECIPE=rel2611)\n"
     "_CRITICAL_PHASE = os.environ.get(\"OA_CRITICAL_PHASE\", \"0\") == \"1\"\n"
     "_TASK_BALANCE = os.environ.get(\"OA_TASK_BALANCE\", \"off\")\n")
edit(EXP,
     "            iterable_shuffle=True,\n            episode_shuffle_seed=42,\n        ),\n",
     "            iterable_shuffle=True,\n            episode_shuffle_seed=42,\n"
     "            critical_phase=_CRITICAL_PHASE,\n            task_balance=_TASK_BALANCE,\n        ),\n")

TR = "rj/train_openarm.sh"
edit(TR,
     "export OA_INDEX=\"${OA_INDEX:-$V/openarm_index/oa_sim.json}\"\n",
     "export OA_INDEX=\"${OA_INDEX:-$V/openarm_index/oa_sim.json}\"\n"
     "# rj 11-26: this worktree (vwam_rj2) is the release-2026-11 (no long video) branch; OA_RECIPE=rel2611 (default here)\n"
     "# switches on its recipe: ActionDiT 30 blocks, the action's own sigma, detach_backbone_kv, critical-phase density\n"
     "# from the hands (needs <index>_hand.npz, rj/rel2611/prep_openarm_hand.py), task balance (OA_TASK_BALANCE).\n"
     "OA_RECIPE=\"${OA_RECIPE:-rel2611}\"\n"
     "case \"$OA_RECIPE\" in rel2611 | ref) ;; *) _die \"OA_RECIPE=$OA_RECIPE (rel2611 | ref)\" ;; esac\n"
     "if [[ \"$OA_RECIPE\" == rel2611 ]]; then\n"
     "    export OA_CRITICAL_PHASE=\"${OA_CRITICAL_PHASE:-1}\" OA_TASK_BALANCE=\"${OA_TASK_BALANCE:-off}\"\n"
     "    [[ \"$OA_CRITICAL_PHASE\" == 0 || -f \"${OA_INDEX%.json}_hand.npz\" ]] \\\n"
     "        || _die \"OA_CRITICAL_PHASE=1 needs ${OA_INDEX%.json}_hand.npz (rj/rel2611/prep_openarm_hand.py)\"\n"
     "fi\n")
edit(TR,
     "RUN_NAME=\"${RUN_NAME:-oa_${DATA_TAG}_${RJ_VARIANT}_b${GBS}_${LEN}$([[ $SMOKE == 1 ]] && echo _smoke)}\"\n",
     "RUN_NAME=\"${RUN_NAME:-oa_${DATA_TAG}_${RJ_VARIANT}$([[ $OA_RECIPE == rel2611 ]] && echo _rel)_b${GBS}_${LEN}$([[ $SMOKE == 1 ]] && echo _smoke)}\"\n")
edit(TR,
     "    \"model.config.rectified_flow_training_config.independent_action_schedule=False\"\n",
     "    \"model.config.rectified_flow_training_config.independent_action_schedule=$([[ $OA_RECIPE == rel2611 ]] && echo True || echo False)\"\n")
edit(TR,
     "[[ \"$SMOKE\" == 1 ]] && TAIL_OVERRIDES+=(",
     "[[ \"$OA_RECIPE\" == rel2611 ]] && TAIL_OVERRIDES+=(\n"
     "    \"model.config.action_expert.detach_backbone_kv=True\"\n"
     "    \"model.config.action_expert.num_layers=${OA_ACTION_LAYERS:-30}\"\n"
     ")\n"
     "[[ \"$SMOKE\" == 1 ]] && TAIL_OVERRIDES+=(")
edit(TR,
     "variant=${RJ_VARIANT} run=${RUN_NAME}",
     "variant=${RJ_VARIANT} recipe=${OA_RECIPE} critical_phase=${OA_CRITICAL_PHASE:-0} task_balance=${OA_TASK_BALANCE:-off} run=${RUN_NAME}")
print("REL2611_EDITS_OK")
