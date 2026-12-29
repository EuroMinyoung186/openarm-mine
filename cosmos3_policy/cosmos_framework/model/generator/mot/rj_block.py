# rj 12-28: the OFFICIAL Cosmos3 policy layout (action tokens inside the gen tower, no separate ActionDiT) with
# "the action cannot read rgb". Per layer, two_way_attention runs as upstream; then the action rows are recomputed with
# the rgb item's keys/values left out (und text + render + action) and written over the upstream rows. The rgb and render
# rows are upstream's. Index tensors ride in the pack (graph inputs of the compiled layers, copied by from_mode_splits).
import torch

from cosmos_framework.model.attention import attention

LOGGED = [0]


def _host_vision(vis):
    h = getattr(vis, "host_sequence_indexes", None)
    return h if h is not None else vis.sequence_indexes.cpu()


def vision_rows(packed_seq, parity: int, frames: str = "all") -> torch.Tensor:
    """Packed positions of the rgb (0) or render (1) item's tokens of every [rgb, render] pair, on the host.
    frames: "all" | "current" (latent frame 0, the clean conditioning frame) | "future" (the rest)."""
    assert frames in ("all", "current", "future"), frames
    vis, n = packed_seq.vision, len(packed_seq.sample_lens)
    assert len(vis.tokens) == 2 * n, f"expects [rgb, render] per sample: {len(vis.tokens)} items / {n} samples"
    host, parts, off = _host_vision(vis), [], 0
    for span in vis.spans:
        if span.payload_index % 2 == parity:
            rows = host[off : off + span.sequence_len]
            if frames != "all":  # payload order is T, H, W; a span is one frame or the whole item
                n0 = int(span.payload_shape[-2]) * int(span.payload_shape[-1])  # tokens of one latent frame
                first = (torch.arange(span.sequence_len) + span.payload_start) < n0
                rows = rows[first if frames == "current" else ~first]
            parts.append(rows)
        off += span.sequence_len
    assert off == host.numel(), (off, host.numel())
    return torch.cat(parts).long()


def add_block_indexes(packed_seq, pack: dict, n_total: int, rgb_current: bool = False) -> None:
    """Puts rj_blk_{q,q_off,kv,kv_off} into ``pack``. rgb_current (user 12-28): the action reads the current rgb frame but
    not the future ones; the current rgb rows are recomputed the same way, else they would hand the future on to the action."""
    assert not pack.get("is_sharded", False), "block_action_rgb: no context parallel"
    if packed_seq.action is None or packed_seq.action.tokens is None:
        return
    lens = [int(x) for x in packed_seq.sample_lens]
    assert sum(lens) == n_total, (sum(lens), n_total)
    sid = torch.repeat_interleave(torch.arange(len(lens)), torch.tensor(lens))
    act = packed_seq.action.sequence_indexes.cpu().long().sort().values
    rgb = vision_rows(packed_seq, 0, "future" if rgb_current else "all")
    keep = torch.ones(n_total, dtype=torch.bool)
    keep[rgb] = False
    assert bool(keep[act].all()), "an action token sits on an rgb position"
    if rgb_current:
        act = torch.cat([act, vision_rows(packed_seq, 0, "current")]).sort().values
        assert bool(keep[act].all())
    kv = keep.nonzero().flatten()
    full, off = torch.zeros(n_total, dtype=torch.long), 0
    for length, mode in zip(packed_seq.split_lens, packed_seq.attn_modes):
        if mode != "causal":
            full[off : off + length] = 1
        off += length
    assert off == n_total and bool(full[act].all())
    row = full.cumsum(0) - 1
    dev, so = pack["full_only_seq"].device, pack["sample_offsets"]

    def offs(idx):
        c = torch.bincount(sid[idx], minlength=len(lens))
        return torch.cat([c.new_zeros(1), c.cumsum(0)]).to(device=dev, dtype=so.dtype)

    pack["rj_blk_q"], pack["rj_blk_q_off"] = row[act].to(dev), offs(act)
    pack["rj_blk_kv"], pack["rj_blk_kv_off"] = kv.to(dev), offs(kv)
    pack["rj_blk_max_q"] = int(torch.bincount(sid[act]).max())
    pack["rj_blk_max_kv"] = int(torch.bincount(sid[kv]).max())
    if LOGGED[0] < 2:
        LOGGED[0] += 1
        print(f"[rj-c3p] action cannot read {'future rgb (reads the current frame)' if rgb_current else 'rgb'}: samples {len(lens)}, "
              f"recomputed rows {act.numel()}, hidden rgb rows {rgb.numel()}, "
              f"kv rows {kv.numel()} of {n_total}", flush=True)


def blocked_action_rows(full_out, full_q, k_all, v_all, pack):
    q, kv = pack["rj_blk_q"], pack["rj_blk_kv"]
    res = attention(
        full_q.index_select(0, q).unsqueeze(0),
        k_all.index_select(0, kv).unsqueeze(0),
        v_all.index_select(0, kv).unsqueeze(0),
        cumulative_seqlen_Q=pack["rj_blk_q_off"],
        cumulative_seqlen_KV=pack["rj_blk_kv_off"],
        max_seqlen_Q=pack["rj_blk_max_q"],
        max_seqlen_KV=pack["rj_blk_max_kv"],
    ).squeeze(0).flatten(-2, -1)
    return full_out.index_copy(0, q, res.to(full_out.dtype))


def merge_render(model, data_batch: dict) -> bool:
    """``render_video`` -> [rgb, render] items per sample in [-1, 1], both denoised, one shared time grid
    (ActionExpertModel._rj_merge_render, rgb_future='predict'). A batch merged already is left as it is."""
    render = data_batch.pop("render_video", None)
    key = model.input_video_key
    if render is None:
        assert all(isinstance(v, (list, tuple)) and len(v) == 2 for v in data_batch[key]), "render_video missing"
        return True
    videos = data_batch[key]
    assert len(videos) == len(render), (len(videos), len(render))

    def norm(x):
        while isinstance(x, (list, tuple)):
            assert len(x) == 1, f"expected one clip per sample, got {len(x)}"
            x = x[0]
        x = x if x.dim() == 4 else x.squeeze(0)  # [C,T,H,W]
        assert x.dtype == torch.uint8, x.dtype
        return x.to(**model.tensor_kwargs_fp32) / 127.5 - 1.0

    data_batch[key] = [[norm(v), norm(r)] for v, r in zip(videos, render, strict=True)]
    for p in data_batch["sequence_plan"]:
        p.share_vision_temporal_positions = True
        p.generate_all_vision_items = True
    return True
