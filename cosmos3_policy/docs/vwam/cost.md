# Why Base WAM + FRED costs about twice the Base WAM (MoT)

What one training step runs, read from the code (`cosmos_framework/model/generator/action_expert/network.py`,
`_fred_tap_forward`, `_fred_sd_loss`):

| Per step | Base WAM (MoT) | Base WAM + FRED |
|---|---|---|
| Backbone forwards | 1: the flow-matching forward, with the action expert | 3: the same forward; the student forward (live net, future latents at σ = 1, gradient on); the teacher forward (EMA net, σ = 0.25, no gradient, bf16) |
| Backbone backwards | 1 | 2: through the flow-matching forward and through the student forward |
| Clip | 3 latents | 4 latents (one history latent), in all three forwards |
| Extra modules | – | 36 student heads, 0.51B trainable parameters, and their EMA teacher heads, 0.51B fp32 buffers (1.9 GiB) |
| Extra communication | – | the EMA net is FSDP-sharded, so the teacher forward all-gathers it |

Measured at 64 × 60K on earlier Cosmos3 runs, both without the image augmentation, H200 × 4: 2.12 – 2.17 s/it
against 1.05 – 1.08, about 2.0×; peak memory 84.9 against 57.1 GiB allocated.

- The extra time is mostly the student pass, a second forward and backward through the 16B backbone, which is about
  one more Base WAM (MoT) step. The teacher pass is forward-only, about a third of a step. Counting backbone work
  alone gives about 2.3×; the measured 2.0× is lower because the action expert, the optimizer step and data loading
  run once either way.
- The history latent makes every pass a little longer; the text tokens do not change.
- Memory: the student pass keeps its activations until the backward, and the SD heads add parameters, optimizer
  state and the teacher buffers. The teacher pass frees its activations at once (no gradient).
- Distilling fewer layers (`VWAM_FRED_SD_LAYERS`) removes heads but not the passes: the student and teacher forwards
  still run the whole backbone.
