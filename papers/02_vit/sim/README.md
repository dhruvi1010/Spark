# Sim test: Transformers on MuJoCo data

Runs papers 01 (causal attention + RoPE) and 02 (ViT) on real simulator data instead of random tensors.

| step | file | uses | output |
|---|---|---|---|
| 1 | `collect.py` | `assets/scenes/pendulum.xml` | `outputs/02_vit/rollouts.npz` (states, actions) |
| 2 | `train_dynamics.py` | `01_attention_rope` | next-state prediction loss vs a copy-last-state baseline |
| 3 | `render_vit.py` | `02_vit` | rendered frames through the ViT, embedding plot vs pendulum angle |

Runs on CPU (Mac is fine). Needs `pip install -e ".[sim]"`.

```bash
python papers/02_vit/sim/collect.py
python papers/02_vit/sim/train_dynamics.py
python papers/02_vit/sim/render_vit.py
```
`MODEL_IMPL=solution` runs against the reference solutions.

## Done when
- `rollouts.npz` holds `states (N, T, 2)` and `actions (N, T, 1)`
- Transformer next-state loss is clearly below the copy-last-state baseline
- ViT maps `(B, 3, 32, 32)` frames to `(B, 16, D)` and the embedding plot tracks the angle
