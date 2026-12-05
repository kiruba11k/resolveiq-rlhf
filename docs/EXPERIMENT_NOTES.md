# ResolveIQ RLHF — Experiment Notes

## Observed training stages

| Stage | Recorded result |
|---|---|
| Base causal LM | Qwen/Qwen2.5-0.5B-Instruct |
| SFT | LoRA adapter; two training epochs |
| Human preferences | 41 valid preference pairs |
| Reward model | Pairwise training; best checkpoint restored from epoch 1 |
| Reward-model validation | 7/9 correct pairs (77.8%); preliminary only |
| PPO prompts | 16 intent-specific prompts |
| PPO updates | 16 logged rollout updates |
| Runtime | Google Colab / NVIDIA T4 |

## Held-out SFT/PPO comparison

The experiment generated one SFT and one PPO response for each of 46 held-out prompts. Both used deterministic decoding settings.

- 38 of 46 responses were exactly identical.
- 8 responses changed.
- Mean sequence similarity was 0.9416.
- Mean reward-model score was 3.3192 for SFT and 3.3143 for PPO.
- Reward-model wins: PPO 4, SFT 4, ties 38.

The result does not support a claim of aggregate improvement from PPO.

## Important implementation and reporting notes

- PPO policy adapter is initialized from the SFT adapter; it is not a standalone full model.
- The value head is a separate learned component and is stored as `value_head.pt`.
- The reward model is separate from the PPO policy.
- The reference model is frozen during PPO updates.
- KL regularization was computed across the vocabulary at each completion position for new rollouts.
- The reward-model validation set was very small.
- The human preference pairs, rollout prompts, and evaluation prompts are synthetic/task-specific data, not a representative production distribution.
- The evaluation compared generated text and proxy reward scores. It did not include a blinded human preference study of the 46 held-out pairs.

## What is not in this repository yet

The complete ResolveIQ application source, original Colab notebooks, executable training scripts, and full dependency lock file have not been committed here. Use the linked Hugging Face repositories for the stored model and dataset artifacts. Do not assume this repository currently provides a one-command reproduction path.
