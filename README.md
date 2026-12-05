# ResolveIQ — Experimental RLHF for Retail Customer Support

ResolveIQ is an experimental retail customer-support assistant research project exploring a complete language-model alignment workflow:

**Supervised fine-tuning (SFT) → human preference collection → reward modeling → PPO optimization → held-out evaluation.**

The experiment uses a small instruction-tuned language model and synthetic retail-support data. It is intended as an engineering/research demonstration of an RLHF pipeline, not as a production-ready customer-support system.

## Project artifacts

- **PPO model artifacts:** [KirubaLS/resolveiq-ppo-lora](https://huggingface.co/KirubaLS/resolveiq-ppo-lora)
- **Research dataset and source splits:** [KirubaLS/resolveiq-research-artifacts](https://huggingface.co/KirubaLS/resolveiq-research-artifacts)
- **SFT adapter:** [KirubaLS/resolveiq-sft-lora](https://huggingface.co/KirubaLS/resolveiq-sft-lora)

The Hugging Face PPO repository contains the policy LoRA adapter, value head, PPO configuration, training metrics, rollout results, README/model card, and held-out evaluation artifacts.

## Experimental workflow

### 1. Supervised fine-tuning

A Qwen2.5-0.5B-Instruct causal language model was adapted with LoRA for retail customer-support instructions. The SFT stage provides the initial policy used by the subsequent preference optimization experiment.

### 2. Human preference collection

Candidate responses were compared by human review. The resulting preference dataset contains **41 valid chosen/rejected pairs** across the supported intent set. Five additional candidate pairs were marked as both poor and excluded from pairwise training.

### 3. Reward model

A scalar reward model was trained using a pairwise preference objective. The held-out preference split contained only nine pairs, so its reported validation result is preliminary and should not be treated as a robust estimate of generalization.

### 4. PPO optimization

The PPO experiment used:
- A trainable SFT-initialized LoRA policy.
- A frozen reference policy.
- A separately trained, frozen reward model.
- A trainable value head.
- A clipped policy objective and value loss.
- Token-wise full-distribution KL regularization against the reference policy.

The experiment completed **16 logged rollout updates across 16 intent-specific prompts**. These are small-scale experimental updates, not an extensive PPO training run.

### 5. Held-out evaluation

SFT and PPO generations were compared on **46 held-out prompts covering 46 intents**. Decoding used the same deterministic generation settings for both policies.

| Evaluation measure | Result |
|---|---:|
| Held-out prompts | 46 |
| Exact response matches | 38 |
| Changed responses | 8 |
| Mean response similarity | 0.9416 |
| Mean SFT reward-model score | 3.3192 |
| Mean PPO reward-model score | 3.3143 |
| PPO reward-model wins | 4 |
| SFT reward-model wins | 4 |
| Ties | 38 |

**Interpretation:** This evaluation did not demonstrate an aggregate reward-model score improvement for PPO over SFT. The reward model is itself a proxy and these results are not a substitute for blinded human quality evaluation. No claim is made that PPO outperforms SFT.

## Model details

- Base model: `Qwen/Qwen2.5-0.5B-Instruct`
- Fine-tuning: LoRA / PEFT
- Preference optimization: pairwise reward modeling
- RL algorithm: Proximal Policy Optimization (PPO)
- Reference regularization: token-wise full-distribution KL
- Runtime used for the experiment: Google Colab with an NVIDIA T4 GPU

## Repository contents

This repository currently serves as the **project overview and artifact index**.

```text
resolveiq-rlhf/
└── README.md
```

Training artifacts and evaluation tables are linked from the Hugging Face repositories above. The full original application source code and executable training notebooks are **not included in this GitHub repository yet**.

## Reproducibility notes

To reconstruct the experiment, use the linked SFT adapter, research dataset repository, PPO adapter/value head/configuration, and evaluation artifacts. The PPO adapter is not a standalone model: it depends on its base model and the corresponding SFT initialization. The separate reward model and the application components must also be available for reproducing the complete workflow.

The current artifact set documents the experiment, but this repository does not yet provide a one-command end-to-end reproduction script.

## Safety and scope

ResolveIQ is a synthetic retail-support research assistant. Refund-related operations in the broader application concept are proposals for human review, not automatic money transfers. The experimental language model should not be trusted to execute real commerce actions without application-level validation, authorization, and human oversight.

## Limitations

- Synthetic data and a small preference set.
- Only nine held-out preference pairs for the reward-model validation split.
- Sixteen PPO rollout prompts and one optimizer update per rollout in this experiment.
- Forty-six held-out prompts for the SFT/PPO comparison.
- Reward-model scores are uncalibrated proxy scores.
- The held-out comparison did not show aggregate PPO reward-model improvement.
- No production-readiness, safety certification, or benchmark superiority is claimed.

## Acknowledgement

Built as an individual applied ML/RLHF engineering project to study preference learning, reward modeling, PPO, KL-constrained policy updates, and evaluation for customer-support language models.
