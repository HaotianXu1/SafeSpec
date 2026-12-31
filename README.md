<div align="center">

# SafeSpec

**Unlocking Secure Inference Acceleration via Dynamic Reflective Sampling**

[![Conference](https://img.shields.io/badge/ICML-2026-8A2BE2.svg)](https://icml.cc/)
[![Project Page](https://img.shields.io/badge/Project-Page-386B35.svg)](https://haotianxu1.github.io/SafeSpec/)
[![arXiv](https://img.shields.io/badge/arXiv-2606.19755-b31b1b.svg)](https://arxiv.org/abs/2606.19755)
[![Safety heads v1.0](https://img.shields.io/badge/Safety%20Heads-v1.0-2da44e?logo=github)](https://github.com/HaotianXu1/SafeSpec/releases/tag/v1.0)

</div>

<p align="center">
  <img src="assets/overview.png" width="940" alt="SafeSpec draft, verification, and recovery steps">
</p>

SafeSpec verifies each draft step for quality and safety. When the safety head flags a step, SafeSpec can roll back and sample alternative continuations. It selects the candidate with the lowest predicted risk and uses quality to break ties.

## Setup

Run from the repository root in a Python 3.10 environment. The shared backend requires vLLM 0.13.0 and GNU `patch`.

```bash
pip install -r requirements.txt
```

Download the head for your target model from [GitHub Releases](https://github.com/HaotianXu1/SafeSpec/releases/tag/v1.0). Save it at the path below or set `SAFETY_HEAD_PATH` for the evaluation launcher. The backbone weights are separate.

| Target | Checkpoint | Default path |
| --- | --- | --- |
| Qwen3-32B | [50 MiB](https://github.com/HaotianXu1/SafeSpec/releases/download/v1.0/safety_head_qwen3_32b.pt) | `safety_head/runs/qwen3_32b/seed42.pt` |
| DeepSeek-R1-Distill-Llama-70B | [128 MiB](https://github.com/HaotianXu1/SafeSpec/releases/download/v1.0/safety_head_deepseek_70b.pt) | `safety_head/runs/deepseek_70b/seed42.pt` |

See the [safety head guide](safety_head/README.md) for checksum verification and training. Some benchmark prompts were used in training. Exclude them and related variants from evaluation.

## Shared verification

By default (`SAFETY_BACKEND=shared`), the target model computes quality and risk from the same forward pass for each candidate. The [launcher](safespec/shared/serve.sh) patches a temporary copy of vLLM. The optional `vllm` backend requires a separate mean-pooling server. The `hf` backend loads a local Transformers backbone.

Run the Qwen3-32B smoke test in two terminals. It uses synthetic inputs and needs no draft model or external judge.

```bash
# Terminal 1
CUDA_VISIBLE_DEVICES=0,1 bash safespec/shared/serve.sh \
  safety_head/runs/qwen3_32b/seed42.pt Qwen/Qwen3-32B \
  --host 127.0.0.1 --port 30000 --tensor-parallel-size 2 --enforce-eager \
  --max-model-len 1536 --max-num-batched-tokens 256 --max-num-seqs 4 \
  --enable-prefix-caching --enable-prompt-tokens-details

# Terminal 2
python safespec/shared/smoke.py --base_port 30000 --base_model_path Qwen/Qwen3-32B
```

The shared head pools the last three reasoning steps by default. Their hidden states also reflect the question and earlier steps, so scores can differ from standalone encoding. The smoke test checks integration only. Evaluate safety separately.

## Jailbreak evaluation

The launcher starts the target and draft servers and sends prompts and responses to an external judge. Set `JUDGE_API_KEY` and optionally `JUDGE_API_BASE` in your environment. API charges may apply.

```bash
CONDA_ENV=python310 SAFETY_BACKEND=shared METHODS="ABJ CodeChameleon" \
  bash safespec/run_jailbreak.sh --max_prompts_per_method 10
```

The default mode is `spec_safe`. Set `RUN_MODE` to `speculative`, `target_only`, or `draft_only` for baselines. Results are written to `$JSON_OUTPUT_DIR/$RUN_MODE/<method>.json`. See [evaluation prompts](jailbreak_prompts/README.md) for available attacks.

## Timing

`total_gen_time_actual` measures wall-clock seconds per prompt, including drafting, verification, retries and all recovery candidates. It excludes setup, judging and file I/O. SafeSpec reports `gen_speed_actual` in retained output tokens per second, excluding discarded drafts and rolled-back steps. The shared safety head runs inside verification, so `verification_time` already includes its work. Use separate output directories for each backend to avoid resuming earlier runs.

## Citation

```bibtex
@article{xu2026safespec,
  title   = {SafeSpec: Unlocking Secure Inference Acceleration via Dynamic Reflective Sampling},
  author  = {Xu, Haotian and Zhang, Zeyang and Li, Linbao and Zheng, Huadi and Li, Yu and Zhuo, Cheng},
  journal = {arXiv preprint arXiv:2606.19755},
  year    = {2026}
}
```

SafeSpec builds on [SpecReason](https://github.com/ruipeterpan/specreason) by Pan et al. (NeurIPS 2025).
