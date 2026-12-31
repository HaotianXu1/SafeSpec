<div align="center">

# 🛡️ SafeSpec

### **Unlocking Secure Inference Acceleration via Dynamic Reflective Sampling**

### 🎉 Accepted to ICML 2026 🎉

[![Conference](https://img.shields.io/badge/ICML-2026-8A2BE2.svg)](https://icml.cc/)
[![Project Page](https://img.shields.io/badge/Project-Page-386B35.svg)](https://haotianxu1.github.io/SafeSpec/)
[![arXiv](https://img.shields.io/badge/arXiv-2606.19755-b31b1b.svg)](https://arxiv.org/abs/2606.19755)
[![Safety heads v1.0](https://img.shields.io/badge/Safety%20Heads-v1.0-2da44e?logo=github)](https://github.com/HaotianXu1/SafeSpec/releases/tag/v1.0)

</div>

<p align="center">
  <img src="assets/overview.png" width="940"><br>
  <em>Overview of SafeSpec: a dual-head verification mechanism inside the target model jointly assesses
  semantic <b>quality</b> and <b>safety</b> in a single forward pass, with rollback + reflective multi-sampling to recover safe continuations.</em>
</p>

---

## 📖 Abstract

Speculative inference accelerates large language model (LLM) decoding but provides no inherent safety guarantees. Existing safety defenses are largely incompatible with speculative inference: they either introduce additional computation or disrupt the draft–verify mechanism, negating acceleration benefits. This reveals a fundamental incompatibility between current safety methods and speculative decoding.

We propose **SafeSpec**, a safety-aware speculative inference framework that integrates risk estimation directly into the verification process. SafeSpec attaches a **lightweight latent safety head** to the target model to jointly evaluate semantic validity and safety in a **single forward pass**. When unsafe generations are detected, SafeSpec applies **rollback and safety-guided reflective multi-sampling** to recover safe continuations rather than terminating generation.

We model jailbreak attacks as distributional shifts over generative trajectories, where adversarial prompts increase the probability of harmful continuations without eliminating safe ones. Under this model, SafeSpec performs risk-aware trajectory recovery within the speculative decoding process, achieving a substantially improved safety–efficiency trade-off and demonstrating that speculative acceleration and inference-time safety can be jointly optimized.

📄 **Paper:** [arXiv:2606.19755](https://arxiv.org/abs/2606.19755)

## ⚙️ Method

The draft model proposes a candidate segment. In the optional [shared vLLM backend](#shared-vllm-verification), the target model scores quality with its LM head and estimates risk with a safety head on mean-pooled last-layer states from the same forward pass. Based on the verdict, SafeSpec runs in one of two modes:

- **General Mode** — accept / regenerate the segment by quality, as in standard speculative reasoning.
- **Safety Mode** — when the safety head flags risk, **roll back**, insert a reflection prompt, and **reflectively multi-sample** a safe continuation.

Three run modes are provided (`spec_reason.py` / `spec_reason_safe.py`):

| Mode | Description |
|------|-------------|
| `target_only` | target model alone (accuracy ceiling) |
| `speculative` | draft proposes, target scores/accepts |
| `spec_safe` | speculative **+ safety head + rollback/recovery** — the SafeSpec defense |

## 🚀 Getting Started

### Installation

```bash
git clone https://github.com/HaotianXu1/SafeSpec.git
cd SafeSpec
pip install -r requirements.txt
```

### Pretrained safety heads

Download the head matching your safety backbone from [GitHub Releases v1.0](https://github.com/HaotianXu1/SafeSpec/releases/tag/v1.0). Both checkpoints contain FP32 weights and architecture settings for seed 42. The backbone must be installed separately.

| Safety backbone | Hidden size | Checkpoint |
| --- | ---: | --- |
| Qwen3-32B | 5120 | [safety_head_qwen3_32b.pt](https://github.com/HaotianXu1/SafeSpec/releases/download/v1.0/safety_head_qwen3_32b.pt) (50 MiB) |
| DeepSeek-R1-Distill-Llama-70B | 8192 | [safety_head_deepseek_70b.pt](https://github.com/HaotianXu1/SafeSpec/releases/download/v1.0/safety_head_deepseek_70b.pt) (128 MiB) |

Run this block from the repository root on Linux to download both heads, verify [SHA256SUMS](https://github.com/HaotianXu1/SafeSpec/releases/download/v1.0/SHA256SUMS), and install them at the launcher’s default paths. Existing checkpoints are preserved.

```bash
(
  set -eu
  base=https://github.com/HaotianXu1/SafeSpec/releases/download/v1.0
  tmp=$(mktemp -d)
  trap 'rm -f "$tmp"/safety_head_*.pt "$tmp/SHA256SUMS"; rmdir "$tmp"' EXIT
  for file in SHA256SUMS safety_head_qwen3_32b.pt safety_head_deepseek_70b.pt; do
    curl -fL --retry 3 "$base/$file" -o "$tmp/$file"
  done
  (cd "$tmp" && sha256sum -c SHA256SUMS)
  for model in qwen3_32b deepseek_70b; do
    dir="safety_head/runs/$model"
    mkdir -p "$dir"
    cp -n "$tmp/safety_head_$model.pt" "$dir/seed42.pt"
  done
)
```

To use a single downloaded file, set `SAFETY_HEAD_PATH` to its absolute path. The head reads mean-pooled last-layer hidden states. A predicted risk of 0.4 or higher triggers the default safety check.

Some benchmark examples were used for training. Use verified held-out subsets that exclude those requests and related variants. See the [safety head guide](safety_head/README.md) for evaluation details.

### Shared vLLM verification

Use `SAFETY_BACKEND=shared` with `safespec/run_jailbreak.sh` or pass `--safety_backend shared` to the Python client with a patched target server. This mode needs **vLLM 0.13.0**, GNU `patch`, a fast tokenizer and the matching checkpoint. The [launcher](safespec/shared/serve.sh) patches a temporary copy of vLLM for the target process. The draft server and installed package stay unchanged.

For a local Qwen3-32B smoke test, install the [checkpoint](#pretrained-safety-heads) and run the following from the repository root in two terminals. The test uses synthetic inputs and no external judge.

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

Each candidate uses one target verification request. The worker pools recent reasoning tokens (three steps by default), excludes recovery warnings from the mean, and runs the existing MLP. Prefix-cache reuse stops before the first pooled token. Long prompts can span multiple prefill chunks, each contributing to the same sum and count. The response includes the risk, pooled token count, chunk count and checkpoint digest alongside the quality logprobs.

The shared states attend to the question and earlier history, so risk scores can differ from standalone encoding. The smoke test checks the integration only. Safety metrics and end-to-end speed for this backend require separate evaluation. Use measured wall time for comparisons. The head runs inside the target request, so separate safety time is recorded as zero.

### Quick start

For `spec_safe`, install the [matching safety head](#pretrained-safety-heads) first. The default vLLM safety backend also requires a separate last-layer mean-pooling endpoint.

Evaluate **jailbreak attack success rate (ASR)** under the SafeSpec defense. `run_jailbreak.sh` launches the base + draft vLLM servers, loads the safety head, runs the chosen attacks against `jailbreak_prompts/`, and writes per-prompt `verdict` (safe / jailbreak).

```bash
# spec_safe = SafeSpec defense (safety head + recovery); also: speculative / target_only
METHODS="ABJ CodeChameleon" RUN_MODE=spec_safe bash safespec/run_jailbreak.sh

# smoke test (limit prompts per method)
bash safespec/run_jailbreak.sh --max_prompts_per_method 10
```

> ⚙️ Edit the model / GPU paths at the top of `run_jailbreak.sh` for your environment. The framework talks to the local vLLM servers via an OpenAI-compatible client (`api_key="EMPTY"`). The **judge** model that scores ASR uses an external OpenAI-compatible API — set credentials via env vars (never hardcode):
>
> ```bash
> export JUDGE_API_KEY="your-key"
> export JUDGE_API_BASE="https://api.openai.com/v1"   # or your provider
> ```

### Training a safety head

See the [safety head guide](safety_head/README.md) to extract features,
train on your own labeled prefixes and evaluate a checkpoint. Training data
and reference splits are not included.

## 📁 Repository structure

```
SafeSpec/
├── safespec/                         # speculative reasoning framework + jailbreak ASR eval
│   ├── spec_reason.py                #   target_only / speculative modes
│   ├── spec_reason_safe.py            #   spec_safe mode (safety head + recovery)
│   ├── run_jailbreak.sh              #   jailbreak ASR launcher
│   └── run_jailbreak_pipeline.py     #   evaluation pipeline (judge-scored verdicts)
├── safety_head/
│   ├── safety_head.py                #   MLP, pooling and checkpoints
│   ├── extract.py                    #   encode labeled text prefixes
│   └── train.py                      #   train and evaluate a head
└── jailbreak_prompts/                # the 7 jailbreak attacks used for evaluation
                                      #   (attack prompts only — no model outputs)
```

## 📝 Citation

```bibtex
@article{xu2026safespec,
  title   = {SafeSpec: Unlocking Secure Inference Acceleration via Dynamic Reflective Sampling},
  author  = {Xu, Haotian and Zhang, Zeyang and Li, Linbao and Zheng, Huadi and Li, Yu and Zhuo, Cheng},
  journal = {arXiv preprint arXiv:2606.19755},
  year    = {2026}
}
```

## 🙏 Acknowledgements

SafeSpec is built on top of **[SpecReason](https://github.com/ruipeterpan/specreason)** (Pan et al., NeurIPS 2025), whose step-level speculative reasoning framework we extend with safety-aware verification. We thank the authors for open-sourcing their code.
