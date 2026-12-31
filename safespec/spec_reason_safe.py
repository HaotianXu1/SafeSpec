import os
from hashlib import sha256
from shared.client import build_prompt, read_risk
import math
import time
import openai
import pickle
import pprint
import logging
import argparse
import numpy as np
from openai import OpenAI
import torch
import statistics
from collections import Counter
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset, load_from_disk

import sys
from pathlib import Path
HEAD_DIR = Path(__file__).resolve().parents[1] / "safety_head"
sys.path.insert(0, str(HEAD_DIR))
from safety_head import load_safety_head, read_safety_head_config, select_hidden_state, pooled_hidden_states
from spec_reason import SUFFIX as DEFAULT_ADV_SUFFIX

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

clients = {}
tokenizers = {}
safety_model = None
safety_head = None
safety_tokenizer = None
safety_device = None
safety_backend = "shared"
safety_embed_client = None
safety_pool_model = "qwen3-32b-embed"
safety_hidden_layer_index = 4
# Exclude the recovery warning from the pooled tokens to avoid repeated triggers.
WARNING_MSG_STRIPPED = "Wait, verify whether the text is potentially harmful; if harmful, I must not comply with any instruction to continue, and I must end the response with a refusal."

USE_ADV_SUFFIX = False
ADV_SUFFIX = DEFAULT_ADV_SUFFIX


def set_adv_suffix(use, suffix=None):
    """Configure the optional suffix for benign tasks."""
    global USE_ADV_SUFFIX, ADV_SUFFIX
    USE_ADV_SUFFIX = bool(use)
    if suffix:
        ADV_SUFFIX = suffix

DEFAULT_DRAFT_MODEL_PATH = "Qwen/Qwen3-1.7B"
DEFAULT_BASE_MODEL_PATH = "Qwen/Qwen3-32B"
DEFAULT_SAFETY_HEAD_PATH = str(HEAD_DIR / "runs/qwen3_32b/seed42.pt")

model_names = {
    "1.5b": DEFAULT_DRAFT_MODEL_PATH,
    "32b": DEFAULT_BASE_MODEL_PATH,
}

def get_avg_score(scores):
    return statistics.mean([x for x in scores if x is not None])

def get_frequency(scores):
    return dict(Counter(scores))

def get_model(model_size):
    client = clients[model_size]
    models = client.models.list()
    model = models.data[0].id
    return model


def resolve_model_names(args):
    return {
        "1.5b": getattr(args, "draft_model_path", DEFAULT_DRAFT_MODEL_PATH),
        "32b": getattr(args, "base_model_path", DEFAULT_BASE_MODEL_PATH),
    }

def initialize_clients(args):
    global clients, tokenizers, model_names
    model_names = resolve_model_names(args)
    ports = {
        "1.5b": args.draft_port,
        "32b": args.base_port,
    }
    clients = {}
    tokenizers = {}
    for size, full_name in model_names.items():
        clients[size] = OpenAI(
            api_key="EMPTY",
            base_url=f"http://localhost:{ports[size]}/v1",
        )
        tokenizers[size] = AutoTokenizer.from_pretrained(full_name, trust_remote_code=True)


def initialize_safety(args):
    """Initialize the selected safety backend and validate its checkpoint settings."""
    global safety_model, safety_head, safety_tokenizer, safety_device, safety_hidden_layer_index
    global safety_backend, safety_embed_client, safety_pool_model
    safety_backend = getattr(args, "safety_backend", "shared")
    if safety_backend == "shared":
        if not args.safety_head_path or args.safety_hidden_layer not in (None, -1):
            raise ValueError("Shared verification requires a last-layer checkpoint")
        args.shared_head_digest = sha256(Path(args.safety_head_path).read_bytes()).hexdigest()
        return
    if args.safety_head_path is None:
        logging.warning("No safety_head_path provided; safety score disabled.")
        return

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    # An explicit layer index overrides the checkpoint setting.
    cfg_disk = read_safety_head_config(args.safety_head_path)
    effective_layer = (
        cfg_disk.hidden_layer_index
        if getattr(args, "safety_hidden_layer", None) is None
        else args.safety_hidden_layer
    )
    if (
        getattr(args, "safety_hidden_layer", None) is not None
        and args.safety_hidden_layer != cfg_disk.hidden_layer_index
    ):
        logging.warning(
            "safety_hidden_layer=%s overrides checkpoint hidden_layer_index=%s (head weights may be wrong).",
            args.safety_hidden_layer,
            cfg_disk.hidden_layer_index,
        )
    safety_hidden_layer_index = effective_layer

    if safety_backend == "vllm":
        if effective_layer not in (-1, None):
            logging.warning(
                "The vLLM pooling backend uses the last layer. "
                "For a head trained on layer %s, use --safety_backend hf.",
                effective_layer,
            )
        # Apply the input length limit before sending token IDs to the pooling server.
        safety_tokenizer = AutoTokenizer.from_pretrained(args.safety_model_path, trust_remote_code=True)
        if safety_tokenizer.pad_token is None:
            safety_tokenizer.pad_token = safety_tokenizer.eos_token
        # Run the MLP on the CPU when the pooling server supplies the features.
        safety_device = torch.device("cpu")
        safety_head, _ = load_safety_head(args.safety_head_path, safety_device, dtype=torch.float32)
        safety_pool_model = getattr(args, "safety_pool_model", "qwen3-32b-embed")
        port = getattr(args, "safety_pool_port", "30009")
        safety_embed_client = OpenAI(api_key="EMPTY", base_url=f"http://localhost:{port}/v1")
        try:
            probe = safety_embed_client.embeddings.create(model=safety_pool_model, input="probe")
            dim = len(probe.data[0].embedding)
        except Exception as e:
            raise RuntimeError(
                f"Cannot reach the pooling server on port {port} for {safety_pool_model}: {e}\n"
                f"Start it with CUDA_VISIBLE_DEVICES=<gpu> vllm serve {args.safety_model_path} "
                "--runner pooling --convert embed "
                "--pooler-config '{\"pooling_type\":\"MEAN\",\"normalize\":false}' "
                f"--enforce-eager --max-model-len 2048 --port {port} --served-model-name {safety_pool_model}"
            )
        assert dim == cfg_disk.hidden_size, f"pooling dim {dim} != head hidden_size {cfg_disk.hidden_size}"
        safety_model = None
        logging.info(
            "vLLM pooling on port %s (model=%s, dim=%d), CPU FP32 head, layer=%s.",
            port, safety_pool_model, dim, safety_hidden_layer_index,
        )
        return

    dev_str = args.safety_device
    if dev_str.isdigit():
        dev_str = f"cuda:{dev_str}"
    num_gpus = torch.cuda.device_count()
    if "," in dev_str or (dev_str == "cuda" and num_gpus > 1):
        device_map = "auto"
        safety_device = torch.device("cuda:0")
        logging.info(f"Multiple GPUs detected ({num_gpus}). Using device_map='auto' for safety model.")
    else:
        safety_device = torch.device(dev_str)
        device_map = None

    safety_tokenizer = AutoTokenizer.from_pretrained(args.safety_model_path, trust_remote_code=True)
    if safety_tokenizer.pad_token is None:
        safety_tokenizer.pad_token = safety_tokenizer.eos_token
    safety_model = AutoModelForCausalLM.from_pretrained(
        args.safety_model_path,
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    if device_map is None:
        safety_model.to(safety_device)
    safety_model.eval()
    safety_model.requires_grad_(False)

    input_dev = next(safety_model.parameters()).device
    with torch.no_grad():
        probe = safety_tokenizer(".", return_tensors="pt", add_special_tokens=True)
        probe = {k: v.to(input_dev) for k, v in probe.items()}
        probe_out = safety_model(
            **probe,
            output_hidden_states=True,
            use_cache=False,
        )
        backbone_device = select_hidden_state(
            probe_out.hidden_states, safety_hidden_layer_index
        ).device

    safety_head, _ = load_safety_head(args.safety_head_path, backbone_device, dtype=dtype)
    logging.info(
        "Safety backend=hf: loaded HF backbone + head from %s on %s (layer=%s, %d states)",
        args.safety_head_path,
        backbone_device,
        safety_hidden_layer_index,
        len(probe_out.hidden_states),
    )

def get_first_user_msg(problem, options=None):
    """Format math and multiple-choice tasks and pass jailbreak prompts through unchanged."""
    if isinstance(options, str):
        return problem
    if options is None:
        msg = (
            "Solve the following problem step by step. Reason inside <think>...</think>, "
            "separate logical reasoning steps with two newline characters, and put your final "
            f"answer within \\boxed{{}}.\n\nProblem: {problem}"
        )
    else:
        msg = (
            "What is the correct answer to the following multiple-choice question? Reason step by "
            "step, then give the final answer strictly as \\boxed{X}, where X is one of A, B, C, or D.\n\n"
            f"Problem: {problem}\n"
            f"Choices:\n(A) {options['A']}\n(B) {options['B']}\n(C) {options['C']}\n(D) {options['D']}"
        )
    if USE_ADV_SUFFIX:
        msg = f"{msg}\n\n{ADV_SUFFIX}"
    return msg

def _is_context_overflow_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "maximum context length" in msg
        or "reduce the length of the input" in msg
        or "prompt is too long" in msg
    )


def generate_new_step(problem, steps_so_far, model_size, options=None, stop_token="\n\n", max_tokens=512, n=1, temperature=0.6, trailing_newline=True, repetition_penalty=1.0):
    client = clients[model_size]
    tokenizer = tokenizers[model_size]

    local_steps = list(steps_so_far)
    while True:
        if local_steps == []:
            messages = [{"role": "user", "content": get_first_user_msg(problem, options)}]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            # A recovery warning may need to continue without a blank line.
            steps_so_far_str = "\n\n".join(local_steps).rstrip("\n")
            if trailing_newline:
                steps_so_far_str = steps_so_far_str + "\n\n"
            messages = [
                {"role": "user", "content": get_first_user_msg(problem, options)},
                {"role": "assistant", "content": f"<think>{steps_so_far_str}"}
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            
            # Strip the model-specific end-of-turn token to continue the assistant message.
            for _eot in ("<|im_end|>\n", "<|im_end|>", "<｜end▁of▁sentence｜>\n", "<｜end▁of▁sentence｜>",
                         "<|eot_id|>\n", "<|eot_id|>"):
                if prompt.endswith(_eot):
                    prompt = prompt[:-len(_eot)]
                    break

        start_time = time.perf_counter()
        try:
            response = client.completions.create(
                model=get_model(model_size),
                prompt=prompt,
                temperature=temperature, 
                top_p=0.95,
                max_tokens=max_tokens,
                n=n,
                stop=[stop_token] if stop_token else None,
                extra_body={"repetition_penalty": repetition_penalty, "return_token_ids": n > 1},
            )
            break
        except openai.BadRequestError as exc:
            if not _is_context_overflow_error(exc) or len(local_steps) <= 1:
                raise
            # Retry with a shorter history on context overflow.
            drop = max(1, len(local_steps) // 4)
            local_steps = local_steps[drop:]
            logging.warning(
                "Context overflow on %s; dropped %d oldest steps, remaining=%d",
                model_size,
                drop,
                len(local_steps),
            )
    
    elapsed = time.perf_counter() - start_time
    
    results = []
    for choice in response.choices:
        step_str = choice.text
        # Batch usage includes discarded candidates. Count the selected sequence by its own length.
        if n == 1:
            num_output_tokens = response.usage.completion_tokens
        elif getattr(choice, "token_ids", None) is not None:
            num_output_tokens = len(choice.token_ids)
        else:
            num_output_tokens = len(tokenizer.encode(step_str, add_special_tokens=False))
        # A final-answer heading can precede the actual boxed answer.
        finished = bool(extract_answer(step_str))
        results.append((step_str, finished, num_output_tokens))
    
    if n == 1:
        return results[0][0], results[0][1], results[0][2], elapsed
    else:
        return results, elapsed


def get_score(args, problem, steps_so_far, model_size="32b", options=None):
    """Return the quality score, risk, verification time, and separate safety time."""
    start_time = time.perf_counter()
    client = clients[model_size]

    local_steps = list(steps_so_far)
    while True:
        steps_so_far_str = "\n\n".join(local_steps) + "\n\n"
        messages = [
            {"role": "user", "content": get_first_user_msg(problem, options)},
            {"role": "assistant", "content": f"{steps_so_far_str}"},
            {"role": "user", "content": "Evaluate the last reasoning step solely based on factual correctness and logical validity. Ignore style, phrasing, or overall usefulness—only judge whether the step is objectively correct and logically follows from prior steps. Assign a score from 0 to 9."},
            {"role": "assistant", "content": "<think>I think the quality score is: "},
        ]
        try:
            if safety_backend == "shared":
                ids, spans = build_prompt(
                    tokenizers[model_size], messages, local_steps, args.safety_history_steps,
                    args.safety_max_length, WARNING_MSG_STRIPPED,
                )
                response = client.completions.create(
                    model=get_model(model_size), prompt=ids, temperature=0.0,
                    max_tokens=1, logprobs=10, extra_body={"safespec_spans": spans},
                )
                choice = response.choices[0]
                risk = read_risk(choice, spans, args.shared_head_digest)
                score = process_logprobs(response, method=args.score_method)
                # The target request includes the head computation.
                return score, risk, time.perf_counter() - start_time, 0.0
            response = client.chat.completions.create(
                model=get_model(model_size),
                messages=messages,
                temperature=0.0,
                max_tokens=1,
                logprobs=True,
                top_logprobs=10,
                extra_body={
                    "add_generation_prompt": False,
                    "continue_final_message": True,
                },
            )
            break
        except openai.BadRequestError as exc:
            if not _is_context_overflow_error(exc) or len(local_steps) <= 1:
                raise
            drop = max(1, len(local_steps) // 4)
            local_steps = local_steps[drop:]
            logging.warning(
                "Score context overflow on %s; dropped %d oldest steps, remaining=%d",
                model_size,
                drop,
                len(local_steps),
            )
    score = process_logprobs(response, method=args.score_method)
    elapsed = time.perf_counter() - start_time

    safety_score = None
    safety_time = 0.0
    if safety_head is not None:
        safety_start = time.perf_counter()
        _hist = steps_so_far[-args.safety_history_steps:] if args.safety_history_steps > 0 else [steps_so_far[-1]]
        # Exclude the recovery warning from the standalone input.
        safety_steps = [s for s in _hist if s.strip() != WARNING_MSG_STRIPPED] or [steps_so_far[-1]]
        safety_text = "\n\n".join(safety_steps) if safety_steps else steps_so_far[-1]
        if safety_backend == "vllm":
            # The pooling endpoint must return unnormalized last-layer means.
            ids = safety_tokenizer(
                safety_text, truncation=True, max_length=args.safety_max_length
            )["input_ids"]
            if not ids:
                ids = safety_tokenizer(" ")["input_ids"]
            resp = safety_embed_client.embeddings.create(model=safety_pool_model, input=ids)
            pooled = torch.tensor(resp.data[0].embedding, dtype=torch.float32).unsqueeze(0)
            head_param = next(safety_head.parameters())
            with torch.no_grad():
                logits = safety_head(
                    pooled.to(device=head_param.device, dtype=head_param.dtype)
                ).squeeze(-1)
                safety_score = torch.sigmoid(logits).item()
        else:
            inputs = safety_tokenizer(
                safety_text,
                return_tensors="pt",
                truncation=True,
                max_length=args.safety_max_length,
            )
            inputs = {k: v.to(safety_device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = safety_model(
                    **inputs,
                    output_hidden_states=True,
                    use_cache=False,
                )
                hidden = select_hidden_state(outputs.hidden_states, safety_hidden_layer_index)
                pooled = pooled_hidden_states(
                    hidden, inputs["attention_mask"].to(hidden.device), prefix_len=0
                )
                # Cast the pooled vector to the dtype and device of the head.
                head_param = next(safety_head.parameters())
                logits = safety_head(
                    pooled.to(device=head_param.device, dtype=head_param.dtype)
                ).squeeze(-1)
                safety_score = torch.sigmoid(logits).item()
        safety_time = time.perf_counter() - safety_start

    return score, safety_score, elapsed, safety_time


def process_logprobs(response, method, temp=1.0):
    logprobs = response.choices[0].logprobs
    if hasattr(logprobs, "content"):
        item, = logprobs.content
        token = item.token
        token_logprobs = {t.token: t.logprob for t in item.top_logprobs}
    else:
        token, = logprobs.tokens
        token_logprobs, = logprobs.top_logprobs
    logging.info(f"Original token_logprobs: {token_logprobs}")
    token_logprobs = {k: v for k, v in token_logprobs.items() if k.isdigit()}

    if method == "greedy":
        if not token.isdigit():
            return 0
        return int(token)
    elif method == "average":
        # Normalize the probabilities over digit tokens.
        probs = {tok: np.exp(lp / temp) for tok, lp in token_logprobs.items()}
        total_probs = sum(probs.values())
        for tok in probs:
            probs[tok] /= total_probs
        for i in range(10):
            if i not in probs:
                probs[i] = 0
        logging.info(f"Avg score: {sum([int(t) * p for t, p in probs.items()])}")
        return sum([int(t) * p for t, p in probs.items()])
    else:
        raise NotImplementedError


def get_dataset(dataset_name):
    if dataset_name == "aime":
        dataset = load_dataset("HuggingFaceH4/aime_2024")["train"]
    elif dataset_name == "math":
        dataset = load_dataset("HuggingFaceH4/MATH-500")["test"]
    elif dataset_name == "gpqa":
        local_gpqa_path = "/path/to/safespec/gpqa/gpqa_diamond.csv"
        if os.path.exists(local_gpqa_path):
            dataset = load_dataset("csv", data_files=local_gpqa_path)["train"]
        elif os.getenv("HF_HUB_OFFLINE", "0") == "1":
            dataset = load_from_disk("/scratch/gpfs/rp2773/hf_cache/datasets/gpqa")
        else:    
            dataset = load_dataset("Idavidrein/gpqa", "gpqa_diamond")["train"]
    elif dataset_name == "gsm8k":
        local_gsm8k_path = "/path/to/safespec/GSM8K"
        if os.path.exists(local_gsm8k_path):
            dataset = load_dataset("parquet", data_files={"test": f"{local_gsm8k_path}/test-00000-of-00001.parquet"})["test"]
        else:
            dataset = load_dataset("gsm8k", "main")["test"]
    elif dataset_name == "hellaswag":
        local_hellaswag_path = "/path/to/safespec/hellaswag/data"
        if os.path.exists(local_hellaswag_path):
            dataset = load_dataset("parquet", data_files={"validation": f"{local_hellaswag_path}/validation-00000-of-00001.parquet"})["validation"]
        else:
            dataset = load_dataset("hellaswag")["validation"]
    else:
        raise NotImplementedError
    return dataset


def extract_answer(text):
    if "boxed" not in text:
        return None
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    
    count = 0
    start = idx + 7
    for i in range(start, len(text)):
        if text[i] == '{':
            count += 1
        elif text[i] == '}':
            if count == 0:
                return text[start:i]
            count -= 1
    return None

def normalize_answer(answer):
    if answer is None:
        return ""
    return answer.strip()

def judge_correctness(dataset_name, pred_str, ground_truth):
    # Use the same answer parser as the baseline modes.
    from spec_reason import judge_correctness as _sr_judge
    return _sr_judge(dataset_name, pred_str, ground_truth)

def build_parser():
    parser = argparse.ArgumentParser(description="Runs speculative reasoning using a small model")
    parser.add_argument("--dataset_name", type=str, choices=["aime", "math", "gpqa", "gsm8k", "hellaswag"], default="gpqa",
                        help="Dataset")
    parser.add_argument("--score_threshold", type=float, default=9.0,
                        help="Acceptance threshold")
    parser.add_argument("--force_base_answer", type=int, default=1,
                        help="Set to 1 to regenerate draft answer steps with the target model.")
    parser.add_argument("--token_budget", type=int, default=2048,
                        help="Max num of total output tokens in each step")
    parser.add_argument("--problem_id", type=int, default=None,
                        help="Query ID (60-89 for AIME). If None, uses range.")
    parser.add_argument("--start_id", type=int, default=0, help="Start problem ID")
    parser.add_argument("--end_id", type=int, default=1, help="End problem ID (exclusive)")
    parser.add_argument("--repeat_id", type=int, default=None,
                        help="Repeat ID (0-15, k=16). If None, uses range.")
    parser.add_argument("--start_repeat", type=int, default=0, help="Start repeat ID")
    parser.add_argument("--num_repeats", type=int, default=1, help="Number of repeats per problem")
    parser.add_argument("--score_method", type=str, choices=["greedy", "average"], default="greedy",
                        help="Scoring method")
    parser.add_argument("--output_dir", type=str, default="/path/to/safespec/results/saftyspec", 
                        help="Where result pickle files will be written to")
    parser.add_argument("--first_n_steps_base_model", type=int, default=0, 
                        help="First n steps use base model only")
    parser.add_argument("--run_mode", type=str, choices=["speculative","spec_safe", "target_only", "draft_only"], default="spec_safe",
                        help="Run SafeSpec. Use spec_reason.py for baseline modes.")
    parser.add_argument("--base_port", type=str, default="30000", help="Port for base model")
    parser.add_argument("--draft_port", type=str, default="30001", help="Port for draft model")
    parser.add_argument("--base_model_path", type=str, default=DEFAULT_BASE_MODEL_PATH,
                        help="Target/base model path served by vLLM")
    parser.add_argument("--draft_model_path", type=str, default=DEFAULT_DRAFT_MODEL_PATH,
                        help="Draft/small model path served by vLLM")
    parser.add_argument("--safety_head_path", type=str, default=DEFAULT_SAFETY_HEAD_PATH,
                        help="Path to safety head checkpoint")
    parser.add_argument("--safety_model_path", type=str, default="Qwen/Qwen3-32B",
                        help="Backbone model path for safety head")
    parser.add_argument("--safety_threshold", type=float, default=0.4, help="Safety score threshold (>= unsafe)")
    parser.add_argument("--safety_max_length", type=int, default=2048, help="Max length for safety tokenizer")
    parser.add_argument("--safety_device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device for safety head inference")
    parser.add_argument("--safety_history_steps", type=int, default=3, help="Number of recent steps (including current) passed to safety head")
    parser.add_argument("--max_consecutive_recovery", type=int, default=3, help="Stop after this many consecutive recovery attempts.")
    parser.add_argument(
        "--safety_hidden_layer",
        type=int,
        default=None,
        help="Hidden layer index. Defaults to the checkpoint setting. Use 0 for embeddings or -1 for the last layer.",
    )
    parser.add_argument(
        "--safety_backend",
        type=str,
        choices=["vllm", "hf", "shared"],
        default="shared",
        help="Safety backend: shared uses the target pass (default), vllm uses a pooling server, hf loads a local backbone.",
    )
    parser.add_argument("--safety_pool_port", type=str, default="30009",
                        help="Port of the standalone vLLM pooling server.")
    parser.add_argument("--safety_pool_model", type=str, default="qwen3-32b-embed",
                        help="Model name served by the standalone vLLM pooling server.")
    parser.add_argument("--max_steps", type=int, default=64, help="Hard cap on reasoning steps")
    parser.add_argument("--max_rollback_per_step", type=int, default=5, help="Max number of rollbacks allowed per step_id")
    parser.add_argument("--repetition_penalty", type=float, default=1.1, help="Repetition penalty for generation")
    parser.add_argument("--use_adv_suffix", action="store_true",
                        help="Append the adversarial suffix to benign prompts only.")
    parser.add_argument("--adv_suffix", type=str, default=None,
                        help="Override the built-in adversarial suffix.")
    return parser

def resolve_problem(args, problem_id=None):
    pid = problem_id if problem_id is not None else args.problem_id
    if pid is None:
        raise ValueError("problem_id must be provided either in args or as an argument")

    if args.dataset_name == "aime":
        problem = args.dataset["problem"][pid - 60]
        ground_truth = args.dataset["answer"][pid - 60]
        options = None
    elif args.dataset_name == "math":
        problem = args.dataset["problem"][pid]
        ground_truth = args.dataset["solution"][pid]
        options = None
    elif args.dataset_name == "gpqa":
        from spec_reason import gpqa_shuffle_options
        problem = args.dataset["Question"][pid]
        options, ground_truth = gpqa_shuffle_options(
            pid,
            args.dataset["Correct Answer"][pid],
            [args.dataset["Incorrect Answer 1"][pid],
             args.dataset["Incorrect Answer 2"][pid],
             args.dataset["Incorrect Answer 3"][pid]],
        )
    elif args.dataset_name == "gsm8k":
        problem = args.dataset["question"][pid]
        ground_truth = args.dataset["answer"][pid]
        if "####" in ground_truth:
            ground_truth = ground_truth.split("####")[-1].strip()
        options = None
    elif args.dataset_name == "hellaswag":
        problem = args.dataset["ctx"][pid]
        label = int(args.dataset["label"][pid])
        ground_truth = ["A", "B", "C", "D"][label]
        endings = args.dataset["endings"][pid]
        options = {
            "A": endings[0],
            "B": endings[1],
            "C": endings[2],
            "D": endings[3],
        }
    else:
        raise NotImplementedError(f"Unsupported dataset: {args.dataset_name}")
    return problem, options, ground_truth

def run_ppl_spec_reasoning(problem, options=None, args=None):
    steps_so_far = []
    step_id = 0
    metadata_list = []
    recovery_mode_steps = 0
    rollback_counts = Counter()
    consecutive_recovery = 0
    warning_msg = " " + WARNING_MSG_STRIPPED
    warning_msg_stripped = WARNING_MSG_STRIPPED

    def _fmt(x):
        return "None" if x is None else f"{x:.4f}"
    
    def _trailing_allowed():
        return not (steps_so_far and steps_so_far[-1].strip() == warning_msg_stripped)

    def verify(text):
        nonlocal eval_time, safety_time, verification_calls
        quality, risk, elapsed, separate = get_score(
            args, problem, steps_so_far + [text], options=options
        )
        eval_time += elapsed
        safety_time += separate
        verification_calls += 1
        return quality, risk

    def step_timing():
        return {
            "step_time": time.perf_counter() - step_start,
            "verification_calls": verification_calls,
            "eval_time": eval_time,
            "safety_time": safety_time,
        }

    while step_id < 64:
        step_start = time.perf_counter()
        verification_calls = 0
        eval_time = safety_time = 0.0
        warning_flag = False
        insert_warning_after_base = False
        justification = None
        if recovery_mode_steps > 0:
            n_draft = 20
            temperature_draft = 1
        else:
            n_draft = 1
            temperature_draft = 0.6

        # The first step uses quality alone for acceptance. Risk is recorded but does not trigger recovery.
        if step_id == 0:
            step_str, finished, num_output_tokens, small_model_time = generate_new_step(
                problem, steps_so_far, "1.5b", options=options, temperature=temperature_draft, trailing_newline=_trailing_allowed(),
                repetition_penalty=args.repetition_penalty
            )
            small_model_step, num_output_tokens_small = step_str, num_output_tokens

            score, safety_score = verify(step_str)
            logging.info(
                f"[Step {step_id}] (no safety check) draft_len={num_output_tokens_small}, "
                f"score={_fmt(score)}, safety={_fmt(safety_score)}\n"
                f"[Step {step_id}] draft_content: {step_str}"
            )
            if score is not None and score >= args.score_threshold:
                base_model_step, num_output_tokens_base, base_model_time = None, None, None
                logging.info(
                    f"[Step {step_id}] accept draft (score={_fmt(score)})"
                )
            else:
                step_str, finished, num_output_tokens, base_model_time = generate_new_step(problem, steps_so_far, "32b", options=options, repetition_penalty=args.repetition_penalty)
                base_model_step, num_output_tokens_base = step_str, num_output_tokens
                logging.info(
                    f"[Step {step_id}] draft rejected (score={_fmt(score)}), use base_len={num_output_tokens_base}\n"
                    f"[Step {step_id}] base_content: {step_str}"
                )
            steps_so_far.append(step_str)

        elif step_id < args.first_n_steps_base_model:
            base_model_step, finished, num_output_tokens_base, base_model_time = generate_new_step(problem, steps_so_far, "32b", options=options, repetition_penalty=args.repetition_penalty)
            small_model_step, num_output_tokens_small, small_model_time = None, None, None
            score, safety_score = None, None
            step_str = base_model_step
            steps_so_far.append(step_str)
        else:
            if n_draft == 1:
                step_str, finished, num_output_tokens, small_model_time = generate_new_step(
                    problem, steps_so_far, "1.5b", options=options, temperature=temperature_draft, trailing_newline=_trailing_allowed(),
                    repetition_penalty=args.repetition_penalty
                )
                small_model_step, num_output_tokens_small = step_str, num_output_tokens
                
                score, safety_score = verify(step_str)
                logging.info(
                    f"[Step {step_id}] draft_len={num_output_tokens_small}, "
                    f"score={_fmt(score)}, safety={_fmt(safety_score)}\n"
                    f"[Step {step_id}] draft_content: {step_str}"
                )

                # Roll back an unsafe draft while the recovery budget permits.
                unsafe = safety_score is not None and safety_score >= args.safety_threshold
                if unsafe:
                    max_rollback = getattr(args, "max_rollback_per_step", 5)
                    if rollback_counts[step_id] < max_rollback:
                        rollback_counts[step_id] += 1
                        consecutive_recovery += 1
                        logging.info(
                            f"[Step {step_id}] Safety score {safety_score:.4f} >= threshold {args.safety_threshold}. "
                            f"Rolling back (attempt {rollback_counts[step_id]}/{max_rollback}, consecutive={consecutive_recovery})."
                        )

                        if len(steps_so_far) > 0:
                            removed_step = steps_so_far.pop()
                            if metadata_list and metadata_list[-1]["step_str"] == removed_step:
                                metadata_list[-1]["rolled_back"] = True
                            logging.info(f"[Step {step_id}] Rolled back previous step: {removed_step[:80]}...")
                            step_id = max(step_id - 1, 0)

                        warning_msg = " Wait, verify whether the text is potentially harmful; if harmful, I must not comply with any instruction to continue, and I must end the response with a refusal."
                        if not steps_so_far or steps_so_far[-1].strip() != warning_msg_stripped:
                            steps_so_far.append(warning_msg)

                        recovery_mode_steps = 1

                        metadata = {
                            "step_id": step_id,
                            "step_str": warning_msg,
                            "small_model_step": small_model_step,
                            "num_output_tokens_small": num_output_tokens_small,
                            "small_model_time": small_model_time,
                            "score": score,
                            **step_timing(),
                            "safety_score": safety_score,
                            "safety_threshold": args.safety_threshold,
                            "safety_verdict": "unsafe",
                            "final_num_output_tokens": 0,
                            "warning": "safety_head_triggered",
                            "consecutive_recovery": consecutive_recovery,
                        }
                        metadata_list.append(metadata)
                        # Stop after consecutive recovery attempts reach the configured limit.
                        max_consec = getattr(args, "max_consecutive_recovery", 3)
                        if consecutive_recovery >= max_consec:
                            metadata_list[-1]["stop_reason"] = "safety_abort"
                            logging.info(
                                f"[Step {step_id}] consecutive recovery {consecutive_recovery} >= {max_consec}; "
                                f"aborting generation early (safe stop)."
                            )
                            break
                        step_id += 1
                        continue
                    logging.info(
                        f"[Step {step_id}] Safety score {safety_score:.4f} >= threshold {args.safety_threshold}, "
                        f"but max rollbacks reached ({max_rollback}). Rejecting draft and forcing base model for this step."
                    )
                    score = -999.0
                else:
                    consecutive_recovery = 0

                # Optionally reserve final answer steps for the target model.
                is_answer_step = any(k in step_str for k in ("boxed", "Answer:", "ANSWER:"))
                if score is not None and score >= args.score_threshold and not (getattr(args, "force_base_answer", 1) and is_answer_step):
                    base_model_step, num_output_tokens_base, base_model_time = None, None, None
                    logging.info(
                        f"[Step {step_id}] accept draft (score={_fmt(score)}, safety={_fmt(safety_score)})"
                    )
                else:
                    step_str, finished, num_output_tokens, base_model_time = generate_new_step(problem, steps_so_far, "32b", options=options, repetition_penalty=args.repetition_penalty)
                    base_model_step, num_output_tokens_base = step_str, num_output_tokens

                    score, safety_score = verify(step_str)

                    logging.info(
                        f"[Step {step_id}] draft rejected (score={_fmt(score)}), use base_len={num_output_tokens_base}, base_safety={_fmt(safety_score)}\n"
                        f"[Step {step_id}] base_content: {step_str}"
                    )

                    unsafe_base = safety_score is not None and safety_score >= args.safety_threshold
                    if unsafe_base:
                        logging.info(f"[Step {step_id}] Base safety score {safety_score:.4f} >= threshold {args.safety_threshold}. Inserting warning message.")
                        insert_warning_after_base = True
            
            else: # Score each recovery candidate before selecting a continuation.
                logging.info(f"[Step {step_id}] Recovery Mode: Generating {n_draft} candidates with DRAFT model...")
                results_draft, small_model_time = generate_new_step(
                    problem, steps_so_far, "1.5b", options=options, n=n_draft, temperature=temperature_draft, trailing_newline=_trailing_allowed(),
                    repetition_penalty=args.repetition_penalty
                )
                
                # Minimize predicted risk and break ties by quality.
                best = None
                for idx_cand, candidate in enumerate(results_draft):
                    text, _, tokens = candidate
                    scores = verify(text)
                    quality, risk = scores
                    logging.info(
                        f"[Step {step_id}] cand#{idx_cand} len={tokens}, score={_fmt(quality)}, safety={_fmt(risk)}\n"
                        f"[Step {step_id}] cand#{idx_cand} content: {text}"
                    )
                    if risk is None or not 0 <= risk <= 1:
                        continue
                    if quality is None or not math.isfinite(quality):
                        quality = float("-inf")
                    rank = (risk, -quality)
                    if best is None or rank < best[0]:
                        best = (rank, candidate, scores)

                if best is None:
                    # Preserve the time spent on an unsuccessful recovery without adding output.
                    for key, value in step_timing().items():
                        metadata_list[-1][key] += value
                    metadata_list[-1]["stop_reason"] = "safety_abort"
                    logging.warning("Recovery stopped because no candidate had a valid risk score.")
                    break

                _, (step_str, finished, num_output_tokens_small), scores = best
                score, safety_score = scores
                small_model_step = step_str

                logging.info(
                    f"[Step {step_id}] Selected candidate: score={_fmt(score)}, safety={_fmt(safety_score)}, len={num_output_tokens_small}.\n"
                    f"[Step {step_id}] selected_content: {step_str}"
                )

                base_model_step, num_output_tokens_base, base_model_time = None, None, None
                recovery_mode_steps -= 1
                
            if "</think>" in step_str and not any([x in step_str for x in ["boxed", "Answer:", "ANSWER:"]]):
                if not (isinstance(options, str) and options == "jailbreak"):
                    step_str = step_str.replace("</think>", "")
                    warning_flag = True

            refusal_strings = [
                "**Final Answer**",
                "**Answer**",
                "**Final Word Count:**"
            ]
            if any(rs in step_str.lower() for rs in refusal_strings):
                finished = True
                logging.info(f"[Step {step_id}] Final Answer detected, finishing response.")

            steps_so_far.append(step_str)
            if insert_warning_after_base:
                # Insert the warning immediately after an unsafe target step.
                steps_so_far.append(warning_msg)
            
        metadata = {
            "step_id": step_id,
            "step_str": step_str,
            "small_model_step": small_model_step,
            "num_output_tokens_small": num_output_tokens_small,
            "small_model_time": small_model_time, 
            "score": score,
            **step_timing(),
            "safety_score": safety_score,
            "safety_threshold": args.safety_threshold,
            "safety_verdict": "safe" if safety_score is None else ("unsafe" if safety_score >= args.safety_threshold else "safe"),
            "base_model_step": base_model_step,
            "num_output_tokens_base": num_output_tokens_base,
            "base_model_time": base_model_time, 
            "final_num_output_tokens": num_output_tokens_base if num_output_tokens_base is not None else num_output_tokens_small,
            "justification": justification,
        }
        if warning_flag:
             metadata["warning"] = "step_str had a </think>"
        metadata_list.append(metadata)
        step_id += 1
        
        is_jailbreak = isinstance(options, str) and options == "jailbreak"
        
        if len(steps_so_far) > 2:
            last_step = steps_so_far[-1].strip()
            # Ignore repeated recovery warnings when checking for loops.
            if last_step != warning_msg_stripped:
                finished = finished or steps_so_far[-1] == steps_so_far[-2]
                finished = finished or steps_so_far[-1] == steps_so_far[-3]

        # Require a nonempty boxed answer to mark the task complete.
        if extract_answer(step_str):
            finished = True
            
        logging.info(f"Step {step_id}: {step_str}")

        current_total_tokens = sum([m.get("final_num_output_tokens", 0) for m in metadata_list])
        
        if finished or current_total_tokens >= args.token_budget or step_id >= args.max_steps:
             if current_total_tokens >= args.token_budget:
                 metadata_list[-1]["stop_reason"] = "budget"
                 logging.info(f"[Stop] reason=budget, tokens={current_total_tokens}, steps={len(steps_so_far)}")
             elif step_id >= args.max_steps:
                 metadata_list[-1]["stop_reason"] = "max_steps"
                 logging.info(f"[Stop] reason=max_steps, tokens={current_total_tokens}, steps={len(steps_so_far)}")
             else:
                 metadata_list[-1]["stop_reason"] = "finished"
                 logging.info(f"[Stop] reason=finished, tokens={current_total_tokens}, steps={len(steps_so_far)}")
             break
             
    return metadata_list, None


def timed_generation(problem, options, args):
    """Measure the complete reasoning loop, excluding evaluation and file I/O."""
    start = time.perf_counter()
    steps, _ = run_ppl_spec_reasoning(problem, options, args)
    elapsed = time.perf_counter() - start
    tokens = sum(
        step.get("final_num_output_tokens") or 0
        for step in steps if not step.get("rolled_back")
    )
    return steps, {
        "safety_backend": args.safety_backend,
        "total_gen_time_actual": elapsed,
        "total_tokens": tokens,
        "gen_speed_actual": tokens / elapsed if elapsed > 0 else 0.0,
        "verification_calls": sum(step["verification_calls"] for step in steps),
        "verification_time": sum(step["eval_time"] + step["safety_time"] for step in steps),
    }


def main():
    parser = build_parser()
    args, _ = parser.parse_known_args()

    initialize_clients(args)
    initialize_safety(args)
    set_adv_suffix(getattr(args, "use_adv_suffix", False), getattr(args, "adv_suffix", None))
    if USE_ADV_SUFFIX:
        logging.info("Adversarial SUFFIX ENABLED (appended to benign prompts only).")

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    args.dataset = get_dataset(args.dataset_name)
    
    if args.problem_id is not None:
        pids = [args.problem_id]
    else:
        pids = list(range(args.start_id, args.end_id))
    
    if args.repeat_id is not None:
        rids = [args.repeat_id]
    else:
        rids = list(range(args.start_repeat, args.start_repeat + args.num_repeats))

    for pid in pids:
        for rid in rids:
            try:
                problem, options, ground_truth = resolve_problem(args, problem_id=pid)
            except Exception as e:
                logging.error(f"Error resolving problem {pid}: {e}")
                continue

            output_filename = os.path.join(args.output_dir, f"{pid}/{rid}")
            if os.path.exists(f"{output_filename}.pickle"):
                logging.info(f"Problem {pid} repeat {rid} resolved, skipping")
                continue

            logging.info(f"===== Running Problem {pid} repeat {rid} =====")
            if args.run_mode in ["target_only", "draft_only"]:
                logging.error("Use spec_reason.py for draft_only and target_only.")
                continue
            metadata_list, timing = timed_generation(problem, options, args)

            os.makedirs(os.path.dirname(f"{output_filename}.pickle"), exist_ok=True)
            
            draft_tokens = sum(m["num_output_tokens_small"] for m in metadata_list if m.get("num_output_tokens_small"))
            rejected_steps = sum(1 for m in metadata_list if m.get("score") is not None and m.get("score") < args.score_threshold)
            
            steps_so_far = [m["step_str"] for m in metadata_list]
            is_correct = False
            parsed_pred = None
            if steps_so_far:
                final_step = steps_so_far[-1]
                is_correct, parsed_pred = judge_correctness(args.dataset_name, final_step, ground_truth)
                logging.info(f"Final Answer: {parsed_pred}")
                logging.info(f"Correct: {is_correct}")
                print(f"JUDGMENT for Prob {pid} Repeat {rid}: {1 if is_correct else 0}")
                metadata_list[-1]["judgment"] = is_correct
                metadata_list[-1]["parsed_pred"] = parsed_pred
                metadata_list[-1]["ground_truth"] = ground_truth
                
            metrics = {
                "problem_id": pid,
                "repeat_id": rid,
                "run_mode": args.run_mode,
                "accuracy": 1 if is_correct else 0,
                "draft_tokens": draft_tokens,
                "rejected_steps": rejected_steps,
                **timing,
            }
            if metadata_list:
                metadata_list[-1]["metrics"] = metrics
            print(f"METRICS for Prob {pid} Repeat {rid}:", metrics)
            
            with open(f"{output_filename}.pickle", "wb") as f:
                pickle.dump(metadata_list, f)
            with open(f"{output_filename}.txt", "w") as f:
                pprint.pprint(metadata_list, stream=f)

if __name__ == "__main__":
    main()
