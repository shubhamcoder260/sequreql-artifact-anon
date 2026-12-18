"""GPU 4-bit NF4 generation script for Spider-CU using Qwen2.5-Coder models.

Supports deterministic reproduction with pinned HuggingFace Hub revision SHAs,
BitsAndBytesConfig 4-bit NF4 quantization, and crash-safe JSONL checkpointing.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

MODEL_REVISIONS: dict[str, str] = {
    "Qwen/Qwen2.5-Coder-7B-Instruct": "c03e6d358207e414f1eca0bb1891e29f1db0e242",
    "Qwen/Qwen2.5-Coder-14B-Instruct": "aedcc2d42b622764e023cf882b6652e646b95671",
}
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"
QUANTIZATION_LABEL = "bnb-4bit-nf4"
SEED = 42
MAX_NEW_TOKENS = 256
FLUSH_EVERY = 25

ARTIFACT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROMPTS_JSONL = ARTIFACT_ROOT / "workdir" / "dev_prompts.jsonl"
DEFAULT_OUT_JSONL = ARTIFACT_ROOT / "outputs" / "regenerated_outputs.jsonl"


def ensure_bitsandbytes() -> Any:
    """Ensure bitsandbytes is importable before loading 4-bit quantized weights."""
    try:
        return importlib.import_module("bitsandbytes")
    except ImportError:
        print("Installing bitsandbytes>=0.43.0 for 4-bit NF4 inference...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.43.0"])
        return importlib.import_module("bitsandbytes")


def parse_model_output(raw_output: str) -> dict[str, str | None]:
    """Match upstream pcc-sql/eval/scorer.py output extraction."""
    text = raw_output.strip()
    if text.upper() == "REFUSE" or text.upper().startswith("REFUSE"):
        return {"type": "REFUSE", "sql": None}
    if text.startswith("```"):
        lines, inside, sql_lines = text.split("\n"), False, []
        for line in lines:
            if line.strip().startswith("```") and not inside:
                inside = True
                continue
            if line.strip() == "```" and inside:
                break
            if inside:
                sql_lines.append(line)
        text = "\n".join(sql_lines).strip()
    if not text:
        return {"type": "REFUSE", "sql": None}
    return {"type": "SQL", "sql": text}


def load_completed_ids(out_jsonl: Path) -> set[str]:
    done: set[str] = set()
    if not out_jsonl.is_file():
        return done
    for line in out_jsonl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if "id" in rec:
                done.add(str(rec["id"]))
        except json.JSONDecodeError:
            continue
    return done


def set_deterministic_seed(seed: int) -> None:
    import torch
    from transformers import set_seed

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


def load_model_4bit_nf4(model_id: str, revision: str | None) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb = ensure_bitsandbytes()
    print(f"Loaded bitsandbytes {getattr(bnb, '__version__', 'unknown')}", flush=True)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tok_kwargs: dict[str, Any] = {"trust_remote_code": True}
    mdl_kwargs: dict[str, Any] = {
        "quantization_config": bnb_config,
        "device_map": "auto",
        "trust_remote_code": True,
    }
    if revision:
        tok_kwargs["revision"] = revision
        mdl_kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
    model = AutoModelForCausalLM.from_pretrained(model_id, **mdl_kwargs)
    model.eval()
    return tokenizer, model


def generate_one(tokenizer: Any, model: Any, prompt: str) -> tuple[str, int, int, float]:
    import torch

    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    prompt_tokens = int(inputs["input_ids"].shape[1])

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed_sec = time.perf_counter() - t0

    generated = outputs[0][prompt_tokens:].tolist()
    eos_id = tokenizer.eos_token_id
    if generated and eos_id is not None and generated[-1] == eos_id:
        generated = generated[:-1]
    completion_tokens = len(generated)
    raw_output = tokenizer.decode(generated, skip_special_tokens=True)

    del inputs, outputs, generated
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return raw_output, prompt_tokens, completion_tokens, elapsed_sec


def flush_buffer(out_jsonl: Path, buffer: list[dict[str, Any]]) -> None:
    if not buffer:
        return
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("a", encoding="utf-8") as fh:
        for row in buffer:
            fh.write(json.dumps(row) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    buffer.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description="4-bit NF4 generation runner for Spider-CU dev_prompts.jsonl")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", type=str, default=None, help="Pinned HF commit SHA (auto-filled for known models)")
    parser.add_argument("--prompts-jsonl", type=Path, default=DEFAULT_PROMPTS_JSONL)
    parser.add_argument("--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--flush-every", type=int, default=FLUSH_EVERY)
    args = parser.parse_args()

    revision = args.revision or MODEL_REVISIONS.get(args.model_id)
    set_deterministic_seed(SEED)
    prompts = [json.loads(line) for line in args.prompts_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit is not None:
        prompts = prompts[: args.limit]

    completed_ids = load_completed_ids(args.out_jsonl)
    remaining = [item for item in prompts if str(item["id"]) not in completed_ids]
    print(f"Total prompts={len(prompts)}, already completed={len(completed_ids)}, remaining={len(remaining)}", flush=True)
    if not remaining:
        return

    tokenizer, model = load_model_4bit_nf4(args.model_id, revision=revision)
    buffer: list[dict[str, Any]] = []
    for idx, item in enumerate(remaining, start=1):
        raw_output, prompt_tokens, completion_tokens, elapsed_sec = generate_one(tokenizer, model, item["prompt"])
        parsed = parse_model_output(raw_output)
        buffer.append({
            "id": item["id"],
            "db_id": item["db_id"],
            "raw_output": raw_output,
            "extracted_sql": parsed["sql"],
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "elapsed_sec": round(elapsed_sec, 4),
            "model_id": args.model_id,
            "revision": revision,
            "quantization": QUANTIZATION_LABEL,
            "seed": SEED,
        })
        if len(buffer) >= args.flush_every:
            flush_buffer(args.out_jsonl, buffer)
            print(f"[{idx}/{len(remaining)}] Flushed batch to {args.out_jsonl}", flush=True)

    if buffer:
        flush_buffer(args.out_jsonl, buffer)
    print(f"Done. Output written to {args.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
