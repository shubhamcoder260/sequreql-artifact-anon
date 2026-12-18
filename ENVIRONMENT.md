# Pinned Environment, Models, Commits, Hardware & Seeds

## 1. Software & Python Environment (Reproducible CPU Governance & Evaluation)
- **Python:** `3.14.0` (`requires-python >= 3.11`)
- **SQLite Engine:** `3.50.4` (`sqlite3` Python stdlib binding)
- **Pinned Python Packages (`requirements.lock`):**
  - `sqlglot==30.40.0`
  - `pytest==9.2.0`
  - `iniconfig==2.3.1`
  - `packaging==26.4`
  - `pluggy==1.7.0`
  - `Pygments==2.21.0`
- **Cross-Parser Check (Isolated Venv):**
  - `sqloxide==0.61.1` (`sqlparser-rs` Python binding)
- **Determinism:** Zero dependence on `PYTHONHASHSEED` (`hashlib.sha256` used instead of Python built-in `hash()`; all set/key outputs deterministically ordered).

## 2. Upstream & Audit Repository Commits
- **Upstream PCC-SQL Repository:** `https://github.com/yamanalab/pcc-sql.git`
- **Audited Upstream Commit (`origin/main`):**
  `32fc2bb480d79adbfe98b20cc2bb9dd7c3c2ea32` (`32fc2bb`, `"Shorten data license note in README"`)

## 3. LLM Models, Revisions, Quantization & Decoding Settings (GPU Generation Only)
- **Dependencies (`requirements_gpu_colab.txt`):** `torch==2.10.0`, `transformers==5.2.0`, `accelerate`, `tqdm`, `bitsandbytes>=0.43.0`
- **Models & HuggingFace Hub Revision SHAs (verified unchanged since `2025-01-12`):**
  - `Qwen/Qwen2.5-Coder-7B-Instruct`: revision `c03e6d358207e414f1eca0bb1891e29f1db0e242`
  - `Qwen/Qwen2.5-Coder-14B-Instruct`: revision `aedcc2d42b622764e023cf882b6652e646b95671`
- **Quantization (`bnb-4bit-nf4`):** `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)`
- **Decoding Settings:** `do_sample=False`, `max_new_tokens=256`, `pad_token_id=tokenizer.eos_token_id`, prompt template `generation/prompt_template.py`.

## 4. Pinned Seeds & Deterministic Parameters
- **LLM Generation Seed:** `42`
- **Multi-Tenant Overlay Seed (`K=8`):** `"sequreql-tier-a-k8-v1"` via `SHA-256(f"{seed}|{db_id}|{table.lower()}|{rowid}") mod 8`, with query tenant `tau = query_idx % 8`
- **Bootstrap Latency CI Seed (`B=2,000`, 95% percentile CI):** `20261216` (`random.Random(20261216)`)
