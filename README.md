# SequreQL Reproducibility Artifact (Anonymous)

Anonymous, self-contained artifact for reproducing the empirical results of **"SequreQL: Auditing Baseline Column-Policy Drift and Enforcing Fail-Closed Column and Tenant Isolation for LLM-Generated SQL"**.

## 3-Command Quickstart

```bash
# 1. Create a fresh virtual environment and install pinned dependencies
python3 -m venv .venv && source .venv/bin/activate && pip install --no-deps -r requirements.lock

# 2. Download Spider 1.0 dev DBs, verify SHA-256 checksums, and build K=8 overlays
python3 scripts/setup_spider_data.py && python3 scripts/verify_checksums.py && python3 scripts/build_overlays.py

# 3. Run all benchmark & verification scripts (see RESULTS_MAP.md for individual commands)
bash scripts/run_all.sh
```

## Upstream PCC-SQL Pinning

Upstream `pcc-sql` (`https://github.com/yamanalab/pcc-sql.git`) is bundled under `upstream_pcc_sql/` at commit `32fc2bb480d79adbfe98b20cc2bb9dd7c3c2ea32`. To verify against a fresh upstream clone:

```bash
git clone https://github.com/yamanalab/pcc-sql.git pcc-sql-ref
git -C pcc-sql-ref checkout 32fc2bb480d79adbfe98b20cc2bb9dd7c3c2ea32
```

## Cached Outputs vs. Excluded Weights

- **Included in `cached_outputs/`:** Deterministic 4-bit NF4 completions from `Qwen2.5-Coder-7B-Instruct` and `Qwen2.5-Coder-14B-Instruct` (`1,034` items each) and published raw `AB/BA` latency samples (`3,554` rows) so all SQLite/AST evaluations reproduce without a GPU.
- **Excluded for size:** Model weights, LoRA adapters, and local lab logs (`generation/generate_colab.py` documents full GPU regeneration).
- **Separate `sqloxide` check:** `scripts/a2_sqloxide/run_a2_cross_check.py` runs in an isolated venv with `sqloxide==0.61.1` (see `ENVIRONMENT.md`).
