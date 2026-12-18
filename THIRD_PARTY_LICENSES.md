# Third-Party Licenses & Data Redistribution Policy

This reproduction artifact strictly respects all upstream software, dataset, and model licenses:

1. **SequreQL Code & Synthetic 528-Probe Regression Data (`src/`, `tests/`, `scripts/`, `policies/s12_regression/`, `cached_outputs/`):**
   - Released under the [MIT License](LICENSE).
   - Multi-tenant overlay databases (`workdir/tier_a_dbs/`, `workdir/tier_b_fk_dbs/`) are **not** bundled directly because they contain Spider 1.0 table contents; `scripts/build_overlays.py` constructs them deterministically on demand inside `workdir/` after `scripts/setup_spider_data.py` fetches Spider 1.0.

2. **PCC-SQL Upstream Snapshot (`upstream_pcc_sql/`, commit `32fc2bb480d79adbfe98b20cc2bb9dd7c3c2ea32`):**
   - **Code** (`src/`, `eval/`, `benchmark/`): **MIT License**, Copyright (c) 2026 Ryoto Miyamoto — see [`LICENSES/PCC-SQL-MIT.txt`](LICENSES/PCC-SQL-MIT.txt) and `https://github.com/yamanalab/pcc-sql`.
   - **Audit Extension (`audit_engine/`):** MIT-licensed derivative analysis layer (`c1_audit/`, `c2_audit/`) layered cleanly over `upstream_pcc_sql/` without modifying upstream source files.
   - **Spider-CU Dataset (`upstream_pcc_sql/data/dev.json`):** Released by PCC-SQL under **CC BY-SA 4.0**, derived from Spider 1.0 (Yu et al., 2018); SHA-256 verified against upstream commit `32fc2bb` (`9f2c341bab3f20bdd63a100b9fcb2ff9feaf978ec0e75f5226fb848cf622ff25`). See [`LICENSES/CC-BY-SA-4.0.txt`](LICENSES/CC-BY-SA-4.0.txt).

3. **Spider 1.0 Benchmark (`external/spider_data/`):**
   - **License:** CC BY-SA 4.0 (Yu et al., 2018).
   - Consistent with upstream `pcc-sql` (`setup_spider.sh` / commit `af31da5`, `32fc2bb`), raw Spider 1.0 `.sqlite` databases, `tables.json`, and rendered `dev_prompts.jsonl` are **not redistributed** inside this artifact archive. `scripts/setup_spider_data.py` downloads Spider 1.0 directly from the official Spider release URL (`https://drive.usercontent.google.com/download?id=1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J&confirm=t`) into `external/spider_data/` and verifies all SHA-256 checksums against `checksums/checksums.sha256`.

4. **LLM Weights & Cached Outputs (`cached_outputs/`, `generation/`):**
   - Models evaluated: `Qwen/Qwen2.5-Coder-7B-Instruct` and `Qwen/Qwen2.5-Coder-14B-Instruct` (Apache-2.0 license on HuggingFace Hub; weights are not bundled here).
   - Only generated completion texts (`qwen25_coder_{7b,14b}_4bit_generations.jsonl`, containing `id`, `db_id`, `raw_output`, `extracted_sql`, token counts, and generation parameters) and generation scripts/configs are bundled; `generation/generate_prompts.py` regenerates `workdir/dev_prompts.jsonl` locally from `dev.json` + downloaded `tables.json`.
