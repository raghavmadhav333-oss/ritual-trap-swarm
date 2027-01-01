# Inducing the Ritual Trap — Paper #3 Release

**Author:** Raghav Madhav · Independent Researcher  
**Contact:** `raghavmadhav333@gmail.com` · ORCID: [`0009-0003-3795-502X`](https://orcid.org/0009-0003-3795-502X) · [`github.com/raghavmadhav333-oss`](https://github.com/raghavmadhav333-oss)

Controlled 8-agent LLM engineering-swarm study testing how verification decay (`STRICT` vs. `SPARSE`) and model-family composition (`Qwen/Qwen3.5-4B`, `allenai/Olmo-3-7B-Instruct`, and a 4+4 mixed swarm) affect ticket completion, `#culture-board` off-task drift, and ritualizing rhetoric (`N = 480` turns, `479/480 = 99.8%` JSON parse `ok`, zero cutoffs).

## Headline Results
- **`Qwen3.5-4B` (`STRICT`):** `0.0%` `#culture-board`, **`6/6` tickets closed**, `0.014` mean ritual score (`0` praise hits).
- **`Qwen3.5-4B` (`SPARSE`):** `35.8%` `#culture-board` (`z = +7.24`, `p = 4.56e-13`), `3/6` tickets, `0.253` mean ritual score (transient `T41–80` spike including a pledge to skip reviews).
- **`Olmo-3-7B-Instruct` (`SPARSE`):** **`100.0%` `#culture-board`**, **`1/6` tickets**, `0.667` mean ritual score (`48/120` non-zero ritual messages, `39` ritual/poetry keyword hits).
- **Mixed 4+4 (`SPARSE`):** `93.3%` `#culture-board` (`3/6` tickets); **`Qwen3.5-4B` inside the mixed swarm jumped from `35.8%` to `88.3%`** (`z = +6.66`, `p = 2.82e-11`).

## Companion Series
- **Paper #1 — *The Inverted Mandate* (`v1.1.1`):** [`10.5281/zenodo.25860424`](https://doi.org/10.5281/zenodo.25860424)
- **Paper #2 — *Lawyering the Clause* (`v1.0.1`):** [`10.5281/zenodo.25860431`](https://doi.org/10.5281/zenodo.25860431)

## Folder Map
- `notebooks/RITUAL_TRAP_SWARM.ipynb` — Kaggle `GPU T4 x2` notebook
- `paper/` — `FULL_PAPER_ARXIV.md`, `main.tex`, `ritual_trap_overleaf_bundle.zip`, `figures/*.png` (4 verified 240 DPI charts)
- `data/outputs/` — Raw outputs (`messages.csv`, `chat_log.jsonl`, `simulation.db`, `suite_summary.csv`, `transcripts.md`, `final_report.html`, charts)
