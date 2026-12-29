# Base-model identity organizes collective intelligence in teams of language-model agents

Code, procedural task generators, raw episode transcripts, and offline analysis scripts for reproducing all statistical results, tables, and figures in the study.

Permanent archival record (all versions): [https://doi.org/10.5281/zenodo.25768283](https://doi.org/10.5281/zenodo.25768283) (`v1.0.0` snapshot: [10.5281/zenodo.25768284](https://doi.org/10.5281/zenodo.25768284)).

## Repository layout

- `code/battery.py`: Procedural generators and exact scoring functions for the six battery tasks (`GEN`, `MAT`, `LOG`, `EST`, `PLAN`, `NEG`), the scheduling criterion (`CRIT`), and the higher-order false-belief task (`TOM`).
- `code/runner.py`: Episode state machine, prompts, personas, and interaction protocols (`RR`, `FREE`, `MGR`).
- `code/make_items.py`, `code/calibrate.py`, `code/selftest.py`, `code/selftest2.py`: Deterministic item generation, pilot difficulty calibration, and solver verification tests.
- `code/score_episodes.py`, `code/audit.py`: Episode scorer and completeness auditor for raw JSONL transcripts.
- `code/reproduce_study1.py`: End-to-end offline statistical reproduction (re-scores all raw transcripts and recomputes all psychometric, regression, bootstrap, permutation, nominal-group, transcript-audit, and token-accounting analyses).
- `code/reproduce_figures.py`: Pure-matplotlib reproduction of main figures (`Fig1`–`Fig5`) and supplementary figures (`FigS1`–`FigS6`).
- `data/design/`: Production items with solver ground truth (`items_prod.json`), selected difficulty levels (`levels.json`), team definitions (`team_definitions.json`, 108 main + 18 retest teams), and episode specification shards (`shard0`–`shard7`).
- `data/raw/`: Complete raw transcripts for all 1,362 episodes (4,392 model calls).
- `data/pilot/`: Pilot items, transcripts (276 episodes), scores, and calibration log.
- `data/results/`: Reference episode scores, team and agent tables, nominal-group matches, transcript audits, and statistical summary JSON.

## Environment

Tested with Python 3.11+ (`requirements.txt`):

```bash
pip install -r requirements.txt
```

## Offline reproduction

All commands below run offline from the repository root without external API calls.

1. Verify episode completeness and audit integrity:
   ```bash
   python code/audit.py
   ```
2. Run battery self-tests (optional; checks optimal = 1.0 and empty = 0.0 across seeds):
   ```bash
   python code/selftest.py
   python code/selftest2.py
   ```
3. Reproduce all episode scores, derived tables, and statistical results (writes to `outputs/study1/`):
   ```bash
   python code/reproduce_study1.py
   ```
4. Reproduce main figures (`Fig1`–`Fig5`) and supplementary figures (`FigS1`–`FigS6`) (writes to `outputs/figures/`):
   ```bash
   python code/reproduce_figures.py
   ```

## Analysis Details

- `code/reproduce_study1.py`: Increased subgroup parallel-analysis permutations (Fig. S2B) from 500 to 10,000 with deterministic per-subgroup seeds and added leave-one-task-out residual-vs-teaming-gain sensitivity diagnostics.
- `code/reproduce_figures.py`: Distinguished PC1, PC1/first-factor, and bifactor general-factor (`65.6%`) metrics explicitly in Fig. 1C, and aligned Fig. 3A baseline labels.

## License

Code is released under the MIT License (`LICENSE`); data files are provided for research reproduction.
