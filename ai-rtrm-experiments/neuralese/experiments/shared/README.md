# Shared machinery

You don't need this folder to read any experiment; it holds the single copies everything runs on.

Start with [`../README.md`](../README.md) or an experiment folder. Each experiment page stands alone, with `RECORDS.md` in its own folder and `run.py` too, except records-only experiment 10. This folder exists once so shared material cannot drift between copies.

| Folder | What it holds |
|---|---|
| [`library/`](library/) | Frozen library: 1,080 plain sentences on 108 topics |
| [`runner-engine/`](runner-engine/) | Shared clean-runner engine, generated-RECREATION.md writer, requirements, expected output |
| [`../../archive/records-llama-int8/`](../../archive/records-llama-int8/) | Original int8 Llama scripts, records, tables, unedited |
| [`docs/`](docs/) | Protocol, related work, RTRM style guide |
| [`check_links.py`](check_links.py) | Relative-link checker for ai-rtrm-experiments Markdown |

## Old-to-new path map (2026-12-27 reorganization)

GitHub does not redirect moved file paths. Old citations resolve through this map.

| Old path | New path |
|---|---|
| `neuralese/library/` | `neuralese/experiments/shared/library/` |
| `neuralese/records/llama-int8/` | `neuralese/archive/records-llama-int8/` |
| `neuralese/records/README.md` | `neuralese/experiments/shared/README.md` |
| `neuralese/runner/` engine files | `neuralese/experiments/shared/runner-engine/` |
| `neuralese/runner/run_01_secret_code_story.py` | `neuralese/experiments/01-secret-code-story/run.py` |
| `neuralese/runner/run_02_logit_lens_every_token.py` | `neuralese/experiments/02-logit-lens-every-token/run.py` |
| `neuralese/runner/run_03_other_code_pairs.py` | `neuralese/experiments/03-other-code-pairs/run.py` |
| `neuralese/runner/run_04_twelve_codes.py` | `neuralese/experiments/04-twelve-codes/run.py` |
| `neuralese/runner/run_05_neutral_verbs.py` | `neuralese/experiments/05-neutral-verbs/run.py` |
| `neuralese/runner/run_06_plain_word_shelf.py` | `neuralese/experiments/06-plain-word-shelf/run.py` |
| `neuralese/runner/run_07_k_sweep.py` | `neuralese/experiments/07-shared-directions-k-sweep/run.py` |
| `neuralese/runner/run_08_same_verb_pairs.py` | `neuralese/experiments/08-same-verb-pairs/run.py` |
| `neuralese/runner/run_09_position_swap.py` | `neuralese/experiments/09-position-swap/run.py` |
| `neuralese/runner/run_limits.py` | `neuralese/experiments/limits/run.py` |
| `neuralese/runner/run_all.py` | `neuralese/experiments/run_all.py` |
| `neuralese/docs/` | `neuralese/experiments/shared/docs/` |
| `neuralese/check_links.py` | `neuralese/experiments/shared/check_links.py` |
| `neuralese/earlier-models/` | `neuralese/archive/` |
