# Records: int8 Llama-3.2-3B-Instruct

The original scripts, records (`*_records.jsonl`), summaries and tables from the int8 Llama runs, 17–20 Dec 2026. **They are unedited and append-only.** The scripts sit together because many of them load `phase_llama_int8_loader.py` from this folder. They also use paths on the machine that made them, so they show exactly what was run, but they are not packaged to run elsewhere.

**Model:** Llama-3.2-3B-Instruct (unsloth mirror), labelled int8: weight-only per-channel int8 linear layers, with fp32 embedding, head and norms, and bf16 compute. Greedy decoding.

| Files (prefix) | Experiment folder |
|---|---|
| `LLAMA32_3B_*`, `phase_llama_solo_bf16.py` | Feasibility runs (bf16 and int8 fit); see [`10-other-models`](../../experiments/10-other-models/) |
| `*STAGE1_*`, `phase_llama_int8_stage1.py`, `*STAGE4*`, `phase_llama_int8_stage4b.py`, `phase_llama_int8_loader.py` | [`01-secret-code-story`](../../experiments/01-secret-code-story/) |
| `*EVERY_TOKEN_LENS_R168*`, `*LOGIT_LENS*` | [`02-logit-lens-every-token`](../../experiments/02-logit-lens-every-token/) |
| `*STAGE5*`, `*STAGE6*` | [`03-other-code-pairs`](../../experiments/03-other-code-pairs/) |
| `*STAGE7*`, `DROPPED_REPEATED_CODE_COUNTS_2026-12-19.md` | [`04-twelve-codes`](../../experiments/04-twelve-codes/) |
| `*STAGE8_R149*`, `*STAGE10_R150*`, `*STAGE11_NEUTRAL*`, `*STAGE12*` | [`05-neutral-verbs`](../../experiments/05-neutral-verbs/) (stage 12 also [`06-plain-word-shelf`](../../experiments/06-plain-word-shelf/)) |
| `*K_SWEEP*`, `*PCA_VARIANCE_BY_K*` | [`07-shared-directions-k-sweep`](../../experiments/07-shared-directions-k-sweep/) |
| `*STAGE14_R169_PAIRS*`, `*STAGE14_R171_ADDENDUM*` | [`08-same-verb-pairs`](../../experiments/08-same-verb-pairs/) |
| `*STAGE14_POSITION_SWAP_R171*` | [`09-position-swap`](../../experiments/09-position-swap/) |
| `*STAGE13_R165*`, `*STAGE15_CHASING_R172*` | [`limits`](../../experiments/limits/) |
| `SME_PAGE_INT8_LLAMA_*`, `*stage9_sme_page*`, `*sme_left_fragment*` | One-page pictures for subject matter experts. v3 is current; v1 (stage 9) predates the left-fragment rule |

Stage 9 is the SME page, not a separate experiment. Stages 2 and 3 have no files here.
