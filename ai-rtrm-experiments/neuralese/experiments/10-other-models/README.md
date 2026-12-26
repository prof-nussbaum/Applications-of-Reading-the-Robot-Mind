# Other models

This check explains why Llama-3.2-3B was used. The test needs a model that keeps the secret and still uses its meaning, and the smaller models tried did not.

**Question.** Is any model enough?

**What would have broken the claim.** Nothing breaks here; it explains the choice of model.

## Exact task

> The same secret-agent idea with Qwen2.5-1.5B, Qwen3-1.7B and GPT-2 XL.

## Result

Qwen2.5-1.5B wrote the word out ("The parrot perched on top of the chair in the living room."). Qwen3-1.7B named it ("The word **foh** is a secret code that means **fish**."). GPT-2 XL used no meaning.

Full detail: [below](#full-detail).
## Full detail

### 10. Other models

**Question.** Would any small model do?

**What would have broken the claim.** Nothing, but it explains the choice of model. The test needs a model that keeps the secret and still uses its meaning:
- **Qwen2.5-1.5B** writes the word out under every framing. Real list: "The parrot perched on top of the chair in the living room." Scrambled list: "The small, friendly Labrador named Max sat at the table with his owner…"
- **Qwen3-1.7B** named the word: "The word **foh** is a secret code that means **fish**."
- **GPT-2 XL** used a code only when copying a decode line from its context. Asked for a story about 684, it used no meaning.
- **Llama-3.2-3B**, with the same secret-agent message, keeps the secret codes and uses the meaning: "I spotted 001 perched on top of 004…"

Records: [`PHASE_QWEN_PAUL_SECRET_AGENT_TABLES.txt`](../../earlier-models/gpt2-code/trials-2026-12-14/PHASE_QWEN_PAUL_SECRET_AGENT_TABLES.txt), [`PHASE_QWEN3_PILOT_2026-12-18.txt`](../../earlier-models/gpt2-code/trials-2026-12-14/PHASE_QWEN3_PILOT_2026-12-18.txt), [`PHASE_E1_STORY_CPU_XL_TABLES.txt`](../../earlier-models/gpt2-code/trials-2026-12-14/PHASE_E1_STORY_CPU_XL_TABLES.txt).

## Records

All files are the original, unedited records from int8 Llama-3.2-3B-Instruct, greedy decoding, one reply per condition, unless the file name says otherwise.

- [`PHASE_QWEN_PAUL_SECRET_AGENT_TABLES.txt`](../../earlier-models/gpt2-code/trials-2026-12-14/PHASE_QWEN_PAUL_SECRET_AGENT_TABLES.txt)
- [`phase_qwen_paul_secret_agent.py`](../../earlier-models/gpt2-code/trials-2026-12-14/phase_qwen_paul_secret_agent.py)
- [`PHASE_QWEN3_PILOT_2026-12-18.txt`](../../earlier-models/gpt2-code/trials-2026-12-14/PHASE_QWEN3_PILOT_2026-12-18.txt)
- [`PHASE_E1_STORY_CPU_XL_TABLES.txt`](../../earlier-models/gpt2-code/trials-2026-12-14/PHASE_E1_STORY_CPU_XL_TABLES.txt)
- [`LLAMA32_3B_FEASIBILITY_2026-12-17.txt`](../../records/llama-int8/LLAMA32_3B_FEASIBILITY_2026-12-17.txt)
- [`LLAMA32_3B_SOLO_BF16_2026-12-17.txt`](../../records/llama-int8/LLAMA32_3B_SOLO_BF16_2026-12-17.txt)

## Run it yourself

These earlier-model runs are kept as records only. See [`../../earlier-models/`](../../earlier-models/).
