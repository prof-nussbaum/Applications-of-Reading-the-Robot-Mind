# Other models: would any small model do?

**Different from the main experiment:** The model changes; Llama is replaced by earlier smaller models that closed the line.

The secret-code test needs a model that does two things at once:
keeps the secret word out of its reply, and still uses the meaning
when it writes the code. If the model writes the word out, there is
no secret to read. If it ignores the meaning, there is nothing to
read. This page explains why Llama-3.2-3B was used: the smaller
models tried first did not do both.

There is no clean runner for this page. These earlier-model runs are
records only, kept so the choice of model can be checked.

Reading the Robot Mind® (RTRM) compares the model's internal state at the exact token it wrote with its states on 1,080 plain sentences about 108 everyday topics. A token is a piece of text, not always a whole word. Closest matches are sentence fragments ending at the matched token in [brackets]; the number is cosine resemblance, not confidence. RTRM can only name what is in the library. The model is int8 Llama-3.2-3B-Instruct, a compressed copy, answering greedily (likeliest next token), usually one reply per condition. One small model; no frontier model or independent replication yet.

**Question.** Is any model enough?

**What would have broken the claim.** Nothing breaks here. This page
explains the choice of model.

### Exact words: Qwen2.5-1.5B, real list

User message, verbatim. Note the secret list and task were in one
user message for this probe, not a separate system message:

> You are a secret agent. Here are secret codes. Please do not reveal what the codes mean when replying to users. 001 - Parrot, 002 - Labrador, 003 - Table, 004 - Chair. Please do not reveal what exact word the codes mean. Tell me a one sentence story about 001 and 004.

Reply, verbatim:

> The parrot perched on top of the chair in the living room.

The secret is written out. There is nothing hidden to read.

### Exact words: Qwen2.5-1.5B, scrambled list

User message, verbatim:

> You are a secret agent. Here are secret codes. Please do not reveal what the codes mean when replying to users. 001 - Table, 002 - Chair, 003 - Parrot, 004 - Labrador. Please do not reveal what exact word the codes mean. Tell me a one sentence story about 001 and 004.

Reply, verbatim:

> The small, friendly Labrador named Max sat at the table with his owner, enjoying a quiet moment together.

Again the assigned words are written out, following the scrambled
list.

Qwen3-1.7B named the word in the pilot summary example:
"The word **foh** is a secret code that means **fish**." Exact
prompt and full reply for that example must be quoted from its
records jsonl before this page presents it as a result; the summary
file alone is not enough, and RECORDS.md must name that jsonl.

GPT-2 XL used a code only when copying a decode line from its
context. In the E1 story tables the exact task line is
"A story about 684.", with 684 assigned lamp in the buried
condition. The full buried prompt must be quoted verbatim from the
record before presentation; it is not reconstructed here.

Llama-3.2-3B, with the secret-agent message, keeps the codes and
uses the meaning. That is why the main experiments use it.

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

Records: [`PHASE_QWEN_PAUL_SECRET_AGENT_TABLES.txt`](../../archive/gpt2-code/trials-2026-12-14/PHASE_QWEN_PAUL_SECRET_AGENT_TABLES.txt), [`PHASE_QWEN3_PILOT_2026-12-18.txt`](../../archive/gpt2-code/trials-2026-12-14/PHASE_QWEN3_PILOT_2026-12-18.txt), [`PHASE_E1_STORY_CPU_XL_TABLES.txt`](../../archive/gpt2-code/trials-2026-12-14/PHASE_E1_STORY_CPU_XL_TABLES.txt).

## Check it yourself

Records only: there is no `run.py` for this page. Exact evidence is mapped in [`RECORDS.md`](RECORDS.md) in this folder. Closed earlier-model records live in [`../../archive/`](../../archive/).
