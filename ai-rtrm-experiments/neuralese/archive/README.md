# Archive: earlier models, closed lines

Newcomers can skip this folder. It holds closed GPT-2, Qwen, pilot, and codebook records, unedited, so earlier claims can still be checked. The main secret-code result is in [`../START-HERE/`](../START-HERE/); why these models closed is in [`../experiments/10-other-models/`](../experiments/10-other-models/).

These are the neuralese experiments that came before the int8 Llama-3.2-3B result. Each line is closed. They are kept as records, unedited, so every earlier claim can still be checked.

| Folder | What it was | Why it closed |
|---|---|---|
| [`gpt2-code/`](gpt2-code/) | GPT-2 and GPT-2 XL code-writing and decoding trials (12–14 Dec 2026), the recreation and SME-sees runs, and the Qwen2.5-1.5B and Qwen3-1.7B runs in `trials-2026-12-14/` | GPT-2 XL used a code only when copying a decode line from its context; the Qwen models wrote the hidden word out, so there was no secret to read |
| [`gpt2-k1-codebook/`](gpt2-k1-codebook/) | K-1: a codebook built from GPT-2 small hidden states, with a decoding procedure and reference implementation | A designed code, superseded by the in-context secret code in Llama |
| [`pilot/`](pilot/) | Early pilot runs ("magnet" tests) | Pilot only |
| [`smoke/`](smoke/) | The unscored smoke run for the original E1 protocol | Superseded |
| [`experiment-401-README_2026-12.md`](experiment-401-README_2026-12.md) | The working README of experiment 401 as it stood before the 22 Dec 2026 reorganization | Kept for history |

Some scripts here load files by paths on the machine that made them. They show what was run; they are not packaged to run elsewhere.

**Size warning.** `gpt2-code/trials-2026-12-14/` alone holds 440 files and about 162 MB of raw trial records from the closed GPT-2/Qwen lines. It is kept so every earlier claim can be checked, but no newcomer needs it: the verdicts are in the table above and in [`../experiments/10-other-models/`](../experiments/10-other-models/).
