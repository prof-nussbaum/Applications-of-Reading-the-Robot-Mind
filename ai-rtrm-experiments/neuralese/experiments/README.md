# Experiments: every check against the thesis

**The thesis.** When Llama-3.2-3B keeps a secret code word out of its reply, Reading the Robot Mind® (RTRM) can still read the hidden meaning at the secret code it wrote. It does this when the reply uses that meaning at the secret code's position.

The most important experiment is the one-sentence story about a secret code, in [`../START-HERE/`](../START-HERE/). A secret-agent system message gives Llama the list "001 - Parrot, 002 - Labrador, 003 - Table, 004 - Chair". Asked "Tell me a one sentence story about 001 and 004.", Llama replies "…I spotted 001 perched on top of 004…". At its `001`, RTRM's closest row is "In pirate stories, a parrot often[ sits]" · 0.2193. Scramble the list so 001 means Table, and the row becomes "Out in the garden, a picnic[ table]" · 0.1556. With no list, it reads neither.

That is one greedy reply per list. Each check on this page asks one question: **could something other than RTRM reading the hidden meaning explain it?** Each check could have broken the claim. The logit lens comes first because it is the most important of these checks: it answers the strongest objection with a readout developers already trust.

No new experiments were run for this page. Everything here comes from the records in [`../archive/records-llama-int8/`](../archive/records-llama-int8/).

## At a glance

| Read in this order | Check | Question it answers | What happened |
|---|---|---|---|
| [1](./02-logit-lens-every-token/) | **Logit lens beside RTRM, every token** | Would the readout developers already trust show it? | At the secret code, the lens names the next verb; RTRM names the hidden word. The lens does see meaning at some tokens (chair). |
| [2](./01-secret-code-story/) | Scrambled list and no list | Is it the list's order, or the number itself? | The reading moves with the meaning; with no list it reads neither |
| [3](./03-other-code-pairs/) | Other code pairs | Is 001-as-parrot one lucky pair? | 003 reads parrot; 004 reads chair (layer 27). As Labrador, 004 reads dog-mention sentences |
| [4](./04-twelve-codes/) | Twelve codes | Does it follow the meaning or the number? | Lamp reads lamp under 005 and 011; owl reads owl under 012. Shelf, robin and duck are mixed |
| [5](./05-neutral-verbs/) | Neutral verbs | Does a verb in the prompt give it away? | The prompt gives no giveaway verb; the reply supplies "waddled", and duck follows its secret code under both lists |
| [6](./06-plain-word-shelf/) | Plain-word shelf | Is the library missing a word? | No: the plain word reads shelf. Code-shelf is the limit |
| [7](./07-shared-directions-k-sweep/) | Shared directions removed (k sweep) | Does one tuned setting create it? | Parrot holds raw and with 1 to 64 removed; 256 is too many |
| [8](./08-same-verb-pairs/) | Same-verb pairs, two-code list | Do filler words in the list prime it? | Sofa, owl and kangaroo read cleanly in places; kite and shelf do not |
| [9](./09-position-swap/) | Position swap | Does first or second mention decide it? | No rule found; the reply's roles and verbs dominate |
| [10](./10-other-models/) | Other models | Is any model enough? | No: smaller models wrote the word out or used no meaning |
| [—](./limits/) | Limits: 007, chasing, "lighting up" | Where does it break? | Named in [`limits/`](./limits/), full size |

## How to read the rows

- **Exact words.** Prompts and replies are quoted exactly, never paraphrased.
- **Left fragments.** Each row is a library sentence cut at the matched token, shown \[in brackets\]. The model's state at a token sees only the words to its left, so the right side is never shown.
- **Score.** The number after "·" is cosine similarity.
- **Where the topic sits:**
  - *identity*: the match is the word itself;
  - *topic before the match*: the topic word sits earlier in the fragment.
- **Setting.** Unless marked, rows are layer 21 of 28, with the library mean and its top 64 shared directions removed. "Raw" means nothing removed.
- **Stage labels.** A label such as "stage 7" in full detail names the original batch of runs in the records. It is provenance, not a step the reader must follow.
- **Counts.** Counts are footnotes. The rows come first.

## The folders

One folder per experiment. Each has a plain overview, the exact task, the result, what would have broken the claim, the full detail, and a map to its original records. Experiments 01-09 and limits also have a runner; experiment 10 is records-only.

| # | Folder | In one line |
|---|---|---|
| 1 | [`01-secret-code-story/`](01-secret-code-story/) | The most important experiment: Llama keeps a secret code, and RTRM reads the hidden word at the code |
| 2 | [`02-logit-lens-every-token/`](02-logit-lens-every-token/) | The second most important: the logit lens names the next verb at the code, while RTRM names the hidden word |
| 3 | [`03-other-code-pairs/`](03-other-code-pairs/) | Other codes and meanings |
| 4 | [`04-twelve-codes/`](04-twelve-codes/) | The same meaning under different numbers |
| 5 | [`05-neutral-verbs/`](05-neutral-verbs/) | Prompts without a giveaway verb |
| 6 | [`06-plain-word-shelf/`](06-plain-word-shelf/) | Is the library missing a word? |
| 7 | [`07-shared-directions-k-sweep/`](07-shared-directions-k-sweep/) | Does one tuned setting create the result? |
| 8 | [`08-same-verb-pairs/`](08-same-verb-pairs/) | Two-code lists, no fillers |
| 9 | [`09-position-swap/`](09-position-swap/) | First or second mention |
| 10 | [`10-other-models/`](10-other-models/) | Why Llama-3.2-3B |
| — | [`limits/`](limits/) | Where the reading fails |

## What survives

The claim that survives these checks is narrow: **the reading follows the meaning, not the secret code, when the reply uses that meaning at the secret code's position.**

No further neuralese experiments are planned unless a reader finds a hole in this thesis.

**Found a hole?** Open an issue on this repository with the exact prompt, the exact reply and what you think it shows. A good hole is the most useful thing a reader can send us.

The method is the Brute Force method, one of three taught in *Applications of Reading the Robot Mind®* by Paul Alton Nussbaum, PhD ([Amazon](https://www.amazon.com/Applications-Reading-Robot-Mind-Nussbaum/dp/B0GSKYSDL1)). The main experiment, told for newcomers, is in [`../START-HERE/`](../START-HERE/).

## Run and check

Each experiment folder holds its README, `run.py` (except records-only experiment 10), and `RECORDS.md`. Running an experiment's `run.py` with no arguments writes its generated `RECREATION.md` show-all recreation into that folder in the reader-first layout (plain-words intro, result at a glance, target neighbourhood, told/asked/reply per prompt, word-by-word tables folded with code tokens open, run details and counts at the end; over about 1 MB it splits per prompt into `RECREATION_rows_*.md` parts with `RECREATION.md` as summary and index; terminal summary and file path only); `python3 run.py --checks-only` prints the fast picked CHECK rows and writes nothing. Run all clean runners checks-only with [`run_all.py`](run_all.py). The committed `RECREATION.md` files were generated 29 December 2026 on an x86 machine and match the records; the same experiment 01 rerun on a Jetson Orin (ARM) differed in the third decimal and in its no-list row, published in full in the [retest run log](../archive/RETEST_RUN_LOG_2026-12-29.md). Shared single copies live in [`shared/`](shared/); you don't need that folder to read any experiment. Closed earlier models live in [`../archive/`](../archive/).
