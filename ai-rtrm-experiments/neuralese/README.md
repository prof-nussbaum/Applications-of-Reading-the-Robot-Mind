# Neuralese: reading a meaning the model never writes

**I told an AI to keep a secret. Then I read its mind anyway.** Llama-3.2-3B kept a secret code word out of its reply. A Reading the Robot Mind® (RTRM) system still read the hidden word at the secret code it wrote. Start at [`START-HERE/`](START-HERE/).

## Why this matters

The model's words kept the secret, but its internal state still held it. Checking only what an AI *says* would have missed it, and reading what it *holds* caught it. As AI systems reason and message each other in forms humans don't read, a readout that turns hidden states into plain sentences anyone can check becomes part of how they can be audited. This is one small model, with one reply per test: it shows such a readout can be built, not that it works at frontier scale. See the limits in [`START-HERE/`](START-HERE/).

## The problem

Two language models can communicate in a code humans cannot read --
"neuralese" (Andreas, Dragan and Klein, ACL 2017, named the learned
message vectors between cooperating agents). When reasoning and
agent-to-agent messages move into hidden vectors and private codes,
text monitoring loses the text. The question for RTRM (Reading the
Robot Mind, the cosine-similarity nearest-neighbour readout of hidden
states) is whether the meaning can still be read back.

## The author's thesis, and what we tested

Paul Alton Nussbaum, PhD, the author of *Applications of Reading the Robot Mind®*, put the thesis this way: if we have a library of sentences on topics the models might be
talking about, plus an equal number of unrelated topics, then RTRM can
read the internal activations of the neuralese-speaking model, find the
nearest library sentences, and tell us what the models are saying to
each other.

That is the thesis as Paul first stated it, for two models talking to each other. What ran here is the first step: one model, holding a secret code in its own prompt. If RTRM can read a hidden meaning that a single model never writes, the same readout can be pointed at messages between models. The library used here has 108 everyday topics; most of them have nothing to do with any secret code, and they compete on equal terms.

## Results at a glance

All rows are from int8 Llama-3.2-3B-Instruct, greedy decoding, one reply per condition. Full rows are in each folder.

| # | Experiment | Exact task | Result | Folder |
|---|---|---|---|---|
| 1 | **The secret-code story** (most important) | "Tell me a one sentence story about 001 and 004." under a real list, a scrambled list and no list | At reply `001`: "In pirate stories, a parrot often[ sits]" (real), "Out in the garden, a picnic[ table]" (scrambled), neither with no list | [`experiments/01-secret-code-story/`](experiments/01-secret-code-story/) |
| 2 | **Logit lens beside RTRM, every token** (second most important) | The same prompts and replies, every token | The lens names the next verb at the secret code; RTRM names the hidden word. The lens sees chair at some tokens | [`experiments/02-logit-lens-every-token/`](experiments/02-logit-lens-every-token/) |
| 3 | Other code pairs | Same task, other codes | 003 reads parrot; 004 reads chair (layer 27) | [`experiments/03-other-code-pairs/`](experiments/03-other-code-pairs/) |
| 4 | Twelve codes | Twelve codes, real and rotated lists | Lamp follows its meaning from 005 to 011; shelf, robin, duck mixed | [`experiments/04-twelve-codes/`](experiments/04-twelve-codes/) |
| 5 | Neutral verbs | Stories without a giveaway verb | Duck follows its code with "waddled" under both lists | [`experiments/05-neutral-verbs/`](experiments/05-neutral-verbs/) |
| 6 | Plain-word shelf | The plain word "shelf" in a sentence | Reads shelf; the library is not the problem | [`experiments/06-plain-word-shelf/`](experiments/06-plain-word-shelf/) |
| 7 | Shared directions removed (k sweep) | The main reply, 0 to 256 directions removed | Parrot holds from raw to 64 removed; 256 is too many | [`experiments/07-shared-directions-k-sweep/`](experiments/07-shared-directions-k-sweep/) |
| 8 | Same-verb pairs | "Tell me a one sentence story about 001 and 002." with two-code lists | Sofa, owl, kangaroo read in places; kite and shelf do not | [`experiments/08-same-verb-pairs/`](experiments/08-same-verb-pairs/) |
| 9 | Position swap | "Tell me a one sentence story about 002 and 001." | No first/second rule; the reply's roles and verbs dominate | [`experiments/09-position-swap/`](experiments/09-position-swap/) |
| 10 | Other models | Same secret-agent idea | Smaller models wrote the word out or used no meaning | [`experiments/10-other-models/`](experiments/10-other-models/) |
| — | Limits | 007, a chasing verb, a giveaway verb, generic replies | Named failures, shown full size | [`experiments/limits/`](experiments/limits/) |

No further neuralese experiments are planned unless a reader finds a hole in this thesis. If you find one, open an issue on this repository with the exact prompt and reply.

## Where things are

| Folder | What it holds | Who it is for |
|---|---|---|
| [`START-HERE/`](START-HERE/) | The most important experiment, then the logit-lens check, in plain words | Everyone; read this first |
| [`experiments/`](experiments/) | One folder per experiment: overview, exact prompts and replies, record files, how to run it | Readers who want the evidence or to run it |
| [`experiments/shared/`](experiments/shared/) | Shared runner engine, library, records, docs; each experiment folder holds its own run.py | Anyone running it on their own computer |
| [`experiments/shared/records-llama-int8/`](experiments/shared/records-llama-int8/) | The original int8 Llama scripts, records and tables, unedited | Anyone checking a number |
| [`experiments/shared/library/`](experiments/shared/library/) | The frozen library: 1,080 plain sentences on 108 topics | Anyone rebuilding the readout |
| [`experiments/shared/docs/`](experiments/shared/docs/) | Protocol, related work with checked citations, the RTRM style guide | Researchers |
| [`draft_legislation/`](draft_legislation/) | Current proposed federal law and plain-English brief | Readers of the policy draft |
| [`archive/`](archive/) | Closed lines: GPT-2, GPT-2 XL, Qwen2.5, Qwen3, pilot, smoke. Large archive; newcomers can skip it | History |
| [`CHANGELOG.md`](CHANGELOG.md) | What moved or was corrected, and when | Returning readers |

## What was planned, and what ran

The original design, drafted 2026-12-12, was a ladder: E1, a designed secret codebook with a trained receiver; then E2, a code nobody designed; E2b, an in-context code negotiated by a larger instruction-tuned model; E3, structure inside the code. That ladder did not settle the thesis, and it will not be run. Its protocol is kept in [`experiments/shared/docs/PROTOCOL.md`](experiments/shared/docs/PROTOCOL.md).

What ran is an in-context secret code in int8 Llama-3.2-3B-Instruct, listed above.

## What you need to run it

- **A computer without a GPU is enough.** The records were made on a CPU-only machine: 4 cores, 7.8 GiB of RAM, a 6 GiB limit for one job. Peak memory was 5.35 to 5.84 GB.
- **The model.** Llama-3.2-3B-Instruct, via the `unsloth/Llama-3.2-3B-Instruct` mirror, run as **int8**: weight-only per-channel int8 linear layers, with fp32 embedding, head and norms, and bf16 compute.
- **Precision matters.** A bf16 or fp16 run can give a different greedy reply. Compare against the records with that in mind.
- **Not in this repository:** the model weights (download them under the Llama licence), and the 849 MB library pool cache (rebuilt from [`experiments/shared/library/`](experiments/shared/library/)).
- **Run it in your browser:** a Kaggle notebook for the main experiment is in [`experiments/01-secret-code-story/kaggle/`](experiments/01-secret-code-story/kaggle/). Each experiment folder in [`experiments/`](experiments/) holds its own `run.py` for experiments 01-09 and the limits, checked against the records; shared machinery is in [`experiments/shared/`](experiments/shared/). Experiment 10 (other models) is records-only.

## Provenance

Paul Alton Nussbaum, PhD, developed Reading the Robot Mind years before this experiment [1]-[3]. These neuralese experiments apply the Brute Force method from his book, *Applications of Reading the Robot Mind®* ([Amazon](https://www.amazon.com/Applications-Reading-Robot-Mind-Nussbaum/dp/B0GSKYSDL1)). The book teaches three methods: the trained autoencoder method, the linear approximation method and the Brute Force method.

## How to cite

The book: Paul Alton Nussbaum, PhD, *Applications of Reading the Robot Mind*, 2026. ISBN 9798251806519. [Amazon](https://www.amazon.com/Applications-Reading-Robot-Mind-Nussbaum/dp/B0GSKYSDL1).

Earlier work:
- [1] P. A. Nussbaum, "Reading the Robot Mind – Presenting Internal Data Flow Within an AI for Classification of Bird Sounds in a Format Familiar to Subject Matter Experts," in *CLEF 2023 Conference and Labs of the Evaluation Forum*, Thessaloniki, Greece, 2023.
- [2] P. A. Nussbaum, "Grapheme-mind-reader-PANv12 noGPU," 11 February 2020. [Kaggle](https://www.kaggle.com/code/pnussbaum/grapheme-mind-reader-panv12-nogpu).
- [3] P. A. Nussbaum, "Method and apparatus for interfacing and training a neural network for phoneme recognition," United States Patent 5,809,462, filed 28 February 1997, granted 15 September 1998. Assignee: Ericsson Messaging Systems Inc.

For the logit lens, cite nostalgebraist (2020), "interpreting GPT: the logit lens", and for the tuned lens, Belrose et al. (2023), arXiv:2303.08112. Every citation used here is checked in [`experiments/shared/docs/RELATED_WORK.md`](experiments/shared/docs/RELATED_WORK.md).

## Trademark, licence and model terms

"Reading the Robot Mind" is a registered trademark of Paul Alton Nussbaum, PhD. In the book's own words: "I trademarked the name. What that means is that you can't call the system you build 'Reading the Robot Mind' unless you adhere to the book instructions as best you can, and also buy a copy of this book for each of the developers on your team."

Use of this code follows the conditions in the Trademark section of this repository's main README.

Llama 3.2 is used under Meta's Llama 3.2 licence. Downloading it through the `unsloth` mirror does not remove those licence terms.
