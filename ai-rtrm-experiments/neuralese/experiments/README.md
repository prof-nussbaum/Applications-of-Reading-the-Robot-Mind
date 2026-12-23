# Experiments

One folder per experiment, in the order a reader should take them. Each folder has a plain overview, the exact task, the result, what would have broken the claim, and links to its original records.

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

For the plain-language walk-through, start at [`../START-HERE/`](../START-HERE/).
