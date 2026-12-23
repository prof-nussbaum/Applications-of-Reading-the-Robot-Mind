# RTRM Style Guide — presenting results to Paul

**Standing instruction (Paul, 2026-12-16):** whenever Francis presents results of any kind to Paul or to the referee Fable, load this guide as context first and present under it. Do not present results from memory of the rules; read this file.

## The non-negotiable: show the actual recreation

When results involve a model reading an input, the deliverable is the **actual RTRM recreation of the input** — never a description, summary, or count in its place.

1. **Every input token, in order**, at minimum for the task lobe (the task line / final instruction segment) when the full prompt is long; the whole prompt when it is short enough. State which scope was used.
2. **Beside each input token, its three closest library tokens** for each reported layer/setting (e.g. L21 raw, L21 pc64, L27 pc64 — raw beside PCA-64 always). Each neighbour is shown as its left-context fragment only, ending at the matched token in [brackets], with cosine (and distance = 1 − cosine). Never show the right side of the library sentence: a causal state cannot see it (Paul, 2026-12-18). Say on each row whether the topic word is before the matched token, is the matched token itself (identity case, labelled as such), or is not in the left fragment.
3. Show the **exact prompt verbatim** (entire rendered prompt, including chat-template wrapping when used) and the **exact reply verbatim**, with the exact grading behind any label. No shorthand condition labels ("plain, eagle", "buried, eagle") without the exact prompt, exact response, and grading spelled out behind them.
4. **Controls beside the result, same form:** true beside shuffled beside none/no-context, same tokens, same layers — so priming and magnets are visible in the rows themselves, not argued in prose.
5. **Counts are a footnote.** Statistics are the appendix, never the headline. The recreation rows argue; the prose points ("find lamp in the list; notice it appears identically in shuffled").
6. Never describe the words instead of showing the words. If the recreation was not computed, say so plainly and compute it before presenting — do not substitute a summary of what it would show.

## SME-first form

- The audience is the layperson SME, never the analyst. For LLM work the native format is WORDS: verbatim prompts, ranked token tables, big readable type. Pictures => the summary IS pictures. Audio => the summary IS audio.
- Short plain sentences. Every technical term unwrapped on first use. No clever idioms, no coined names.
- Key numbers are anchors in the story, never the headline.
- Example prompts are natural, everyday sentences people actually type — never awkward or nonsensical ones.
- Updated visuals go out under a NEW filename (the client caches attachments by path).

## Honesty form

- PREDICTED vs ACTUAL stated explicitly; refutations at the same prominence as confirmations; humble framing; caveats and next steps discussed.
- Language discipline: RTRM does not "find" anything (we run the matching on the model's states); the model does not "assemble" a mosaic (we paste pool material per the matches). The method is the **RTRM cosine-similarity method**, never "RTRM autoencoder". The trained network is the **decoder**, never "unblender".
- Tokens are not words: list piece counts before scoring; never score next-token against a whole multi-piece word; a miss that is the correct first piece is a metric bug until proven otherwise.
- A token's state is its whole left-context fragment — label the fragment, not just the token. Geometry prompts and decision/scoring prompts are different objects; never present one as the other; never ellipsize a scoring prompt.
- Substitution scores are reported as full-vs-carrier pairs, never lone accuracies. Carrier results show a pronoun is not necessary, not that it is unused. Near-tied margins are noise.
- Every retrieval figure sits beside a model-free text-search baseline where one applies.
- Fail quickly and loudly: the moment something fails, say so plainly in the same turn — what failed, what it means, what happens next.
- No more "what is a word" calibration prompts (Paul, 2026-12-18): stick to the one sentence story about code. A matched token that is the topic word itself is the identity limit; label it, do not present it as the topic residing in the left context.
