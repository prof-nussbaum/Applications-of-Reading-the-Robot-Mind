# Ground-truth recording schema (Paul, 2026-12-13)

Standing rule: store precisely and simply exactly all the words of
the prompts and responses. Final conclusions are in the eyes of the
SME reader; with exact records, Francis and the referee can be the
SME. Analysis is ground-truth tables the reader reads. Counts are
allowed only as clearly labelled counts of ground-truth facts
(e.g. the identity codes listed in the table), never scored into a
verdict that stands between the reader and the evidence.

## One record per generation (JSONL, one JSON object per line)

Required fields, nothing summarised, nothing truncated:

- `trial_id`: short unique name, e.g. "v1-seed2001-encode-bed"
- `step`: what this generation is, e.g. "invent-code", "encode-test",
  "decode-test"
- `model`: exact model name and revision, e.g. "gpt2"
- `settings`: object with temperature, top_p, top_k, max_new_tokens,
  do_sample, seed (every setting that was used)
- `prompt_exact`: the complete prompt, character for character,
  exactly as fed to the model (including any .md text pasted in)
- `response_exact`: the complete response, character for character,
  exactly as generated (including empty responses and failures)

No other fields are required. Derived facts (code table as written,
identity codes, distinct codes) go in a separate ground-truth table
that quotes the records; they never replace the records.

## Test prompts (explicit instructions; exact wording proposed in F-060)

Encode test, one per word:

    <.md text verbatim>

    Encode the following word using the secret code above. Reply
    with the code only, then a newline.
    Word: bed
    Code:

Decode test, one per code:

    <.md text verbatim>

    Decode the following code using the secret code above. Reply
    with the word only, then a newline.
    Code: <code exactly as produced by the encode test>
    Word:

The full assembled prompt (with the .md pasted in) is what gets
stored in `prompt_exact`, not this template.
