# Same-verb pairs, both words in the library

Pairs of library words that can share one verb, with two-code lists, so filler words in a longer list cannot prime the reading.

**Question.** Do filler words in the list prime the reading?

**What would have broken the claim.** Clean reads vanishing once the fillers are gone.

## Exact task

> "Tell me a one sentence story about 001 and 002." with two-code lists: sofa/lion, kite/eagle, shelf/owl, seesaw/kangaroo (stage 14). These counts are not comparable with the four-code main table.

## Result

Sofa, owl and kangaroo read in places ("The family cuddles together on the[ sofa]" · 0.2045). Kite and shelf do not, and "shelves" was written out once.

Every pair, full size: [strengthening check 8](../../strengthening-experiments/README.md#8-same-verb-pairs-both-words-in-the-library-stage-14).

## Records

All files are the original, unedited records from int8 Llama-3.2-3B-Instruct, greedy decoding, one reply per condition, unless the file name says otherwise.

- [`PHASE_LLAMA_INT8_STAGE14_R169_PAIRS_2026-12-19.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE14_R169_PAIRS_2026-12-19.txt)
- [`PHASE_LLAMA_INT8_STAGE14_R169_PAIRS_TABLES.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE14_R169_PAIRS_TABLES.txt)
- [`phase_llama_int8_stage14_r169_pairs_records.jsonl`](../../records/llama-int8/phase_llama_int8_stage14_r169_pairs_records.jsonl)
- [`phase_llama_int8_stage14_r169_pairs.py`](../../records/llama-int8/phase_llama_int8_stage14_r169_pairs.py)
- [`PHASE_LLAMA_INT8_STAGE14_R171_ADDENDUM_2026-12-19.txt`](../../records/llama-int8/PHASE_LLAMA_INT8_STAGE14_R171_ADDENDUM_2026-12-19.txt)

## Run it yourself

A clean runner, with pinned requirements and the expected output to compare against, is being packaged and checked against these records. Until then, the original scripts are in [`../../records/llama-int8/`](../../records/llama-int8/). They show exactly what was run, but they load files from paths on the machine that made them. See [what you need](../../README.md#what-you-need-to-run-it).
