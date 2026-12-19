# Library freeze record, experiment-401

Frozen 2026-12-13 under Paul's redirection (R-063 s2): final
sentence-level magnet measurement run, then freeze. No further
rewording rounds. Split-half stability 0.319 / rank correlation 0.346
recorded as a known limit (R-062 aggregation proposal withdrawn).

Library source commit: ff6246769f76d156b94316c40858bbae196143d6
(reworded magnet topics; reserve swaps spinach->celery,
hopscotch->dreidel). Checker: 108 topics, 1080 sentences, PROBLEMS: 0
(independently re-run by Francis, F-058).

Final magnet measurement (untrained GPT-2, paper preprocessing,
leave-one-out, sentence-level output in
pilot/MAGNET_SENTENCE_OUTPUT.txt): self-retrieval 408/960 = 0.425
(chance 0.010); magnets hits>=20: tractor 33, ambulance 29,
penguin 25, tuba 25, soccer 21, taxi 20. Trumpet 27 -> 14 after
rewording. Frozen as measured; magnets stand as near-decoy facts.

SHA-256 of frozen files:

```
32af30ce9083cfdcf39fbc043668586bf6b4ea29c42f0b098f6270997f693ac6  library/library_batch1.jsonl
442c931305bec71e9b69b5a6ba61ee0c6f51fb652879970e7140a2d96ddbeb49  library/library_batch2.jsonl
f7aea2a2aba5d0f9e075a7f5b767e6c58967dde9143f83086a79f1de20941c5e  library/library_batch3.jsonl
023f3800c8d01a7b19708079eddb88c55f6b10a341e080d3d9ff7f552fd0fa37  library/library_batch4.jsonl
11ffb38087fc4fccebf1feb90052e0ffd6917a30e19aa0ad44aa9891a5e9a00b  library/library_batch5.jsonl
1fddc3acadd11939414f61d80efce6e8464ad1466ca85adeb848cd945d6a4ade  library/library_batch6.jsonl
b60f8b4f03ecfdb80eb85ccd889bd2298be8f410fa793186f12c46afa7475c71  library/library_practice.jsonl
2f5ef5f9adb99b3126276719865d39362b61f793df40345f6a15fbb504929150  library/reserve_names.txt
82a3ad80f26983a0d0e02d894436a54b0b718f27dd8eb79af9a52c709a8a493d  library/candidates.txt
```

Any change to these files after this record is a new library version,
not a correction.
