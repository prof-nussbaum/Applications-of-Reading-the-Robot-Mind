# exp-201 reversed probes — SETTLED

STATUS: settled — INCONCLUSIVE (reversed probes: behaviour collapses
to 0/180; MISSING leg passes, STORED class empty).

Behaviour on reversed probes falls to 0/180 in every arm (forward
60/60, 55/60, 29/60). The MISSING leg passes its bar, but the STORED
class holds 0 items, so the sorting claim cannot be confirmed and the
verdict is INCONCLUSIVE. Records: RESULTS_REVERSED.md.

Note (2026-12-11): `analysis_reversed.json` in this folder
contains NaN tokens and is not strict JSON (Python's json module
reads it; strict parsers reject it). The banked record is left
as written; this note is the warning.
