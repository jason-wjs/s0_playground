# Locate the first divergence

Replay the same initial state, references, timestamps and seeds. Save the first divergent frame and nearby traces. Move to the next layer only after checking the earlier one.

| Layer | Smallest useful check |
|---|---|
| Reference | Compare the original target with the compiled and dispatched poses. Check frame, units, reachability, timing, padding and retargeting residuals. |
| Static geometry | Freeze the body and sweep hand posture. Measure palm clearance, fingertip interference and tool offsets. Keep collision thresholds identical. |
| Policy tracking | Replay in free space. Compare dispatched and measured pelvis, feet and palms in world and anchor frames. Inspect lag, saturation and slip before failure. |
| Contact and payload | Pair bare wrist, empty hand and loaded hand. Repeat with matched commands and altered contact. Report forces, recovery error and stance slip. Removing contact changes loading too. |
| High-level decisions | Compare fixed-command replay with replanning from the same state. Check target revisions, grasp state, release and termination separately. |

**A3** — Verify closed-chain reset. Pair 0 and 20 ms probes, checking effective substeps and first instability. The original sweep uses at most eight clips. Report expanded probes separately. For poor loaded arrival inspect both absolute world-frame rates and the paired delta.

**H2** — Verify named foot endpoints and body scale. Compare action rate and high-frequency energy against LAFAN1 completion, motion amplitude and foot tracking. A quiet fall can lower action rate. Report mm and %H together.

**G1** — Pin the v3 YAML explicitly. For door failures measure hinge arc, palm error, pelvis drift and grasp under fixed references with and without contact. For can tilt cross original/relaxed posture with step/skip in an isolated replay. Keep the teacher unchanged. Check state-machine versions before pooling historical episodes.

Stop at the first reproducible distinction. Record remaining competing explanations and the next test, including missing environments or traces.
