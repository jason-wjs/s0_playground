# Robot and motion data checks

1. Run `uv run s0-validate-assets --robot all` after asset changes. Compare named joint order, axes, units, ranges, standing FK, wrist and ankle frames. Check PD, armature, friction and payload against the robot spec. Then test reset, quiet stance and a small movement. Check A3 loop closure and H2's locked neck and ankle pitch end bodies.
2. Inspect the source trajectory before fitting. Verify timestamps, quaternion order, scale and floor. For roto, check the binding, time scaling, joint range and velocity, stance drift, self-collision and penetration across the full trajectory. Preserve rejected clips and solver reasons by family and amplitude.
3. Report **solved/requested** separately from tracked/evaluated. H2's historical 1,476/1,600 solved leaves 124 unsolved even if 148/148 evaluation clips complete. Count timeouts and exclusions explicitly.
4. Group raw captures, mirrors, segments and duplicate hashes before splitting. Fit priors on train only. Check synthetic IDs, seeds and scene parameters across splits. Never let a directory fallback expand an evaluation set.
5. Audit `palm_envelope` minimum body and inter-hand clearance for each mounted hand across the reference and rollout. Record the frame, closest body, units and collision threshold. A collision-free wrist trajectory can still intersect the palm envelope. Isolate geometry before changing policy rewards.

Stop on unexplained FK mismatch, unresolved capture ancestry or a missing denominator. See [data preparation](../../../s0_data/README.md).
