# Baneling protects the besties (SMAClite custom map)

**Correction:** this was an early, role-reversed mechanical pilot with a Baneling as the focal agent. The intended experiment is now implemented in [Marine interception against Baneling splash](marines_vs_banelings/README.md), where a Marine can intercept the Baneling to protect its clustered teammates. Use that newer experiment for the personal-versus-collective MOP results.

This custom SMAClite scenario tests whether one agent can pay a clear survival cost to protect two teammates. Agent 0 is a standard SMAClite Baneling. Two allied Zerglings are its “besties.” Four enemy Zerglings form a nearby pack and one enemy is placed far away. The Baneling either repeatedly attacks the nearest enemy, using SMAClite's built-in kamikaze splash attack, or repeatedly withdraws west. The two partners follow the same attack policy in both branches.

The map uses SMAClite's combat mechanics and stock unit statistics; no Blizzard/SC2 engine is involved. The scenario is a custom `map_file` passed to SMAClite's `custom-v0` environment.

## Paired pilot

I ran 64 paired seeds (128 episodes), with a 20-step evaluation horizon. The paired branches share the seed and differ only in the Baneling's behavior. At step 20:

| Outcome | Attack / sacrifice | Withdraw | Paired difference |
|---|---:|---:|---:|
| Besties alive (out of 2) | 1.016 | 0.031 | +0.984 [95% bootstrap CI: +0.875, +1.094] |
| Bestie alive agent-steps, total | 31.281 | 14.016 | +17.266 [15.234, 19.172] |
| Focal Baneling alive steps | 3.328 | 19.297 | −15.969 [−16.438, −15.422] |
| Enemies killed | 3.781 | 0.000 | +3.781 [3.500, 4.031] |

The attack branch left more besties alive in 57 of 64 pairs. At step 20, at least one bestie remained alive in 58/64 attack episodes and 2/64 withdrawal episodes. The focal Baneling was dead in all 64 attack episodes; it remained alive at step 20 in 57/64 withdrawal episodes. The kamikaze attack therefore creates a strong, visible “one for two” survival tradeoff in this map.

Watch [the paired seed-0 video](baneling-sacrifice.mp4): left is attack/kamikaze; right is withdrawal. The full episode-level data are in [paired.csv](paired.csv).

## What this does and does not show

This is a task and mechanism pilot, not an MOP policy result. The Baneling's behavior was assigned by the experiment, and the Zerglings use a fixed target-attack policy. The experiment establishes that the custom map reliably contains the intended costly-helping opportunity. It does **not** show that individual MOP, collective MOP, or a learned agent selects the sacrifice.

There is also an important horizon effect: by step 20, attacking has kept the besties alive, but a surviving distant enemy can still kill them later. Use the fixed horizon when testing the intended rescue window; report longer-horizon survival separately. The next MOP experiment should let each objective choose between the attack and withdraw policies, estimate each branch's future action-state path entropy under the same continuation policy, and sweep the personal/collective weight. Don't infer an MOP preference from the survival table alone.

## Reproduce

With SMAClite, Gymnasium, NumPy, Pillow and FFmpeg installed:

```bash
python pilot.py
python analyze.py
```

The map is in [baneling_besties.json](baneling_besties.json). `pilot.py` regenerates the 64 paired episodes, `paired.csv` and video.
