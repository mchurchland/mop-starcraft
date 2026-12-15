# Costly helping in SMAClite

The [learned policy study](../learned/README.md) compares personal MOP, summed individual entropy, joint entropy, and team survival with mobile teammates and held out layouts.

The custom-map study that directly tests Marine self-sacrifice against Baneling splash is now available in [smaclite_custom/marines_vs_banelings](smaclite_custom/marines_vs_banelings/README.md). It includes a personal-versus-collective MOP-style entropy sweep and controls for splash, teammate spacing, and path dependence. The stock-map pilot below is an earlier, separate combat benchmark.

This is a restricted-policy pilot on the stock 3s_vs_5z map of [SMAClite](https://github.com/uoe-agents/smaclite), a Gymnasium reimplementation of the StarCraft Multi-Agent Challenge. The native Blizzard engine was not used. The stock combat dynamics determine damage, targeting and survival.

In 64 paired seeds (128 episodes), agent 0 moved east for six steps in one branch and west in the other, using stop as the fallback for an unavailable direction. Other agents sampled uniformly from legal actions. After step six all surviving agents used this same uniform policy. Within each pair the simulator seed and per-unit random draws were matched. The experiment ended at game termination or 40 steps. No game score or win bonus entered policy evaluation.

The evaluated intrinsic return is discounted conditional action entropy under the specified policies (gamma 0.95, beta zero for transition entropy). Each uniform decision contributes log(number of legal actions), each forced move contributes zero, and dead units contribute zero. Independent action draws given the state make the group term the sum of conditional entropies. At the initial fork the entropy-optimal probability of advancing among the two options is logistic((1-lambda) delta_personal + lambda delta_group), using the estimated mean differences. These are predicted choice probabilities under this policy restriction. No end-to-end training or optimal continuation search was performed.

| Advance minus withdraw | Paired mean | 95% paired bootstrap interval |
|---|---:|---:|
| Focal survival at step 20 (probability) | -0.875 | -0.953 to -0.797 |
| Partners alive at step 20 (count out of two) | +0.703 | +0.547 to +0.844 |
| Focal action entropy (discounted nats) | -8.290 | -9.291 to -7.222 |
| Team action entropy (discounted nats) | -4.016 | -5.088 to -2.951 |

Advancing had an individual cost and bought time for the two teammates. The measured entropy gains for the partners did not cover the focal agent's loss. Both endpoint objectives favored withdrawing, so the estimated preference did not cross 50% for any convex mixture. At full team weight the estimated advance probability was 1.77% (bootstrap interval 0.61–4.97%). The result is specific to this opening, horizon, state distribution and continuation policy. Step-20 counts use final unit status if a game ends earlier.

[See the seed-0 paired replay](seed-0-paired.mp4). These are the two experimental interventions, rendered by SMAClite, with the final frame held when a branch ends. [Episode-level results](paired.csv).

## Reproduction

SMAClite commit 0d6abbea1334011984ae4704a0ef7a33c36057d6, Python 3.13, Gymnasium 1.2, NumPy 2.2, scikit-learn 1.8, pygame, Rtree 1.4.1 (installed separately in place of upstream's older pin), Pillow and FFmpeg. Run pilot.py then analyze.py in the same directory. The latter reports 10,000 seed-pair bootstrap resamples. Sampling intervals do not include map or policy-selection uncertainty.
