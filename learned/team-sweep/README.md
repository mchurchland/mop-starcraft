# Personal and collective entropy with all three Marines learning

The current [personal MOP critic experiment](personal-soft-ac/README.md) uses one-step soft actor-critic with all three Marines learning. The earlier experiments below keep their original settings.

The [40-step follow-up](horizon40-curriculum/README.md) learned a policy that shot down the full-health Baneling before it detonated and kept all three Marines alive on 15 of 15 held-out layouts.

Three Marines face one Baneling in custom SMAClite layouts. Each Marine learns its own stochastic policy over legal primitive commands from the first step. The simulator keeps running for 14 decisions, including when the Baneling dies early. There is no forced withdrawal, no scripted teammate, and no artificial time at which exploration begins. Each living policy can stop, move north, south, east or west, or shoot when the target is in range. A dead Marine has one possible command and contributes zero entropy.

## Objectives

All three agents receive the same collective weight $\lambda$ in a run. For agent $i$ the objective is

$$
J_i(\lambda)=\mathbb E\sum_{t=0}^{13}0.95^t
\left[(1-\lambda)H(A_{i,t}\mid S_t)+\lambda H(A_{1,t},A_{2,t},A_{3,t}\mid S_t)\right].
$$

Here $S_t$ is the shared simulator state and $A_{i,t}$ is Marine $i$'s command. Each Marine draws its command independently given the state. The joint action entropy therefore adds across the three agents at each state. Marine $i$ has coefficient one on its own entropy and coefficient $\lambda$ on each teammate's entropy. The experiment tests the weight on shared future freedom within this family of policies. It uses the action entropy term of MOP with zero transition entropy weight.

The learners receive no survival, damage, kill, or win rewards. They share observations of all units, but their actor networks have separate parameters. PPO updates each actor using its own weighted return and an explicit local entropy gradient. A central critic estimates the three returns. This keeps tactical behavior and the start of exploration under the learned policies at every weight.

## Protocol

- Test 0%, 25%, 50%, 75%, and 100% collective weight with three matched training seeds each.
- Train each team for 80 updates of 24 episodes on procedurally varied layouts, or 1,920 episodes per team. Use 216 physical training layouts and 144 held out physical test layouts. Run three paired draws per test layout and trained seed. Every weight uses the same test layouts and random draw seeds.
- Count all three alive at the 14 step horizon. Separately count whether all three are alive and the Baneling is gone. A uniform action baseline samples from the same masks throughout.
- Use a paired bootstrap that resamples layout and training seed blocks. The intervals are descriptive given the small number of training seeds.

## Full health Baneling

| Collective weight | All three alive | Mean survivors | Front dead, both others alive |
|---|---:|---:|---:|
| 0% | 2 / 1,296 | 1.60 | 42.9% |
| 25% | 2 / 1,296 | 1.67 | 49.2% |
| 50% | 0 / 1,296 | 1.77 | 63.8% |
| 75% | 0 / 1,296 | 1.83 | 78.6% |
| 100% | 0 / 1,296 | 1.87 | 82.9% |
| Uniform legal actions | 0 / 432 | 1.80 | 78.0% |

All four all-survive runs also cleared the Baneling. Higher collective weight increased the average number of survivors and made the loss of the front Marine with both teammates alive more common. No tested weight reliably kept all three alive in this layout family. These are observed frequencies. For settings with zero events, an empirical bootstrap contains only zeros and does not estimate the likelihood of an unobserved rare event.

[Survival plot](survival-sweep.png) · [Summary](summary.csv) · [Rollout data](team-results.csv) · [Paired differences](paired-contrasts.csv)

[Slow matched replay](matched-layout.mp4) · [Selected example where 25% saved all three](intermediate-example.mp4)

The matched replay uses the first held out layout and a fixed seed. The example replay was selected after examining the data. It uses one layout and common random draws where an intermediate weight kept all three alive while the endpoint weights did not. Each video lasts about 15 seconds and holds the last frame for three seconds.

### Can the Marines shoot down a full health Baneling?

Yes. A separate instrumented rerun logs whether the Baneling's detonation routine actually fires. A scripted baseline has the front Marine back up until either rear Marine can target the Baneling, then every Marine shoots when able. On the same 144 held out layouts and three simulator seeds per layout, this baseline shot the Baneling down and kept all three Marines alive in 369 of 432 runs (85.4%). A stationary shooting baseline did so in zero runs and a split-and-kite baseline did so in 252 of 432 (58.3%).

Across the 6,480 learned full health rollouts, the Marines shot the Baneling down four times. All three survived in each of those cases. The other 6,476 Banelings detonated. This distinguishes a feasible ranged coordination tactic from the behavior actually learned in the sweep. The diagnostic scores outcomes from a given method and does not establish the optimal behavior under the entropy objective.

[Kill cause and survival counts](full-health-kill-modes.csv) · [Diagnostic script](../focus_fire.py)

### Does the coordinated shot down earn more entropy?

This paired check uses the three 100% collective checkpoints. Before the Baneling disappears, each Marine either follows the regroup-and-fire command with probability $p$ or samples a legal command uniformly. The $p=0$ comparison uses the learned policy directly. In every condition the learned policy controls all Marines after the encounter. Values are actual discounted policy entropy in nats over the original 14 decisions.

| Before the Baneling disappears | All three survive | Combat entropy | Later entropy | Total |
|---|---:|---:|---:|---:|
| Learned policy | 0.0% | 21.14 | 17.58 | 38.72 |
| 75% tactical command | 40.3% | 11.43 | 17.35 | 28.79 |
| 90% tactical command | 66.0% | 5.79 | 20.48 | 26.26 |
| Deterministic regroup and fire | 85.4% | 0.00 | 23.08 | 23.08 |

The deterministic plan gains about 5.50 nats after combat and gives up 21.14 during it relative to the learned policy. Allowing some independent variation during combat recovers part of the combat entropy and loses some of the rescue reliability. These are comparisons with specific feasible policies. A different policy might preserve three Marines and enough combat variability to improve total entropy.

[Paired entropy values](fire-entropy.csv) · [Diagnostic script](../fire_entropy.py)

### Longer horizons and less discounting

Extend the same 1,296 paired encounters to 80 decisions. The policies from the preceding comparison control the first 14 decisions. After that point every surviving Marine samples uniformly from legal actions in the same simulator. The values below are the mean score of deterministic regroup-and-fire minus the score of the 100% learned team, in discounted nats. The discount only changes how the recorded paths are scored.

| Decisions | $\gamma=0.95$ | $\gamma=0.98$ | $\gamma=0.99$ |
|---|---:|---:|---:|
| 14 | −15.64 | −15.07 | −14.77 |
| 24 | −10.54 | −6.08 | −3.94 |
| 40 | −6.30 | +4.93 | +11.17 |
| 60 | −4.20 | +14.38 | +26.70 |
| 80 | −3.45 | +20.67 | +39.38 |

At 80 decisions with $\gamma=0.95$, regroup-and-fire won 65.4% of individual pairs. When it saved all three its mean gain was +4.28 nats. In the remaining 189 pairs its mean gain was −48.72 nats. Those failures kept the overall mean negative. The additional entropy available after decision 80 is at most $3\log(5)\,0.95^{80}/(1-0.95)\approx1.59$ nats for each team once the Baneling is gone, so extending these same paths beyond 80 cannot reverse the mean at this discount.

With 40 decisions and $\gamma=0.98$, regroup-and-fire had a higher score in 85.3% of pairs and a positive mean gain. This is a policy evaluation with an extended continuation. The policies were trained on the original 14 decision problem.

[Horizon summary](horizon-entropy.csv) · [Paired rows](horizon-entropy-paired.csv) · [Diagnostic script](../horizon_entropy.py)

## Wounded Baneling comparison

In a follow-up run, the Baneling starts with 6 of its usual 30 HP. Its mechanics, the Marine spawn geometry, the test layouts, and the entropy objectives remain the same. This comparison asks whether the weight affects the chances of saving everyone when the threat can be cleared sooner. The 6 HP condition was selected using validation rollouts after seeing the full health result. The wounded condition uses 60 training updates per team, with all five weights receiving the same budget. The comparison between HP conditions is exploratory and also differs in training budget.

| Collective weight | All three alive and Baneling gone | Mean survivors |
|---|---:|---:|
| 0% | 83.6% | 2.80 |
| 25% | 92.4% | 2.91 |
| 50% | 92.1% | 2.91 |
| 75% | 96.4% | 2.96 |
| 100% | 92.8% | 2.92 |
| Uniform legal actions | 26.9% | 2.16 |

The 75% setting preserved all three in 1,249 of 1,296 held out runs. Its paired improvement over 0% was 12.8 percentage points, with a 95% bootstrap interval of 8.3 to 17.4 points. The advantage over 100% was 3.5 points, with an interval of −1.4 to 10.6 points. That interval leaves the ordering of 75% and 100% uncertain. The low health condition gives the Marines a route to preserving all three through early fire. On the full health map, the learned policies at high collective weight usually preserve the rear pair at the expense of the front Marine.

[Wounded Baneling plot](wounded-threat/survival-sweep.png) · [Summary](wounded-threat/summary.csv) · [Paired differences](wounded-threat/paired-contrasts.csv) · [Rollout data](wounded-threat/team-results.csv)

[Slow matched replay](wounded-threat/matched-layout.mp4) · [Selected replay where 50% and 75% save all three](wounded-threat/intermediate-example.mp4)

## Reproduce

From the `experiments/learned` directory, with the SMAClite runtime from the earlier study:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python team_entropy.py --updates 80 --batch-size 24 --seeds 3 --workers 15
python team_report.py --video
python team_entropy.py --updates 60 --batch-size 24 --seeds 3 --workers 15 \
    --enemy-hp 6 --output team-sweep/wounded-threat
python team_report.py --directory team-sweep/wounded-threat --enemy-hp 6 --video
```
