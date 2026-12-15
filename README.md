# When would a MOP agent sacrifice itself?

How much weight would an agent have to give its teammates’ future options before it gives up its own? **The prediction is that the more freedom its teammates stand to gain, the less weight it takes.**

[Room experiment](gate/README.md) · [SMAClite results](learned/team-sweep/personal-soft-ac/README.md) · [Per-seed data](learned/team-sweep/personal-soft-ac/paired-summary.csv)

> **Work in progress.** Much of this prototype was vibe-coded. Take the learned results with a grain of salt. The room model gives an exact prediction under its assumptions. We haven’t established that the learned agents make the same trade-off.

## 1. The rooms isolate the trade-off

One agent can retreat into a private refuge or open a gate that saves two teammates at the cost of its own life. The number of lives saved stays fixed. Only the size of the rooms the teammates enter changes.

The model uses the action-entropy form of the [Maximum Occupancy Principle (MOP)](https://www.nature.com/articles/s41467-024-49711-1). It values the variety of future actions available under a policy. An agent forced to repeat a single action earns zero action entropy, even if it survives.

$$
J_i(\lambda)=(1-\lambda)J_i^{\mathrm{personal}}+\lambda J^{\mathrm{joint}}
$$

Here $\lambda$ is the collective weight. At zero, the agent values only its own discounted action entropy. At one, it values the team's joint action entropy. The **crossover** is the weight where opening the gate and retreating become equally likely.

| Room per teammate | Crossover | Chance of opening the gate at 50% weight |
|---|---:|---:|
| [1 × 1 replay](gate/room-1x1.mp4) | Never | <0.001% |
| [2 × 2 replay](gate/room-2x2.mp4) | 61.1% | 4.81% |
| [5 × 5 replay](gate/room-5x5.mp4) | 47.1% | 73.01% |

These exact calculations use 20 moves after the decision, $\gamma=0.95$, independent teammates and total joint entropy. When both teammates must mirror each other in the 5 × 5 rooms, the crossover rises to **94.3%**. Each teammate still has the same individual paths, but together they can generate fewer distinct pairs of paths. [See the movement control](gate/README.md#control-same-individual-options-different-collective-options).

![Probability of opening the gate as the collective weight changes across room sizes](gate/sacrifice-curves.png)

## 2. Can the agents learn it in SMAClite?

Three Marines face one full-health Baneling. One Marine could intercept it far enough away to spare the other two. All three learn from the first step. They receive no reward for survival, damage, kills or winning.

The latest experiment checks the **0% collective-weight baseline**. It uses [one-step soft actor-critic](learned/soft_mop.py) and collects 40-step windows. A dead Marine has zero future value. A living Marine at the end of a window still gets an estimate of future entropy. Longer trajectories are used only for evaluation.

| Critic used in training | All three alive at step 40 | Baneling shot down by step 40 | Mean personal entropy |
|---|---:|---:|---:|
| Neural networks alone | 30/45 | 0/45 | 114.38 nats |
| Neural networks plus [grouped states](learned/bellman_table.py) | 22/45 | 0/45 | 132.13 nats |

Each row covers three training seeds on the same 15 development layouts. Entropy is the discounted sum per Marine over 1,400 evaluation steps, measured using natural logarithms. The runs with grouped states had higher average entropy and fewer intact teams. One seed drove most of that difference.

### What’s still going wrong?

- **The critic can misjudge future options.** With the policies held fixed, grouping similar states reduced mean absolute prediction error from 98 to 36 nats. We still need to check whether it ranks escape and interception correctly.
- **Training is unstable.** With grouped states, all three Marines survived to step 40 in 11/15, 10/15 and 1/15 encounters across seeds. Some surviving teams got stuck near a wall with little freedom to move.
- **A death can look like sacrifice by accident.** In the [highest-entropy run](learned/team-sweep/personal-soft-ac/grouped/seed-2/matched-long.csv), early detonations left two survivors in 14/15 encounters. Every Marine was optimizing only its own entropy.

### The next test

Replay the same starting state with the focal Marine escaping in one branch and intercepting in the other. Measure whether interception reduces its own expected future options and increases its teammates’ options. Then vary the collective weight and check whether the crossover shifts with the freedom available to survivors. Include layouts where everyone can escape as a control.

## Inspect the results

From this directory, run the following with Python 3 to check the paired records and regenerate the [summary CSV](learned/team-sweep/personal-soft-ac/paired-summary.csv). It uses only the standard library.

```bash
python learned/summarize_soft_mop.py
```

For training, see the [simulator dependencies](starcraft/README.md#reproduction) and [training and evaluation commands](learned/team-sweep/personal-soft-ac/README.md#reproduction). Those commands assume the parent directory contains this repository under the name `experiments`. The runs used Python 3.13, PyTorch 2.7.1, NumPy 2.2.5 and [SMAClite](https://github.com/uoe-agents/smaclite/tree/0d6abbea1334011984ae4704a0ef7a33c36057d6).

The [earlier weight sweep](learned/team-sweep/README.md) and [replay with moving teammates](learned/team-sweep/horizon120-personal-branches/mobile-teammates.mp4) used different training methods from the current baseline.
