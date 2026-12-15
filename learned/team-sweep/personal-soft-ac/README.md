# Personal MOP with one-step critics

Each Marine maximizes its own discounted action entropy at 0% collective weight. All three learn separate policies from the first decision. The SMAClite Baneling starts at 30 HP. The learner discards the simulator reward and uses no survival bonus, death penalty, kill bonus or scripted move. Death removes future options. Survivors can keep exploring after the Baneling disappears.

## Matched training results

The default training run uses neural action values and a grouped estimate for the next state. The control uses the neural estimate alone. Both start near uniform and use the same data collection schedule, actor update rule and round-40 checkpoint. See the [per-seed results](paired-summary.csv) and [evaluation code](../../matched_soft_mop.py).

| Training target | All alive at 40 | All alive at 1,400 | Baneling shot down by 40 | Mean personal entropy | Mean predicted value | Mean absolute error against one draw |
|---|---:|---:|---:|---:|---:|---:|
| Neural only | 30/45 | 29/45 | 0/45 | 114.38 | 183.98 | 116.04 |
| Neural plus grouped | 22/45 | 19/45 | 0/45 | 132.13 | 122.00 | 89.87 |

The 45 encounters per method use 15 reused layouts with the same draws across three initializations. One long trajectory per layout and seed measures discounted entropy in nats. The error compares each final neural value prediction to a single realized trajectory, so it includes outcome noise. Both the actors and the critics change between rows. The fixed-policy comparison below isolates value estimation more directly.

With the grouped estimates, all-three survival at step 40 was [11/15](grouped/seed-0/matched-long.csv), [10/15](grouped/seed-1/matched-long.csv) and [1/15](grouped/seed-2/matched-long.csv). In seed 2, 14 early detonations each left two survivors. Those survivors kept exploring, while some intact teams spent much of their time near the wall with little entropy. Seed 2 drove the pooled entropy gain. The realized entropy difference reverses in seed 1. These results cannot establish reliable survival, a causal benefit from a death or deliberate sacrifice.

## Learning rule

The [MOP paper](https://www.nature.com/articles/s41467-024-49711-1) uses soft value iteration for discrete problems and [zero-reward soft actor-critic](https://github.com/jorgeerrz/occupancy_max_paper/blob/0.1.0/code_occupancy_max/ant_mujoco/agent.py#L95-L143) for its continuous control example. This experiment adapts the latter to discrete actions and three changing policies, with action entropy coefficient one, transition entropy coefficient zero and $\gamma=0.995$.

For Marine $i$, the [training code](../../soft_mop.py) computes the neural part of the one-step target in entropy units

$$
y_i=\gamma V_i(s'),\qquad
V_i(s')=\sum_{a\in\mathcal A_i(s')}\pi_i(a\mid o'_i)
\left[\min_{k=1,2}\bar Q_{k,i}(s',a)-\log\pi_i(a\mid o'_i)\right].
$$

Here $s'$ is the single observed next state, $o'_i$ is that Marine's observation and $\bar Q$ denotes a slowly updated target network. Each dead Marine has $V_i=0$. The two networks condition on all three Marines and the threat. They predict individual values for each legal action, averaging over the teammates' behavior implicitly through experience. The sum is computed from network outputs. No alternative trajectory is simulated for each possible action. The actor optimizes expected future value plus its own current entropy.

Both networks use separate heads during and after the encounter. Values are scaled by $\log(6)/(1-\gamma)$, an upper bound for six legal actions. The output prior is 0.87 times this bound for live Marines. This prior may bias slowly learned estimates. All training data come in 40-step windows and the last transition still bootstraps. Repeated positions near the wall can have low entropy even when a Marine survives.

Each seed gets 40 rounds of 16 windows, 1,920 critic updates and 192 policy updates. The first eight rounds only train the critics. Both the neural-only and grouped runs scale the initial action logits down by a factor of 100, increase the actor learning rate from 0.00015 to 0.003 and shorten replay from 24 rounds to six. The pilot used the older random initialization, which sometimes produced highly concentrated policies before any learning. This comparison changes three settings at once. Seed 0 in the pilot already kept the team alive in 16 of 18 validation episodes before policy learning.

## Results for the frozen policies

These are mean absolute errors in nats for the same three sets of actors from the neural-only run. Lower is better. Each seed contributes eight start layouts and three Marines.

| Critic | [Seed 0](uniform/seed-0/audit-round-40/comparison.csv) | [Seed 1](uniform/seed-1/audit-round-40/comparison.csv) | [Seed 2](uniform/seed-2/audit-round-40/comparison.csv) | Overall |
|---|---:|---:|---:|---:|
| Online twin neural critics | 115.15 | 91.65 | 87.14 | 97.98 |
| Twin neural critics after refitting | 89.52 | 74.15 | 75.41 | 79.69 |
| Linear least-squares TD | 53.83 | 45.23 | 66.64 | 55.23 |
| Grouped Bellman estimate | 30.18 | 35.49 | 42.56 | 36.08 |
| Equal average of online and grouped predictions | 68.65 | 62.09 | 62.83 | 64.52 |

The online estimate averaged 184.05 nats and the measured mean was 93.22. The grouped estimate still overshot at 108.99. The mean standard error of a measured value was 9.47 nats. Critic designs were explored on this audit set, so the result is a development comparison. In 192 long evaluation episodes with these policies, 162 groups were intact at step 40 and 158 at step 1,400. A surviving Marine may repeatedly choose the same move near a wall, earning little entropy.

## Using grouped values in learning

The [grouped critic](../../bellman_table.py) clusters each Marine's observations and policy entropy into at most 96 groups per phase, using separate groups for encounters and exploration. It counts one-step transitions between groups and solves

$$
(I-\gamma \widehat P)V=\bar H .
$$

Here $\widehat P$ is the empirical transition matrix, $\bar H$ is the mean personal action entropy in a group and the absorbing death state has zero value. The table estimates the current policy's value. The neural networks still estimate individual action values. During training the grouped run recomputes a table once per round on the latest six rounds of replay, then averages its successor estimate equally with the neural target. The blend limits reliance on a small empirical table while the policies change. Replay can mix different teammate policies, and the fitted table groups states with different outcomes. The 36.08 figure is for the standalone table on frozen actors. The training-time blend and the newly learned actors have separate performance measures.

## Evaluation protocol

The 15 matched layouts have been reused for development. The [audit](../../audit_soft_mop.py) also holds the actors fixed and refits only the twin critics on 192 new training windows with 960 additional one-step updates. The [least-squares TD estimate](../../value_mop.py) uses the same training cases and solves the linear one-step equations separately for each Marine. The [grouped evaluation](../../aggregate_mop.py) also fits on the same windows. All three are post-training checks with fixed actors.

For scoring only, each of eight validation layouts has eight stochastic continuations of the frozen policy. The measured value for each Marine is the mean discounted sum of its actual policy entropies over 1,400 decisions. The missing discounted tail is bounded by $\gamma^{1400}\log(6)/(1-\gamma)<0.322$ nats. Eight draws still leave sampling uncertainty. The reported errors use 24 start-state means per seed and do not measure the ranking of individual actions.

## Reproduction

From the project root on this workstation, run

```bash
source ~/.cache/mop-starcraft/learning/venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
for seed in 0 1 2
do
  python experiments/learned/soft_mop.py --seed "$seed" --workers 4
  python experiments/learned/soft_mop.py --neural-only --seed "$seed" --workers 4
  python experiments/learned/audit_soft_mop.py --neural-only --seed "$seed" --workers 4
  python experiments/learned/value_mop.py --neural-only --seed "$seed" --workers 2
  python experiments/learned/aggregate_mop.py --neural-only --seed "$seed" --workers 4
  python experiments/learned/matched_soft_mop.py --seed "$seed" --workers 4
done
python experiments/learned/summarize_soft_mop.py
```

The grouped and neural-only checkpoints are under `grouped/seed-*/round-40.pt` and `uniform/seed-*/round-40.pt` respectively. Each neural-only `audit-round-40` directory contains the matched outcomes and value diagnostics. The pilot lives directly under `seed-*` and can be retrained with `--legacy-start`. Older branching and long-horizon experiments are archived separately and are never loaded by the new training script.
