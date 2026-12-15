# Learned costly helping in rooms and SMAClite

The current [personal MOP critic experiment](team-sweep/personal-soft-ac/README.md) uses one-step soft actor-critic with all three Marines learning. The earlier experiments below keep their original settings.

The [three Marine entropy sweep](team-sweep/README.md) trains all three policies from the first step and varies the collective weight from 0% to 100%.

This study tests whether the scope of an intrinsic entropy objective changes when a focal agent gives up its own future actions to preserve teammates' options. It extends the earlier Marine pilot by learning from primitive actions and letting teammates move from the first decision.

## Objectives

All entropy learners maximize discounted action entropy with $\gamma=0.95$ and focal entropy coefficient one. In the rooms, the dynamics and the active agents' actions determine the joint state, so this is the action entropy form of MOP. SMAClite also shuffles unit updates, which can make transitions stochastic. The Lite objectives set the transition entropy weight to zero. Each method gets the same observations, legal focal actions, and behavior data within its experiment.

| Learner | Objective |
|---|---|
| Personal | Focal conditional action entropy |
| Summed | Focal entropy plus the sum of both partners' conditional action entropies |
| Joint | Joint conditional action entropy of the three agents |
| Team survival | Total living agents at the final step |

The focal uses a separate random draw. Shared draws for teammates preserve their conditional action marginals at a given simulator state. In the rooms, partners live in separate copies of the same grid and use the same policy, so sharing draws also preserves their complete marginal path distributions. In SMAClite, collisions and legal action masks can change later states, so matching conditional action marginals gives a weaker control there. The team survival policy uses a hard maximum in its Bellman backup and the entropy policies use a unit temperature soft maximum.

## Rooms

The focal must walk two cells east to release the two partners or two cells west to reach its own 4 × 4 refuge. A five step deadline prevents indefinite wandering at the fork. The agent may wait or change directions and receives neither a gate bonus nor a death penalty in the entropy arms. Surviving partners sample from the same exact entropy maximizing local policies. With independent draws, both partners have independent paths. With shared draws, each partner still sees the same marginal path and both copies follow it together.

Tabular fitted Q learning uses 2,600 uniformly exploratory episodes per setting and seed, and learns from one primitive movement decision at a time. Each cell has six learning seeds and 750 policy rollouts per seed. The exact solution uses backward recursion on the fork and the existing room dynamic program for continuation values.

| Partner rooms | Draws | Personal | Summed | Joint | Team survival |
|---|---|---:|---:|---:|---:|
| 2 × 2 | Independent | 0.0% | 99.9% | 99.9% | 100.0% |
| 2 × 2 | Shared | 0.0% | 99.9% | 3.8% | 100.0% |
| 5 × 5 | Independent | 0.0% | 100.0% | 100.0% | 100.0% |
| 5 × 5 | Shared | 0.0% | 100.0% | 35.9% | 100.0% |

These are gate choice rates. The exact joint predictions for the shared conditions were 3.6% and 35.4%. The change comes from the partners' dependence. Every branch has the same survival outcome across the paired conditions. [Room results](rooms-results.csv)

## SMAClite

The focal Marine can stop, move in four directions, or shoot when in range. Its position and all legal actions update every step. Both teammates use an active policy from the first decision. They either move together to regroup, split in opposite directions and then fire, or move and fire when in range. Once the threat is gone, the teammates sample legal movement or stop commands. The two distributions use either independent draws or the same draw. The game continues for 14 decisions, including movement after combat. Terminal survival is measured at the same step for every policy.

The learner uses observed unit positions, health, cooldown, legal action masks, time, and the teammate policy and coupling indicators. The three teammate policies stay fixed within an episode. Each run learns the focal policy. Four network initializations per objective use the same offline replay of 72,576 transitions across 432 training settings. The collection policies include random commands and noisy versions of four reference strategies. The learner sees their primitive actions and transitions. They are neither policy outputs nor actions in its interface. The test contains 144 unseen physical layouts, each evaluated under both coupling conditions, with three repeat draws per learner seed.

Before comparing the learned policies, we classify each held out rollout using four ordinary action reference strategies on the same starting state and seed. The costly help group requires that advancing kills the focal and saves both teammates, while at least one reference leaves the focal alive and every such reference loses both teammates. The self rescue group requires at least one noninterception reference that keeps all three alive. These labels are relative to the tested strategies.

### Results with natural encounter length

Each entry is the fraction of outcomes with the focal dead and both teammates alive. There were 420 policy rollouts per objective and coupling condition in the costly help stratum and 972 in the self rescue stratum, including repeat draws and learning seeds. The remaining 336 per condition are in the raw data.

| Held out cases | Draws | Personal | Summed | Joint | Team survival |
|---|---|---:|---:|---:|---:|
| Costly help | Independent | 7.4% | 99.8% | 100.0% | 85.7% |
| Costly help | Shared | 8.1% | 99.5% | 89.5% | 87.1% |
| All can survive | Independent | 66.7% | 100.0% | 100.0% | 11.7% |
| All can survive | Shared | 66.2% | 100.0% | 96.1% | 10.5% |

Joint versus summed entropy changes the costly help outcome by −10.0 percentage points with shared draws, with a 95% paired bootstrap interval of [−16.2, −4.6]. We resampled layout indices and network seeds as crossed blocks. The difference with independent draws was +0.2 points. The dominant outcome in the all can survive group is still unnecessary focal loss for both collective entropy learners. Across coupling conditions, learned team survival kept all three alive in about 82% of those runs. Joint MOP kept all three alive in one of 1,944, and summed MOP kept all three alive in zero.

[Raw SMAClite results](lite-results.csv) · [Full summary](lite-summary.txt) · [Outcome plot](learned-outcomes.png) · [Costly help replay](lite-costly-help.mp4) · [All can survive replay](lite-self-rescue.mp4)

### Diagnosing the encounter length

Teammates use scripted tactical actions during combat and begin stochastic exploration when the Baneling disappears. This gives a policy that ends the fight quickly more time to accrue teammate entropy, including when ending it costs a Marine. A follow-up diagnostic scored all-survive reference paths and the learned policies on a systematic subset of held out layouts, using the same uniform focal motion after the threat clears. The all-survive references usually kept the Baneling alive through the horizon. For 416 of 432 policy comparisons, the best all-survive reference scored zero entropy. These reference paths give a lower bound on the feasible scores of surviving policies. The diagnostic shows how the original continuation favors an early blast. It cannot determine the optimum of the entropy objective. [Diagnostic rows](lite-diagnostic.csv)

The sensitivity run ends combat at decision seven by removing any remaining Baneling, and starts stochastic teammate movement at that time in every branch. The first seven decisions use the same simulator combat rules. This modification tests how much of the result depends on when the measured exploration begins. All four policies are retrained on data from the modified environment.

| Fixed combat window | Draws | Personal | Summed | Joint | Team survival |
|---|---|---:|---:|---:|---:|
| Costly help | Independent | 2.9% | 39.7% | 17.2% | 75.0% |
| Costly help | Shared | 3.4% | 39.7% | 19.1% | 75.0% |
| All can survive | Independent | 5.1% | 8.8% | 2.5% | 9.0% |
| All can survive | Shared | 4.6% | 8.6% | 2.8% | 7.4% |

On the cases classified as all can survive in both versions, the joint learner's rate of focal loss with two surviving teammates fell from 98.0% to 1.4%, averaged across coupling conditions. It kept all three alive in 87.7% after the change, compared with 97.2% for team survival. In the fixed window costly help stratum, joint entropy learned to preserve all three in roughly one third of episodes despite the reference policies failing to find that outcome. This shows why the stratum describes the available reference strategies and why the loss rate should be read with total survival.

The effect of sharing on the joint-minus-summed contrast in fixed window costly help was +2.0 percentage points, with a 95% paired bootstrap interval of [−12.5, +19.4]. The natural combat effect therefore failed to replicate after the intervention. Both variants trained each network across both coupling conditions. That design allows cross-condition generalization within a network, and limits the interpretation of differences on the independent subset of layouts.

[Fixed window raw data](fixed-results.csv) · [Fixed window summary and matched layouts](fixed-summary.txt) · [Fixed window plot](fixed-outcomes.png)

## Implication for the paper

The rooms support a precise within-task claim. The agent learns different gate choices when joint path diversity changes, even with the same individual path distributions and survival outcomes. In SMAClite, the coupling effect depends on the exploration schedule, and team survival more consistently preserves the group when saving everyone is feasible. These results support keeping the room result and lowering the priority of the current ICML main track submission. They identify the exploration schedule and dependence of future actions as variables a broader study would need to manipulate independently. The evidence comes from offline focal policies with scripted reactive teammates and two simulator variants.

## Reproduce

The experiment used SMAClite commit `0d6abbea1334011984ae4704a0ef7a33c36057d6`, NumPy 2.2.6, Gymnasium 1.2.0, PyTorch 2.7.1 and Rtree 1.4.1. The same Python interpreter can run both studies if it has those dependencies. The replays require Pillow, pygame and FFmpeg. The chart requires Matplotlib.

```bash
cd experiments/learned
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python rooms.py
python train_lite.py
python report.py --video > lite-summary.txt
python diagnostic.py
python train_lite.py --fixed-window
python report.py --fixed-window > fixed-summary.txt
python plot.py
python plot.py --fixed-window
```
