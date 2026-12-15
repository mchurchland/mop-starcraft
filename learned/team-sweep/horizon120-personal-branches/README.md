# Personal MOP in SMAClite

[Side-by-side opening](comparison.mp4) · [Full replay](actors-0-12.mp4) · [Saved network](actors-0-12.pt) · [Fresh episodes](actors-0-12-fresh.csv)

All three Marines survived through step 120 in the 15 original evaluation encounters and the 15 fresh encounters. The Baneling started at 30 HP in every rollout. Each Marine had its own actor and maximized only its own discounted action entropy. The simulator's task reward was discarded.

| Evaluation | All three survived | Baneling shot down | Mean summed entropy |
|---|---:|---:|---:|
| [Previous full-observation PPO on the original layouts](original-test.csv) | 5/15 | 0/15 | 285.32 |
| [Paired PPO on those layouts](actors-0-12-test.csv) | 15/15 | 14/15 | 377.77 |
| [Paired PPO on fresh layouts and draws](actors-0-12-fresh.csv) | 15/15 | 15/15 | 402.53 |
| [Paired PPO on the remaining validation layouts](actors-0-12-validation.csv) | 51/54 | 51/54 | 380.61 |

The original policy ran west for six consecutive moves on all 15 layouts. Both units have speed 3.15. A straight retreat preserved a lead in open space, but the west wall eventually forced the Marine to change direction. In all three episodes with immediate pursuit, the Baneling detonated by step 12. The other seven detonations occurred after the first six steps without sustained initial pursuit.

On layout 0, the new focal Marine retreated twice. The Marines then fired together, clearing the threat at step 5. The old policy lost the focal Marine at step 11. On layout 143, all three stayed alive with the Baneling still present, with very low action entropy. Survival and entropy measure different outcomes. The opening column records actions in Marine order per step. W, E, N, S are cardinal moves, a dash is stop, an asterisk is attack and x is no-op.

## Learning and selection

The [MOP paper](https://www.nature.com/articles/s41467-024-49711-1) gives the continuation score in equations 3–6. Here $\alpha=1$, $\beta=0$, $\gamma=0.995$. This is a finite-horizon, three-agent PPO approximation. Each update samples training states in the first six decisions, when the opening can change the outcome. At each sampled state, the simulator tries every legal move for one Marine at a time, using common random numbers. All three resume their current stochastic policies afterwards. For each alternative, the return is that Marine's own discounted action entropy after the decision through step 120, with zero continuation after death. PPO averages the clipped gain over the legal moves and differentiates the current action entropy directly. One continuation per action gives a noisy estimate. Execution needs only the neural actors.

The actors begin with identical random weights in Marine-relative coordinates and then update independently. Inputs include own position, relative enemy and formation positions, whether the Marine can target the Baneling, the number of Marines able to target it, and the Baneling's health and presence. The model can observe its teammates at 0% collective weight. The separate post-encounter head stays uniform over legal moves in the paired run. This approximation gives survivors continuing action entropy and prevents the long post-encounter period from dominating the opening updates.

During development, 4,096 random initializations were screened on training entropy summed over Marines. Seed 897 came from that screen. Seed 0 came from the four ordinary control seeds and already performed well. The comparison used these two promising starts, so it is sensitive to initialization. Checkpoint selection used summed validation entropy across 18 layouts, even though the gradients use only individual entropy. Seed 0 at update 12 scored highest. The initial seed 0 model kept all three alive in [45/54](initial-validation.csv) other validation episodes. The same starting network after 16 sampled PPO updates also scored [45/54](mc-0-16-validation.csv). The selected paired model scored 51/54, with failures on layouts 7, 11 and 15. The runs differ in rollout budgets and training procedure. This comparison cannot attribute the gain to a single change.

The original 15 episodes have been reused in model development. After choosing the checkpoint, the fresh run drew map positions using seed 138977 and new episode seeds in the same layout family. These results cover one map family and checkpoint. They do not establish a universal survival guarantee or show that a sacrifice benefits teammates.

## Reproduction

From the project root, with the project's learning virtual environment activated, run the commands below. The first command retrains both branch models directly from their initialization seeds. The saved checkpoint is sufficient for the evaluation commands.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
python experiments/learned/branch_mop.py
python experiments/learned/evaluate_branches.py actors-0-12 validation
python experiments/learned/evaluate_branches.py actors-0-12 test
python experiments/learned/evaluate_branches.py actors-0-12 fresh
```
