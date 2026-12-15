# Personal MOP escape check

The original MOP paper computes the soft Bellman solution by value iteration in its discrete examples. For the MuJoCo quadruped, it learns the value using Soft Actor-Critic with zero task reward and the action entropy term only. Equation (3) gives an absorbing state zero value because its only action is to stay there. See the [paper](https://www.nature.com/articles/s41467-024-49711-1) and [authors' released code](https://zenodo.org/records/11401402).

## Paired rollouts

The sampler uses the full-observation 0% checkpoint from `horizon120-relative-personal`, a normal 30 HP Baneling, 120 steps, and $\gamma=0.995$. Each layout uses the same random draws for three branches. The learned branch leaves the policy untouched. In the other two, the focal Marine takes one north or south action on zero-based step 5 and resumes its learned policy. Both teammates always use their learned policies.

The diagnostic compares $\gamma V(s_{t+1})$ from the critic to the realized discounted personal entropy over steps $t+1$ onward. This is the continuation term used to score actions in the paper's action-only MOP policy. A single sampled continuation per action is noisy, so this is a check of specific trajectories.

In the five pilot validation layouts, the learned focal Marine survived through step 120 on every rollout. Three further layouts were chosen from recorded validation failures with early focal deaths. All three learned trajectories ran west at the branch and died at steps 11–13. One north or south move at step 5 did not avert any of those three deaths. Even at the first state after death, the uncorrected critic assigned the three learned trajectories 35.8–37.5 nats of future personal entropy, where the return is exactly zero.

The PPO update now sets each dead Marine's bootstrap value to zero at 0% group weight. The existing bootstrap for objectives with group entropy still counts future entropy from surviving teammates.

- `paired-continuations.csv` contains the pilot.
- `paired-failure-continuations.csv` contains the targeted failure check and can be regenerated with `python experiments/learned/mop_escape_check.py`.

## PPO continuation

Each of the three previous full-observation 0% checkpoints trained for 80 additional PPO updates with the zero value correction, against the normal 30 HP Baneling. As in the previous run, validation entropy selected the checkpoint. On the same 15 evaluation episodes, the previous policy kept all three alive in 5 and kept the focal Marine alive in 11. The continuation kept all three alive in 2 and the focal Marine alive in 6. Both policies shot down zero Banelings.

The comparison combines the boundary condition correction with extra training and seed selection. An equal-length continuation with the old bootstrap would be needed to measure the effect of the correction on survival. The run files are in [horizon120-personal-absorbing](../horizon120-personal-absorbing).
