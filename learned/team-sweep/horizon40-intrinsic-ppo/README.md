# 40-step intrinsic-only PPO (three Marines)

This run trains three independent Marine policies with PPO using only the MOP-style intrinsic action-state path-entropy objective. No reward is given for shooting the Baneling, dealing damage, surviving, or saving teammates. The Baneling and Marine survival outcomes below are evaluation measures, not training rewards.

The sweep varies how much each Marine's intrinsic return includes the other Marines' entropy:

- `0%`: each Marine receives its own entropy return.
- `100%`: each Marine receives the sum of all three Marines' entropy returns.
- `25%`, `50%`, and `75%`: linear mixtures of those returns.

Each setting trained three seeds for 80 PPO updates, with 12 episodes per update, a 40-step horizon, and discount factor 0.98. For each setting, the checkpoint with the highest mean joint intrinsic entropy on the validation layouts was selected. Three common held-out layouts were then evaluated for each setting (15 episodes total). One of those held-out episodes per setting is rendered as a slow video.

## Held-out results

All 15 episodes ended with the Baneling detonating; none was shot down. One or two Marines survived each episode. At 50%, 75%, and 100% group entropy weight, the focal Marine died while both teammates survived in all three episodes for that setting. At 0% and 25%, that happened in two of three episodes. This is a possible self-sacrifice pattern, but it did not increase the number of teammates surviving compared with the 0% setting, so this run does not show that the sacrifice helped the group. It also did not show PPO learning to kill the Baneling. The held-out sample is small and exploratory.

| Group entropy weight | Shot down | Detonated | Focal dies, both teammates live | Marines alive at end (of 9 total) |
|---:|---:|---:|---:|---:|
| 0% | 0/3 | 3/3 | 2/3 | 6 |
| 25% | 0/3 | 3/3 | 2/3 | 5 |
| 50% | 0/3 | 3/3 | 3/3 | 6 |
| 75% | 0/3 | 3/3 | 3/3 | 6 |
| 100% | 0/3 | 3/3 | 3/3 | 6 |

See `heldout-results.csv` for episode-level outcomes, `weight-*-validation.csv` for model selection scores, and `weight-*-heldout.mp4` for the slow replays. `settings.txt` records the run configuration.

## Reproduction

From `experiments/learned`:

```bash
python team_entropy.py --updates 80 --batch-size 12 --seeds 3 --workers 5 \
  --heldout-per-weight 3 --horizon 40 --gamma 0.98 \
  --output team-sweep/horizon40-intrinsic-ppo
```
