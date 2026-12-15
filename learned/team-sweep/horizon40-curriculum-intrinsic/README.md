# 40-step intrinsic PPO with a Baneling health curriculum

All three Marines are trained from scratch with PPO. The only training objective is intrinsic MOP path entropy; there are no kill, damage, teammate-survival, or team-survival rewards. During training, Baneling health rises linearly from 10 to 30 HP over the first 75% of updates. Validation and held-out evaluation use the full-health 30 HP Baneling.

The three settings compare personal and collective entropy: 0% gives each Marine its own entropy return; 100% gives each Marine the sum of the three entropy returns; 50% mixes them equally. Each setting trained three seeds for 240 updates, 12 episodes per update, with a 40-step horizon and discount 0.98. The checkpoint with highest mean joint entropy on validation was selected for each setting. Evaluation outcomes did not select checkpoints.

## Results

The curriculum improved validation performance for the 100% setting: the selected seed shot down the full-health Baneling and kept all three Marines alive in 28/72 validation layouts. The earlier 100% runs did this in 0/72 layouts. However, the selected policy shot down the Baneling in 0/5 held-out layouts. This is an in-sample improvement, not evidence of generalization.

| Group entropy weight | Full-health shots down, held out | All three alive, held out | Mean Marines alive (of 3) |
|---:|---:|---:|---:|
| 0% | 0/5 | 0/5 | 2.0 |
| 50% | 0/5 | 0/5 | 1.8 |
| 100% | 0/5 | 0/5 | 2.0 |

The entropy-selected 50% seed showed a focal-sacrifice pattern on validation (focal dies while both teammates live in 68/72 layouts), but did not shoot down the Baneling. Other 50% seeds shot it down in 12/72 validation layouts each, which shows that seed choice is consequential; those alternative seeds were not selected because their mean joint entropy was lower. The held-out set is small, so these results are a useful diagnostic rather than a reliable estimate of performance.

See `heldout-results.csv` for episode-level results, `weight-*-validation.csv` for validation outcomes, and `weight-*-heldout.mp4` for slow replays.
