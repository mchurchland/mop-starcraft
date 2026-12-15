# Learned full-health Baneling shot-down at 40 steps

**The selected policy shot down the full-health Baneling at step four and kept all three Marines alive in all 15 held-out SMAClite episodes.** The simulator continued through step 40 and the mean discounted collective action entropy was 110.24 nats. The Baneling's detonation routine was instrumented, so shot-downs and explosions are recorded separately.

## How the policy was learned

The team optimizes 100% collective action entropy with $\gamma=0.98$ and a 40-step horizon. Every Marine chooses primitive commands from its legal mask. The training score contains only the discounted sum of conditional policy action entropies. Kill and survival counts are logged for evaluation. No firing sequence or target outcome was provided as a training label.

Three methods proposed policies. First, six PPO runs started from existing wounded-Baneling checkpoints and trained through a health curriculum of 12, 18, 24, and 30 HP. Second, population search adjusted each actor's primitive action logits on full-health encounters. Third, a search learned four combat action preferences over a compact policy class. The front Marine observes whether a teammate can target the enemy. Each rear Marine observes whether it can target the enemy. The two rear Marines share their preference table. Every legal primitive command is a candidate. The probability of following each preference was also selected by entropy. The previously learned policy controls each Marine after the Baneling is gone.

For the third method, 1,080 preference sets were screened on two training situations. The top 90 were assessed on 12 additional training situations and 16 advanced to validation. Five preference probabilities were compared for each finalist. Full rollouts use the stock 30 HP Baneling. Candidates and checkpoints were ranked by mean discounted entropy on the same 11 validation layouts, and the final 15 episodes were run only on the selected policy.

| Method | Best validation entropy | Shot-downs on those 11 validation layouts |
|---|---:|---:|
| Health curriculum with PPO | 95.05 | 2 |
| Population search over actor logits | 90.00 | 1 |
| Search over primitive action preferences | 110.93 | 11 |

The selected policy initially sends the front Marine away from the enemy while the rear Marines move toward firing range. Once the target is available, the learned preferences favor fire. This behavior was found through the entropy score. It relies on the given policy representation, which includes whether the target is available to each role. The result demonstrates learning in this layout family with a compact policy search. It leaves the question of how to obtain the same reliability with PPO open.

## Outputs and reproduction

[Held-out episodes](held-out.csv) · [Slow replay](held-out-replay.mp4) · [Validation candidates](primitive-search-validation.csv) · [Selected policy](primitive-search-policy.npz)

From `experiments/learned`, with the existing SMAClite environment and wounded-threat checkpoints:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
python curriculum40.py
python search40.py
python primitive_search40.py
python evaluate40.py
```
