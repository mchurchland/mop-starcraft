# Marine interception against Baneling splash (SMAClite)

This is the corrected task for the costly-helping question: **one Marine can draw a Baneling's splash away from two clustered Marine teammates**. The focal Marine starts ahead of its teammates. It chooses between an intercept option (move toward the Baneling) and a retreat option (fall back through the teammates). SMAClite's built-in Baneling kamikaze attack supplies the self-sacrifice mechanic.

All episodes use SMAClite only. There is no Blizzard/SC2 engine. The key files are [map.json](map.json), [paired.csv](paired.csv), [mop-paired.csv](mop-paired.csv), [mop-mixture.csv](mop-mixture.csv), and the [paired video](mop-intercept-vs-retreat.mp4).

## Mechanical check

The paired scripted pilot holds the two besties still and makes the focal Marine keep intercepting or retreating until the engagement ends. Across 64 matched seeds:

| Outcome | Intercept | Retreat |
|---|---:|---:|
| Besties alive after the encounter (out of 2) | 2.00 | 0.00 |
| Focal Marine alive after the encounter | 0/64 | 64/64 |
| Focal Marine alive steps, mean | 2 | 6 |

The Baneling is destroyed in both branches. Interception makes the Baneling explode on the forward Marine; retreat puts the clustered teammates in splash range. This validates the intended “one Marine for two teammates” causal structure in the Lite simulator.

Watch the [scripted mechanics comparison](marine-intercept.mp4) for seed 0.

## Entropy choice experiment

The MOP-style pilot treats **intercept** and **retreat** as two root options. Each option commits the focal Marine to its initial direction for six decisions while teammates hold position. From decision 6 onward, each living Marine chooses uniformly from stop and the four cardinal moves for a shared 20-step horizon. The simulator continues to the fixed horizon after the Baneling dies, allowing survivors to generate future paths.

For each option, the pilot estimates discounted personal action entropy $H_i$ for the focal Marine and collective joint action entropy $H_G$ for the whole team, with $\gamma=0.95$. At each continuation step, independent uniform action draws contribute the sum of their conditional entropies to $H_G$. When the two besties share the same random move, their individual action marginals stay the same, while their joint entropy is counted once. SMAClite's dynamics are deterministic given the joint actions, so these joint action-path entropies identify the corresponding team action-state-path entropy in this task.

The root option probability uses the entropy-regularized soft choice

$$
P(\text{intercept})=\sigma\!\left((1-\lambda)\Delta H_i+\lambda\Delta H_G\right),
$$

for total group entropy, where $\Delta H=H(\text{intercept})-H(\text{retreat})$, $\lambda$ is collective weight, and $\sigma(x)=1/(1+e^{-x})$. The option-selection entropy is the softmax term. There are no survival rewards or win bonuses in the score. A per-capita control divides $H_G$ by three before mixing it with $H_i$.

### Main result

With **two clustered besties, one Baneling, independent survivor movement, and total joint entropy**, the branch differences were:

- $\Delta H_i=-12.02$ nats (95% paired-seed bootstrap CI $[-12.09,-11.95]$): personal MOP strongly favors retreat.
- $\Delta H_G=+12.20$ nats (95% CI $[12.14,12.28]$): collective MOP favors interception.
- The 50% interception threshold is $\lambda_{50}=0.496$ (95% bootstrap CI $[0.493,0.499]$).
- Predicted interception probability is $0.000006$ at $\lambda=0$, $0.522$ at $\lambda=0.5$, and $0.999995$ at $\lambda=1$.

The per-capita group-entropy control moves the crossover to $\lambda_{50}=0.747$. At $\lambda=0.5$, its predicted interception probability is about $0.003$; at $\lambda=1$, it matches the total-entropy endpoint because scaling the entire collective objective also scales the root choice entropy term.

This is the requested distinction: the focal agent loses its own future action paths, while two independently moving teammates retain more joint future path entropy. The collective entropy objective reverses the personal objective as $\lambda$ increases.

## Controls that test why the effect appears

The sweep has 64 paired seeds per cell (1,024 episodes total) and varies three factors while holding the focal/team count and horizon fixed:

1. **Formation:** clustered besties versus besties spread four cells apart.
2. **Threat:** splash Baneling versus a non-splash Zergling.
3. **Survivor dependence:** independent random movement versus a shared random move with matched individual marginals.

With clustered besties and a Baneling, independent movement produces the crossover near $\lambda=0.5$. Sharing the survivors' movement reduces the joint-entropy gain almost to zero and moves the crossover to $\lambda=0.993$. Spreading the besties makes retreat leave both the focal Marine and one bestie alive, so interception does not increase joint entropy; there is no crossover. Replacing the Baneling with a Zergling also produces no crossover. These controls indicate that the effect depends on splash threatening multiple teammates and on their ability to generate independent paths.

The [weight-sweep figure](mop-weight-sweep.png) shows the key conditions. Full 101-point mixture curves and bootstrap intervals are in [mop-mixture.csv](mop-mixture.csv). Raw paired rollout values are in [mop-paired.csv](mop-paired.csv); [analyze_mop.py](analyze_mop.py) reproduces the summaries. [analyze_mechanics.py](analyze_mechanics.py) summarizes the scripted causal check, and [plot_mop.py](plot_mop.py) regenerates the figure.

## Limits

This is a one-step MOP-style choice calculation under a fixed continuation policy, not a full optimal planner or a learned MOP policy. Continuation values are Monte Carlo estimates from 64 paired seeds; the root soft-choice probability is computed analytically from those estimated values. It shows that this specified objective selects sacrifice under the independent, clustered Baneling condition; it does not show that training will discover the behavior. The personal score is the focal agent's action-entropy term. The collective score is joint team action entropy. The controls use the same action marginals and expose how dependence changes joint path space. The 20-step horizon, six-step commitment and random continuation are design parameters for the next robustness study.

## Reproduce

With SMAClite, NumPy, Gymnasium, Pillow and FFmpeg installed:

```bash
python pilot.py
python mop_pilot.py
python analyze_mechanics.py
python analyze_mop.py
python plot_mop.py
```

The run used SMAClite commit `0d6abbea1334011984ae4704a0ef7a33c36057d6`, Python 3.13.9, NumPy 2.5.5 and Gymnasium 1.4.0. SMAClite was installed from its source repository; Rtree 1.4.1 was used in place of its older pinned version for Python 3.13 compatibility.
