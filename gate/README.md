# Costly helping under personal and collective maximum occupancy

See [DESIGN-v2.md](DESIGN-v2.md) for the motivation, joint-entropy control, primary outcomes and recommended interpretation of this task relative to the SMAClite combat pilot.

In this three-agent grid pilot, an agent gave up its own remaining actions more readily when two survivors could generate more future paths. The number of agents rescued stayed fixed. These are exact predictions of a specified finite-horizon model. The videos are sampled executions of its policies.

## Watch the experiment

Each video shows the same world under personal MOP, a 50:50 mixture and collective MOP. Orange is the focal agent. Green and blue are the partners. An agent disappears when it dies. Lines show the gate mechanism. All panels use seed 1 to hold the initial action-selection draw fixed.

- [One-cell rooms](room-1x1.mp4). The partners survive after rescue but can only wait.
- [Two-by-two rooms](room-2x2.mp4). The mixed policy usually retreats.
- [Five-by-five rooms](room-5x5.mp4). The mixed policy usually opens the gate.
- [Exact probability curves](sacrifice-curves.png). Use these to interpret the single examples in the videos.

## World and objective

At the first decision, the focal agent either steps into a private 3 × 3 refuge or steps onto a gate switch. In the first case it lives and the two trapped partners die. In the second it dies and both partners live. The survivors enter square rooms for the same remaining horizon. Each can wait or take one legal cardinal step. Walls remove blocked actions from the action set. Death is absorbing with one possible action. There is no reward for life, death, opening the gate, winning, or a partner's survival. The causal cost and benefit of the switch are deliberately built into the environment. The choice probability is computed from the objective.

This is a deterministic grid implementation of the action-entropy case of the [maximum occupancy principle](https://pmc.ncbi.nlm.nih.gov/articles/PMC11286966/). Conditional on the full state and joint action the transition entropy is zero. We use unit action-entropy weight, no observation-surprise bonus and no learned transition model. Personal value tracks each agent's own policy entropy. Group value tracks joint policy entropy. The acting agent weights its own value by $1-\lambda$ and the team's by $\lambda$. In the independent-room experiment, surviving partners sample moves independently. Their joint action entropy then adds at each state. Their interests align on how to move inside separate rooms. Only the focal agent faces a social dilemma. The analysis assumes optimal planning and known dynamics.

## Calculation

With $h$ moves remaining, $V_0=0$, natural logarithms and discount $\gamma$, the room recursion is

$$
V_h(s)=\log\sum_{a\in A(s)}\exp\big(\gamma V_{h-1}(s_a)\big).
$$

Here $s_a$ is the cell reached by action $a$. The optimal action probabilities are proportional to the exponentiated continuation values. In particular, uniformly moving at random is generally suboptimal near walls. The focal survivor starts at the midpoint of the right edge of its refuge. Each partner starts at a corner.

Let $A$ be the focal agent's continuation value if it retreats and $B$ the joint continuation value of the two partners if rescued. Let $c=1$ for total joint entropy and $c=1/3$ to divide the joint objective by the original team size. The focal agent's action entropy at the fork carries weight $k=1-\lambda+c\lambda$. Its exact probability of triggering the switch is

$$
P(\text{help})=\frac{1}{1+\exp[-\gamma(c\lambda B-kA)/k]}.
$$

The threshold marks equal probabilities for the two choices. Entropy maximization gives a smooth curve, so some helping is possible below the threshold. With total joint entropy the crossover is $\lambda_{50}=A/B$ when $B\ge A>0$. With per-capita entropy the crossover is $A/[A+c(B-A)]$. A survival-count baseline with the same personal/group mixture and total living count prefers rescue above 0.5 in every room: retreat preserves one life and rescue preserves two. That is an analytical baseline; survival rewards are absent from the MOP runs.

## Results

For 20 post-decision moves and $\gamma=0.95$, the refuge value is 17.24 discounted nats. Results for independent partners:

| Partner room (each) | Joint value after rescue | Crossover, total | Crossover, per capita | Probability of helping at 50:50, total |
|---|---:|---:|---:|---:|
| 1 × 1 | 0.00 | Never reaches 50% | Never reaches 50% | <0.001% |
| 2 × 2 | 28.19 | 0.611 | 0.825 | 4.81% |
| 3 × 3 | 33.79 | 0.510 | 0.757 | 41.98% |
| 5 × 5 | 36.57 | 0.471 | 0.728 | 73.01% |

The [full sweep](sweep.csv) contains 9,696 exact evaluations: four room sizes, four horizons (1, 5, 20 and 50), three discounts (0.8, 0.95 and 0.99), two group scalings and 101 mixture weights. The personal policy has the same helping probability in all rooms for fixed horizon and discount. A one-step horizon cannot distinguish the corners of 2 × 2 and 5 × 5 rooms, because both initially offer the same three legal moves. Room area matters through reachable paths, rather than as a direct input to the objective.

## Control: same individual options, different collective options

In a second environment the two rescued partners have mechanically linked movement: local moves are mirrored on screen, and only matching local moves are legal. Both start at corresponding corners. The joint policy now chooses a single shared move. Each partner can still follow the same repertoire of individual paths, with the same optimal marginal distribution as before. The linked pair generates one path's worth of uncertainty instead of two. Both partners live for exactly as long as in the independent condition.

For 5 × 5 rooms the crossover rises from **0.471 to 0.943** with linking. For 3 × 3 rooms it shifts from **0.510 to no crossover** (fully collective helping probability 42.0%). See [all coupling results](coupling.csv). The control changes legal joint actions and assumes a mechanism for executing the shared move. It shows what joint entropy values when marginal opportunities are fixed.

## Interpretation and limits

The model shows where an intrinsic planner prefers a predetermined, costly helping action. It does not demonstrate the discovery of a sacrifice strategy by learning agents, intention, or human-like altruism. The group objective already values the partners. Its distinctive prediction here is the change in helping with path diversity even at fixed survival, including when the two partners' feasible paths are coupled. A spatially large room can still support few future paths if movement is constrained. Normalization, horizon and available actions all affect the numerical crossover. In the independent-room setup, joint entropy is exactly additive, so a sum of survivor path entropies makes the same predictions there.

## Reproduce

Run from this directory with Python, NumPy, Matplotlib, Pillow, FFmpeg with libx264, and Liberation Sans installed:

```bash
python3 experiment.py
python3 coupling.py
python3 render.py
```

The solver checks the 50% crossovers and the joint-state recursion. The renderer reads [saved trajectories](video-trajectories.json). The videos show independent-room rollouts. Enumerating the model gives exact probabilities without training runs or sampling uncertainty.
