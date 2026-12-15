# Room task for individual versus collective MOP

## Why this task

The SMAClite opening was a poor test of the hypothesis. It changed combat exposure, damage, survival and later legal actions all at once. It also used a fixed random continuation policy. Advancing hurt the focal agent's measured path entropy and the team's total measured entropy, so it never created the predicted personal-versus-collective conflict.

The room task makes that conflict explicit and measurable. At a single fork, the focal agent can keep its own refuge and leave two partners trapped, or take a one-way gate action that kills it and releases the partners into rooms with many future paths. There are no survival rewards. The decision follows from the selected path-entropy objective and exact transition model. Varying the collective weight and the partners' future path space reveals whether and when the agent accepts a personal entropy loss for a collective entropy gain.

This is a controlled mechanism test, not evidence that a learned agent independently invents altruism. The gate encodes the costly-helping opportunity; the MOP objective decides how attractive it is.

## Key conceptual distinction

For independent partners,

$$H(\tau_1,\tau_2)=H(\tau_1)+H(\tau_2),$$

where $\tau_i$ is a partner's future action-state path. Consequently, “joint entropy” and the sum of individual entropies make the same prediction in the independent-room condition, apart from an explicit normalization convention. A meaningful test of genuinely joint entropy needs a condition with dependence between partner paths.

The existing linked-room control provides that condition: each partner retains the same marginal set and distribution of paths, but their movements are mechanically coupled. The pair then has one shared path's worth of joint uncertainty instead of two independent paths. Comparing independent and linked rooms tests whether MOP responds to *joint* path space rather than simply adding each survivor's individual entropy.

## Task and factors

The existing implementation uses a three-agent grid, a one-use gate, 20 post-fork moves, and exact finite-horizon entropy planning. The focal agent either retreats to a 3 × 3 refuge or opens the gate and dies. Both partners then survive in rooms of side $n$. The main sweep varies:

1. **Collective weight:** $\lambda\in[0,1]$, from personal MOP to collective MOP.
2. **Partner path space:** room side $n\in\{1,2,3,5\}$, holding the partner count and survival outcome fixed.
3. **Joint dependence:** independent movement versus the linked-movement control.
4. **Group scaling:** total joint entropy versus joint entropy divided by the original team size.

The 2 × 2 and 5 × 5 rooms start with the same local legal moves. Their difference appears in the number of reachable future paths, so this contrast isolates *future* path-space opportunity from immediate action count. Room sizes are an operational manipulation of reachable path space, not a direct entropy reward.

## Primary outcomes

- $P(\text{gate})$ over the full $\lambda$ sweep, from the exact soft-optimal policy.
- $\lambda_{50}$, the collective weight at which gate-taking probability reaches 50%, when it does.
- Personal and group path-entropy change between retreat and gate branches.
- The difference in $P(\text{gate})$ between independent and linked partner movement at matched individual marginals.

Report the full probability curves, not only one threshold. Entropy maximization gives a soft choice, and some gate-taking may occur below $\lambda_{50}$. Survival counts are a descriptive check: they confirm the fixed one-versus-two survival tradeoff but are not part of the MOP objective.

## Existing results and videos

The initial exact sweep is in [README.md](README.md), with probabilities in [sweep.csv](sweep.csv) and path-coupling results in [coupling.csv](coupling.csv). The videos replay sampled policies in 1 × 1, 2 × 2 and 5 × 5 partner rooms:

- [1 × 1 room](room-1x1.mp4)
- [2 × 2 room](room-2x2.mp4)
- [5 × 5 room](room-5x5.mp4)

In the independent-room condition, larger rooms increase the partners' future path entropy while keeping the number of rescued agents fixed. In the linked control, matched individual path opportunities produce less joint entropy. The existing results therefore already test the proposed personal-versus-collective tradeoff more directly than the stock SMAC opening.

## Interpretation and next step

Treat this as a mechanism and implementation validation. A stronger follow-up would replace exact planning with MOP-trained policies, keep the room layout held out across training seeds, and test whether the predicted $\lambda$ and coupling effects persist under partial observability and learning error. Only after the controlled effect is established should the same causal structure be translated into a custom SMAC map. Stock combat scenarios are useful for ecological validation, but they do not guarantee a clean self-sacrifice dilemma.

The main claim supported by this room task is narrow: **under an explicit costly-helping transition, exact MOP planning changes gate-taking as a function of collective weight and partners' reachable joint path space.** It does not by itself establish that real agents, learned policies, or natural collectives will sacrifice themselves.
