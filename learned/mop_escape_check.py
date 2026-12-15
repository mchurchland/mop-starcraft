"""Check a personal MOP critic against paired full-health simulator rollouts."""

import numpy as np
import torch

from arena import NORTH, SOUTH
from team_entropy import (
    RELATIVE_INPUT_DIM, ROOT, Team, numpy_policy, perceive_relative, rollout,
    test_layouts, write_csv,
)

HORIZON = 120
GAMMA = .995
TURN_STEP = 5
# Saved validation episodes where the focal Marine died at step 11–13.
LAYOUT_IDS = (12, 24, 54)
CHECKPOINT = ROOT / "horizon120-relative-personal" / "weight-000-seed-0.pt"
OUTPUT = ROOT / "mop-escape-check"


def check_branch(team, layout, seed, turn):
    policy = numpy_policy(team)
    step = 0
    turn_available = turn is None

    def intervene(state, legal):
        nonlocal step, turn_available
        probabilities = policy(state, legal)
        if step == TURN_STEP and turn is not None and legal[0, turn]:
            turn_available = True
            probabilities[0] = 0.
            probabilities[0, turn] = 1.
        step += 1
        return probabilities

    trace, alive, _, _ = rollout(layout, seed, intervene, horizon=HORIZON,
                                 time_scale=HORIZON, encoder=perceive_relative)
    states, legal, commands, entropy, _ = trace
    with torch.no_grad():
        values = team.critic(torch.from_numpy(states))[:, 0].numpy()
    dead = np.flatnonzero(legal[:, 0, 0])
    after = TURN_STEP + 1
    # Exclude entropy at the branch step itself. That is a common term at
    # the decision state. Eq. (6), alpha=1 and beta=0, uses gamma times the
    # value of the next state for its action score.
    future = GAMMA ** np.arange(1, HORIZON - TURN_STEP) @ entropy[after:, 0]
    return dict(
        turn_available=int(turn_available),
        focal_action=int(commands[TURN_STEP, 0]),
        focal_alive=int(alive[0]),
        all_alive=int(all(alive)),
        continuation_entropy=float(future),
        critic_raw_score=float(GAMMA * values[after]),
        critic_score=float(0. if legal[after, 0, 0] else GAMMA * values[after]),
        first_dead_step=int(dead[0]) if len(dead) else None,
        raw_value_first_dead=float(values[dead[0]]) if len(dead) else None,
    )


def main():
    torch.set_num_threads(1)
    team = Team(RELATIVE_INPUT_DIM)
    team.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    layouts = test_layouts("validation")
    rows = []
    for i in LAYOUT_IDS:
        seed = 41_000 + i * 100
        for name, turn in (("learned", None), ("north", NORTH), ("south", SOUTH)):
            outcome = check_branch(team, layouts[i], seed, turn)
            rows.append(dict(layout=i, seed=seed, branch=name, branch_step=TURN_STEP, **outcome))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "paired-failure-continuations.csv", rows)


if __name__ == "__main__":
    main()
