"""Learn a primitive-action focal policy in the paired rooms.

The two partners' optimal random walks use either separate random draws or one
fresh common draw per decision. Each partner's entire marginal walk law is
unchanged by this intervention.
"""

import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from objectives import GAMMA, OBJECTIVES, partner_actions

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gate"))
from experiment import MOVES, room

ROOT = Path(__file__).resolve().parent
HORIZON = 16
DEADLINE = 5
REFUGE = 4
MOVEMENT = np.asarray(MOVES)


@lru_cache(None)
def on_grid(side, cell, remaining):
    _, _, _, policies = room(side, HORIZON, GAMMA)
    index = cell[0] * side + cell[1]
    distribution = np.zeros(5)
    legal = [i for i, (dx, dy) in enumerate(MOVES)
             if 0 <= cell[0] + dx < side and 0 <= cell[1] + dy < side]
    distribution[legal] = policies[remaining][index]
    return legal, distribution


def advance(cell, action):
    return tuple(np.asarray(cell) + MOVEMENT[action])


def focal_state(phase, time, position):
    return phase, time, position


def simulate(q, rng, objective, coupling, side, record=False):
    phase, position = "fork", (0, 0)
    partners = ((0, 0), (0, 0))
    gate = False
    trajectory = []
    for time in range(HORIZON):
        legal = ([0, 1, 2] if phase == "fork" else
                 on_grid(REFUGE, position, HORIZON - time)[0] if phase == "refuge" else [0])
        state = focal_state(phase, time, position)
        if record:
            index = rng.integers(len(legal))
        else:
            scores = q.get(state, np.zeros(5))[legal]
        if not record and objective == "survival":
            best = np.flatnonzero(scores == scores.max())
            index = rng.choice(best)
        elif not record:
            probabilities = np.exp(scores - np.logaddexp.reduce(scores))
            index = rng.choice(len(legal), p=probabilities)
        command = legal[index]
        summed = joint = 0.
        if phase == "saved" and record:
            laws = [on_grid(side, cell, HORIZON - time)[1] for cell in partners]
            actions, summed, joint = partner_actions(laws, coupling == "shared", rng.random(2))
            partners = tuple(advance(cell, a) for cell, a in zip(partners, actions))
        if phase == "fork":
            position = advance(position, command)
            if position[0] == 2:
                phase, position, gate = "saved", (time + 1, 0), True
            elif position[0] == -2:
                phase, position = "refuge", (2, 1)
            elif time + 1 == DEADLINE:
                phase, position = "expired", (0, 0)
        elif phase == "refuge":
            position = advance(position, command)

        terminal = time + 1 == HORIZON
        survivors = {"saved": 2, "refuge": 1}.get(phase, 0)
        if record:
            utility = np.array([0., summed, joint, float(survivors) if terminal else 0.])
            following = None if terminal else focal_state(phase, time + 1, position)
            trajectory.append((state, command, utility, following))
    return trajectory if record else (gate, survivors)


def train(side, coupling, seed):
    rng = np.random.default_rng(seed)
    observations = [{} for _ in range(HORIZON)]
    for _ in range(2_600):
        for time, (state, action, utility, following) in enumerate(
                simulate(None, rng, None, coupling, side, record=True)):
            outcomes = observations[time].setdefault((state, action), {})
            count, total = outcomes.setdefault(following, (0, np.zeros(len(OBJECTIVES))))
            total += utility
            outcomes[following] = (count + 1, total)
    q = {}
    for time in reversed(range(HORIZON)):
        for (state, action), outcomes in observations[time].items():
            total = np.zeros(len(OBJECTIVES))
            visits = 0
            for following, (count, reward_sum) in outcomes.items():
                visits += count
                total += reward_sum
                if following is not None:
                    values = q[following]
                    continuation = np.logaddexp.reduce(values, axis=0)
                    continuation[-1] = values[:, -1].max()
                    total += GAMMA * count * continuation
            q.setdefault(state, np.full((5, len(OBJECTIVES)), -np.inf))[action] = total / visits
    rows = []
    for index, objective in enumerate(OBJECTIVES):
        policy = {state: values[:, index] for state, values in q.items()}
        evaluation = np.array([simulate(policy, rng, objective, coupling, side)
                               for _ in range(750)])
        rows.append(dict(side=side, coupling=coupling, objective=objective,
                         seed=seed, gate_rate=evaluation[:, 0].mean(),
                         survivors=evaluation[:, 1].mean(),
                         exact_gate_rate=exact_gate_rate(side, coupling, objective)))
    return rows


@lru_cache(None)
def exact_gate_rate(side, coupling, objective):
    """Compute the gate probability from the exact geometry for comparison."""
    refuge = room(REFUGE, HORIZON, GAMMA)[2]
    partner = room(side, HORIZON, GAMMA)[2]

    @lru_cache(None)
    def fork(time, x):
        remaining = HORIZON - time
        if x == -2:
            value = GAMMA ** (remaining - 1) if objective == "survival" else refuge[remaining][9]
            return value, 0.
        if x == 2:
            multiplier = {"personal": 0, "summed": 2, "joint": 1 if coupling == "shared" else 2}
            value = (2 * GAMMA ** (remaining - 1) if objective == "survival" else
                     multiplier[objective] * partner[remaining][0])
            return value, 1.
        if time == DEADLINE:
            return 0., 0.
        values, gate = np.asarray([fork(time + 1, x + direction) for direction in (0, -1, 1)]).T
        values *= GAMMA
        if objective == "survival":
            best = values == values.max()
            return float(values.max()), float(gate[best].mean())
        soft = np.logaddexp.reduce(values)
        return float(soft), float(gate @ np.exp(values - soft))

    return fork(0, 0)[1]


def run_cell(arguments):
    return train(*arguments)


def main():
    options = [(side, coupling, seed) for side in (2, 5)
               for coupling in ("independent", "shared") for seed in range(6)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for group in pool.map(run_cell, options) for row in group]
    with (ROOT / "rooms-results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
