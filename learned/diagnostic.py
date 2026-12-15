"""Compare achieved entropy with feasible policies on self rescue layouts."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from arena import HORIZON, SCRIPTS, episode, layouts, script, scripted_actor, simulator
from objectives import entropy, GAMMA
from train_lite import classify, network, policy

ROOT = Path(__file__).resolve().parent
MODELS = None


def laws(layout, name, learned=None):
    def distribution(state, legal, draw):
        if simulator(layout).enemies:
            if learned is not None:
                return learned(state, legal, draw)
            law = np.zeros(len(legal))
            law[script(name, legal, layout, simulator(layout))] = 1.
            return law
        return legal / sum(legal)
    return distribution


def rollout(layout, seed, name, learned=None):
    distribution = laws(layout, name, learned)
    focal_entropy = []

    def actor(state, legal, draw):
        probabilities = distribution(state, legal, draw)
        focal_entropy.append(entropy(probabilities))
        cumulative = np.cumsum(probabilities)
        cumulative[-1] = 1.
        return int(np.searchsorted(cumulative, draw, side="right"))

    transitions, alive, _ = episode(layout, seed, actor=actor)
    rewards = np.asarray([transition[2] for transition in transitions])
    discounts = GAMMA ** np.arange(HORIZON)
    return (sum(alive), float(discounts @ (focal_entropy + rewards[:, 2])),
            float(discounts @ (focal_entropy + rewards[:, 1])))


def evaluate(layout):
    seed = 640_000 + layout.index * 100
    references = {name: episode(layout, seed, actor=scripted_actor(name, layout))[1]
                  for name in SCRIPTS}
    if classify(references) != "self_rescue":
        return []
    scripts = {name: rollout(layout, seed, name)
               for name in SCRIPTS if sum(references[name]) == 3}
    rows = []
    for objective in ("joint", "summed"):
        for training_seed, law in enumerate(MODELS[objective]):
            achieved = rollout(layout, seed, objective, law)
            column = 1 if objective == "joint" else 2
            best = max(score[column] for score in scripts.values() if score[0] == 3)
            rows.append(dict(layout=layout.index, tactic=layout.tactic, shared=int(layout.shared),
                             objective=objective, seed=training_seed, team_alive=achieved[0],
                             policy_entropy=achieved[column], rescue_reference_entropy=best,
                             reference_minus_learned=best-achieved[column]))
    return rows


def main():
    global MODELS
    torch.set_num_threads(1)
    checkpoints = torch.load(ROOT / "lite-models.pt", weights_only=True, map_location="cpu")
    MODELS = {}
    for objective in ("joint", "summed"):
        MODELS[objective] = []
        for weights in checkpoints[objective]:
            model = network(weights["0.weight"].shape[1], weights["4.weight"].shape[0])
            model.load_state_dict(weights)
            MODELS[objective].append(policy(model, objective, return_probabilities=True))
    chosen = [layout for layout in layouts("test") if layout.index % 3 == 0]
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = [row for result in pool.map(evaluate, chosen, chunksize=3) for row in result]
    with (ROOT / "lite-diagnostic.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for mode in ("joint", "summed"):
        for shared in (0, 1):
            selected = [row for row in rows if row["objective"] == mode and row["shared"] == shared]
            deltas = np.array([row["reference_minus_learned"] for row in selected])
            print(mode, shared, len(selected), "mean reference minus learned", round(deltas.mean(), 3),
                  "fraction larger", round(np.mean(deltas > 0), 3))


if __name__ == "__main__":
    main()
