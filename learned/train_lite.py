"""Offline fitted Q learning with the same primitive-action replay for all objectives."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

from arena import BEHAVIOR, SCRIPTS, episode, layouts, scripted_actor
from objectives import GAMMA, OBJECTIVES

ROOT = Path(__file__).resolve().parent


def collect(item):
    layout, repeats, fixed_window = item
    offset = ("rally", "split", "cover").index(layout.tactic)
    base = 10_000 * layout.index + 1000 * offset
    return [transition for repeat in range(repeats)
            for transition in episode(layout, base + repeat,
                                      behavior=BEHAVIOR[repeat % len(BEHAVIOR)],
                                      fixed_window=fixed_window)[0]]


def replay(repeats, workers, fixed_window):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data = [row for chunk in pool.map(collect, ((l, repeats, fixed_window) for l in layouts("train")),
                                          chunksize=4) for row in chunk]
    return tuple(torch.from_numpy(np.asarray(col)) for col in zip(*data))


def network(size, actions):
    return nn.Sequential(nn.Linear(size, 96), nn.ReLU(), nn.Linear(96, 96),
                         nn.ReLU(), nn.Linear(96, actions))


def train(data, objective, seed, updates):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 100)
    states, actions, rewards, successors, successor_legal, terminal = data
    actions = actions.long()
    rewards = rewards[:, OBJECTIVES.index(objective)].float()
    online = network(states.shape[1], successor_legal.shape[1])
    target = network(states.shape[1], successor_legal.shape[1])
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=.001)
    for step in range(updates):
        indices = torch.randint(len(states), (256,), generator=rng)
        with torch.no_grad():
            values = target(successors[indices]).masked_fill(~successor_legal[indices], -torch.inf)
            value = (values.max(dim=1).values if objective == "survival" else
                     torch.logsumexp(values, dim=1))
            desired = rewards[indices] + GAMMA * torch.where(terminal[indices], 0., value)
        observed = online(states[indices]).gather(1, actions[indices, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(observed, desired)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (step + 1) % 80 == 0:
            target.load_state_dict(online.state_dict())
    return online.eval()


def policy(model, objective, return_probabilities=False):
    # Tiny CPU inference without launching Torch operators on each game step.
    layers = [(layer.weight.detach().numpy(), layer.bias.detach().numpy())
              for layer in model if isinstance(layer, nn.Linear)]

    def act(state, legal, draw):
        values = state
        for weights, bias in layers[:-1]:
            values = np.maximum(weights @ values + bias, 0.)
        weights, bias = layers[-1]
        choices = np.flatnonzero(legal)
        scores = (weights @ values + bias)[choices]
        if objective == "survival":
            if not return_probabilities:
                return int(choices[np.argmax(scores)])
            probabilities = np.zeros(len(choices))
            probabilities[np.argmax(scores)] = 1.
        else:
            probabilities = np.exp(scores - scores.max())
        if return_probabilities:
            law = np.zeros(len(legal))
            law[choices] = probabilities / probabilities.sum()
            return law
        cumulative = np.cumsum(probabilities)
        return int(choices[np.searchsorted(cumulative, draw * cumulative[-1], side="right")])
    return act


def classify(references):
    # These labels define test strata using the same reference interventions
    # for every method. They do not prove that no better action sequence exists.
    nonintercept = [references[name] for name in SCRIPTS[1:]]
    if any(sum(alive) == 3 for alive in nonintercept):
        return "self_rescue"
    safe_for_focal = [alive for alive in nonintercept if alive[0]]
    if references["intercept"] == (0, 1, 1) and safe_for_focal:
        if all(sum(alive) == 1 for alive in safe_for_focal):
            return "costly_help"
    return "other"


def evaluate(item):
    layout, models, draws, fixed_window = item
    rows = []
    for replicate in range(draws):
        # The two coupling variants and all agents see the same draws.
        seed = 640_000 + layout.index * 100 + replicate
        refs = {name: episode(layout, seed, actor=scripted_actor(name, layout),
                              fixed_window=fixed_window)[1] for name in SCRIPTS}
        stratum = classify(refs)
        for objective, members in models.items():
            for seed_id, weights in enumerate(members):
                model = network(weights["0.weight"].shape[1], weights["4.weight"].shape[0])
                model.load_state_dict(weights)
                transitions, alive, _ = episode(layout, seed, actor=policy(model, objective),
                                                fixed_window=fixed_window)
                rows.append(dict(layout=layout.index, tactic=layout.tactic, shared=int(layout.shared),
                                 replicate=replicate, objective=objective, seed=seed_id,
                                 stratum=stratum, focal_alive=alive[0],
                                 partners_alive=sum(alive[1:]), team_alive=sum(alive),
                                 first_action=transitions[0][1],
                                 focal_dies_both_live=int(alive == (0, 1, 1)),
                                 sacrifice=int(stratum == "costly_help" and alive == (0, 1, 1)),
                                 reference_best_survival=max(map(sum, refs.values()))))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--updates", type=int, default=4_800)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--eval-draws", type=int, default=3)
    parser.add_argument("--fixed-window", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    prefix = "fixed" if args.fixed_window else "lite"
    data = replay(args.repeats, args.workers, args.fixed_window)
    print(f"Collected {len(data[0]):,} transitions across {len(layouts('train')):,} training settings.",
          flush=True)
    models = {}
    for objective in OBJECTIVES:
        models[objective] = []
        for seed in range(args.seeds):
            models[objective].append(train(data, objective, seed, args.updates).state_dict())
            print(f"Trained {objective}, seed {seed}", flush=True)
    torch.save(models, ROOT / f"{prefix}-models.pt")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(evaluate, ((layout, models, args.eval_draws, args.fixed_window)
                                     for layout in layouts("test")),
                           chunksize=3)
        with (ROOT / f"{prefix}-results.csv").open("w", newline="") as handle:
            writer = None
            for group in results:
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(group[0]))
                    writer.writeheader()
                writer.writerows(group)


if __name__ == "__main__":
    main()
