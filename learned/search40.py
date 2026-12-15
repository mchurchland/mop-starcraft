"""Population search over combat policy logits, scored only by action entropy."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from arena import N_ACTIONS, SHOOT
from curriculum40 import DISCOUNT, HORIZON, OUTPUT, Source, load_source
from team_entropy import BlastLog, N_AGENTS, numpy_policy, rollout, test_layouts, write_csv

SHAPE = (N_AGENTS, 2, N_ACTIONS - 1)
THREAT_ALIVE_FEATURE = 1 + 6 * N_AGENTS
DISCOUNTS = DISCOUNT ** np.arange(HORIZON)
GENERATIONS = 8
POPULATION = 36


def adapted_policy(base, offsets):
    def law(state, legal):
        probabilities = base(state, legal)
        if not state[THREAT_ALIVE_FEATURE]:
            return probabilities
        # Apply learned preferences for each legal primitive command in
        # contexts with and without an ally able to target the Baneling.
        # The optimizer searches all six commands with equal initial variance.
        can_target = legal[:, SHOOT]
        contexts = (can_target.sum() - can_target) > 0
        preferences = offsets[np.arange(N_AGENTS), contexts.astype(int)]
        logits = np.log(np.maximum(probabilities, 1e-30))
        logits[:, 1:] += preferences
        logits = np.where(legal, logits, -np.inf)
        mass = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return mass / mass.sum(axis=-1, keepdims=True)
    return law


def grade(item):
    source, offsets, split, trials = item
    base = numpy_policy(load_source(source))
    policy = adapted_policy(base, offsets)
    layouts = test_layouts(split)
    entropy = []
    shot_down = 0
    for index, seed in trials:
        blast = BlastLog()
        trace, _, clear, _ = rollout(layouts[index], seed, policy, horizon=HORIZON,
                                      time_scale=HORIZON, blast_log=blast)
        entropy.append(float(DISCOUNTS @ trace[3].sum(axis=1)))
        shot_down += clear is not None and not blast.detonated
    return float(np.mean(entropy)), shot_down


def main():
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source = Source(100, 1)
    rng = np.random.default_rng(581)
    mean = np.zeros(SHAPE)
    deviation = np.full(SHAPE, 2.)
    validation = [(i, 740_000 + 100 * i) for i in range(1, 72, 7)]
    best = (-np.inf, None)
    history = []
    champion = np.zeros(SHAPE)
    with ProcessPoolExecutor(max_workers=8) as pool:
        for generation in range(1, GENERATIONS + 1):
            population = [mean, champion]
            population += [mean + deviation * rng.normal(size=SHAPE)
                           for _ in range(POPULATION - len(population))]
            trials = [(int(i), int(rng.integers(2**31)))
                      for i in rng.integers(len(test_layouts("train")), size=8)]
            training_scores = list(pool.map(
                grade, [(source, p, "train", trials) for p in population]))
            ranking = sorted(range(POPULATION), key=lambda i: training_scores[i][0], reverse=True)
            elites = np.stack([population[i] for i in ranking[:7]])
            mean = .3 * mean + .7 * elites.mean(axis=0)
            deviation = np.maximum(.45, .25 * deviation + .75 * elites.std(axis=0))
            finalists = [population[i] for i in ranking[:4]] + [mean, champion]
            scores = list(pool.map(grade, [(source, p, "validation", validation) for p in finalists]))
            index = max(range(len(scores)), key=lambda i: scores[i][0])
            winner_score, kills = scores[index]
            champion = finalists[index]
            history.append(dict(generation=generation, validation_entropy=winner_score,
                                validation_shot_down=kills, validation_episodes=len(validation)))
            if winner_score > best[0]:
                best = (winner_score, champion.copy())
                np.savez(OUTPUT / "search-policy.npz", offsets=champion,
                         source_weight=source.weight, source_seed=source.seed,
                         validation_entropy=winner_score)
            print(f"Search generation {generation}: entropy {winner_score:.2f}, "
                  f"shot down {kills}/{len(validation)}", flush=True)
    write_csv(OUTPUT / "search-history.csv", history)


if __name__ == "__main__":
    main()
