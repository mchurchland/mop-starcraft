"""Search a small stochastic combat policy space using only collective entropy."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import numpy as np
import torch

from arena import SHOOT
from curriculum40 import DISCOUNT, HORIZON, OUTPUT, Source, load_source
from search40 import THREAT_ALIVE_FEATURE
from team_entropy import BlastLog, numpy_policy, rollout, test_layouts, write_csv

SETTINGS = "primitive-search-policy.npz"
DISCOUNTS = DISCOUNT ** np.arange(HORIZON)
SOURCE = Source(100, 1)


@lru_cache(None)
def continuation():
    return numpy_policy(load_source(SOURCE))


@lru_cache(None)
def scenarios(split):
    return test_layouts(split)


def primitive_policy(base, preferred, probability):
    def policy(state, legal):
        if not state[THREAT_ALIVE_FEATURE]:
            return base(state, legal)
        can_target = legal[:, SHOOT]
        # The front policy sees whether its teammates can target. The rear
        # policy sees whether that Marine can target. All preferences below
        # are parameters learned by the entropy ranking.
        contexts = [int(can_target[1:].any()), 2 + int(can_target[1]), 2 + int(can_target[2])]
        commands = preferred[contexts]
        uniform = legal / legal.sum(axis=1, keepdims=True)
        for agent in range(len(commands)):
            if legal[agent, commands[agent]]:
                uniform[agent] *= 1 - probability
                uniform[agent, commands[agent]] += probability
        return uniform
    return policy


def grade(task):
    commands, probability, split, trials = task
    policy = primitive_policy(continuation(), np.asarray(commands), probability)
    entropy, kills = [], 0
    for index, seed in trials:
        blast = BlastLog()
        trace, _, clear, _ = rollout(scenarios(split)[index], seed, policy,
                                      horizon=HORIZON, time_scale=HORIZON, blast_log=blast)
        entropy.append(float(DISCOUNTS @ trace[3].sum(axis=1)))
        kills += clear is not None and not blast.detonated
    return float(np.mean(entropy)), kills


def screened(executor, candidates, split, trials, keep):
    grades = executor.map(grade, [(c, p, split, trials) for c, p in candidates], chunksize=4)
    ranking = sorted(zip(candidates, grades), key=lambda item: item[1][0], reverse=True)
    return ranking[:keep]


def main():
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5254)
    trials = [(int(i), int(rng.integers(2**31)))
              for i in rng.choice(len(scenarios("train")), 14, replace=False)]
    candidates = [(c, .98) for c in product(range(1, 7), range(1, 7), range(1, 6), range(1, 7))]
    validation = [(i, 740_000 + 100 * i) for i in range(1, 72, 7)]
    with ProcessPoolExecutor(max_workers=15) as pool:
        first = screened(pool, candidates, "train", trials[:2], keep=90)
        print(f"Screened {len(candidates)} action preference sets", flush=True)
        second = screened(pool, [candidate for candidate, _ in first], "train", trials[2:], keep=16)
        print(f"Shortlisted {len(second)} preferences by full-health training entropy", flush=True)
        finalists = [(commands, p) for (commands, _), _ in second for p in (.8, .9, .95, .98, 1.)]
        ranked = screened(pool, finalists, "validation", validation, keep=len(finalists))
    rows = [dict(front_without_support=c[0], front_with_support=c[1], rear_target_unavailable=c[2],
                 rear_target_available=c[3], preference_probability=p,
                 validation_entropy=h, validation_shot_down=k)
            for (c, p), (h, k) in ranked]
    write_csv(OUTPUT / "primitive-search-validation.csv", rows)
    (commands, probability), (entropy, shots) = ranked[0]
    np.savez(OUTPUT / SETTINGS, preferred=commands, probability=probability,
             source_weight=SOURCE.weight, source_seed=SOURCE.seed, validation_entropy=entropy)
    print(f"Best validation entropy {entropy:.2f}; shot down {shots}/{len(validation)}", flush=True)


if __name__ == "__main__":
    main()
