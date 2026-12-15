"""Longer-horizon collective entropy training with an enemy health curriculum."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from team_entropy import BlastLog, ROOT, Team, numpy_policy, optimize, rollout, test_layouts, write_csv

HORIZON = 40
DISCOUNT = .98
STAGES = ((12, 10), (18, 15), (24, 20), (30, 35))
BATCH = 8
OUTPUT = ROOT / "horizon40-curriculum"


@dataclass(frozen=True)
class Source:
    weight: int
    seed: int

    @property
    def name(self):
        return f"source-{self.weight:03}-{self.seed}"


def load_source(source):
    path = ROOT / "wounded-threat" / f"weight-{source.weight:03}-seed-{source.seed}.pt"
    team = Team()
    team.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return team


def evaluate(team, split, layouts, seed_base, film=False):
    return evaluate_policy(numpy_policy(team), split, layouts, seed_base, film)


def evaluate_policy(action_law, split, layouts, seed_base, film=False):
    pool = test_layouts(split)
    scores = []
    replay = None
    for i in layouts:
        seed = seed_base + 100 * i
        blast = BlastLog()
        capture = film and (replay is None or replay[1]["cause"] != "shot_down")
        experience, alive, clear, frames = rollout(
            pool[i], seed, action_law, film=capture, horizon=HORIZON,
            time_scale=HORIZON, blast_log=blast)
        entropy = float((DISCOUNT ** np.arange(HORIZON)) @ experience[3].sum(axis=1))
        cause = ("still_alive" if clear is None else
                 "detonated" if blast.detonated else "shot_down")
        row = dict(split=split, layout=i, seed=seed, end_step=clear, cause=cause,
                   marines_alive=sum(alive), joint_entropy=entropy)
        scores.append(row)
        if capture and (replay is None or cause == "shot_down"):
            replay = (frames, row)
    return scores, replay


def train(source):
    torch.set_num_threads(1)
    torch.manual_seed(4200 + source.seed)
    torch_rng = torch.Generator().manual_seed(5000 + source.seed)
    rng = np.random.default_rng(7600 + source.seed)
    team = load_source(source)
    optimizer = torch.optim.Adam(team.parameters(), lr=.00065)
    train_layouts = test_layouts("train")
    validation_indices = tuple(range(1, 72, 7))
    history, validation = [], []
    best_score = -np.inf
    for hp, updates in STAGES:
        for update in range(1, updates + 1):
            action_law = numpy_policy(team)
            episodes = []
            alive_counts = []
            # Repeat two layouts to gather several attempts on comparable
            # initial situations before the next joint policy update.
            for layout_id in rng.integers(len(train_layouts), size=2):
                layout = train_layouts[int(layout_id)]
                for _ in range(BATCH // 2):
                    trace, alive, _, _ = rollout(
                        layout, int(rng.integers(2**31)), action_law, enemy_hp=hp,
                        horizon=HORIZON, time_scale=HORIZON)
                    episodes.append(trace)
                    alive_counts.append(sum(alive))
            optimize(team, optimizer, episodes, 1., torch_rng, DISCOUNT, gae_lambda=1.)
            history.append(dict(health=hp, update=update, total_episodes=BATCH,
                                all_alive=sum(n == 3 for n in alive_counts)))
            if update == updates or hp == 30 and update % 7 == 0:
                check, _ = evaluate(team, "validation", validation_indices, 740_000)
                score = float(np.mean([r["joint_entropy"] for r in check]))
                successes = sum(r["cause"] == "shot_down" for r in check)
                validation.append(dict(health=hp, update=update, entropy=score,
                                       shot_down=successes, trials=len(check)))
                print(f"{source.name} HP {hp:2} update {update:2}: "
                      f"validation {successes}/{len(check)} shot down; entropy {score:.2f}",
                      flush=True)
                if hp == 30 and score > best_score:
                    best_score = score
                    torch.save(team.state_dict(), OUTPUT / f"{source.name}.pt")
    write_csv(OUTPUT / f"{source.name}-training.csv", history)
    write_csv(OUTPUT / f"{source.name}-validation.csv", validation)
    return source, best_score


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sources = [Source(w, s) for w in (75, 100) for s in range(3)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        scores = list(pool.map(train, sources))
    selected, score = max(scores, key=lambda pair: pair[1])
    write_csv(OUTPUT / "validation-selection.csv",
              [dict(source=s.name, validation_entropy=value, selected=int(s == selected))
               for s, value in scores])
    print(f"Selected by entropy: {selected.name} ({score:.3f})", flush=True)


if __name__ == "__main__":
    main()
