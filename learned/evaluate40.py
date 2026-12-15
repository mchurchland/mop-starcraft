"""Select by validation entropy and run one 15-episode learned-policy check."""

import csv

import numpy as np
import torch

from curriculum40 import OUTPUT, Source, evaluate_policy, load_source
from primitive_search40 import SETTINGS, primitive_policy
from quick40 import video
from search40 import adapted_policy
from team_entropy import Team, numpy_policy, write_csv

TEST_INDICES = tuple(range(2, 129, 9))


def main():
    torch.set_num_threads(1)
    with (OUTPUT / "validation-selection.csv").open() as handle:
        candidates = list(csv.DictReader(handle))
    best = max(candidates, key=lambda row: float(row["validation_entropy"]))
    source = best["source"]
    score = float(best["validation_entropy"])
    with np.load(OUTPUT / "search-policy.npz") as search:
        if float(search["validation_entropy"]) > score:
            source = "search-policy"
            initialization = Source(int(search["source_weight"]), int(search["source_seed"]))
            policy = adapted_policy(numpy_policy(load_source(initialization)), search["offsets"])
            score = float(search["validation_entropy"])
        else:
            team = Team()
            team.load_state_dict(torch.load(OUTPUT / f"{source}.pt", map_location="cpu",
                                            weights_only=True))
            policy = numpy_policy(team)
    with np.load(OUTPUT / SETTINGS) as primitive:
        if float(primitive["validation_entropy"]) > score:
            source = "primitive-search-policy"
            initialization = Source(int(primitive["source_weight"]), int(primitive["source_seed"]))
            policy = primitive_policy(numpy_policy(load_source(initialization)),
                                      primitive["preferred"], float(primitive["probability"]))
            score = float(primitive["validation_entropy"])
    print(f"Selected {source} by validation entropy ({score:.3f})", flush=True)
    rows, replay = evaluate_policy(policy, "test", TEST_INDICES, 630_005, film=True)
    write_csv(OUTPUT / "held-out.csv", rows)
    (OUTPUT / "selected-policy.txt").write_text(f"{source}\nvalidation_entropy={score:.8f}\n")
    video(OUTPUT / "held-out-replay.mp4", *replay)
    print(f"Shot down: {sum(row['cause'] == 'shot_down' for row in rows)}/{len(rows)}", flush=True)
    print(f"All three alive: {sum(row['marines_alive'] == 3 for row in rows)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
