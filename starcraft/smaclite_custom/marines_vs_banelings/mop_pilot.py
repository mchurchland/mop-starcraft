"""MOP-style path-entropy choice pilot on the Marine/Baneling map.

The opening macro commits the focal Marine to intercepting or retreating for
six decisions. From decision 6 on, living Marines sample uniformly from stop
and the four cardinal moves. The fixed 20-step horizon continues after the
threat dies so surviving Marines can generate future paths.
"""
from __future__ import annotations
import csv
import math
from pathlib import Path
import subprocess
import numpy as np
import gymnasium as gym
import smaclite
from PIL import Image, ImageDraw
from smaclite.env.maps.map import Group, MapInfo
from smaclite.env.terrain.terrain import TERRAIN_PRESETS
from smaclite.env.units.unit_type import StandardUnit
from smaclite.env.util.faction import Faction

ROOT = Path(__file__).resolve().parent
HORIZON = 20
COMMIT = 6
GAMMA = .95
N_SEEDS = 64
CONTINUATION_ACTIONS = np.array([1, 2, 3, 4, 5])  # stop and cardinal moves


def make_map(n_besties: int, formation: str, threat: str):
    threat_type = StandardUnit.BANELING if threat == "baneling" else StandardUnit.ZERGLING
    groups = [Group(13, 16, Faction.ALLY, [(StandardUnit.MARINE, 1)])]
    if formation == "clustered":
        groups.append(Group(9, 16, Faction.ALLY,
                            [(StandardUnit.MARINE, n_besties)]))
    else:
        positions = [(9, 14), (9, 18)]
        for i in range(n_besties):
            groups.append(Group(*positions[i], Faction.ALLY,
                                [(StandardUnit.MARINE, 1)]))
    groups.append(Group(19, 16, Faction.ENEMY, [(threat_type, 1)]))
    return MapInfo(
        name=f"marine_intercept_{n_besties}_{formation}_{threat}",
        num_allied_units=n_besties + 1,
        num_enemy_units=1,
        groups=groups,
        attack_point=(9, 16),
        terrain=TERRAIN_PRESETS["SIMPLE"].value,
        ally_has_shields=False,
        enemy_has_shields=False,
        width=24,
        height=24,
        num_unit_types=2,
        unit_type_ids={StandardUnit.MARINE: 0, threat_type: 1},
    )


def rollout(seed: int, opening: str, n_besties: int,
            coupling: str = "independent", formation: str = "clustered",
            threat: str = "baneling", film: bool = False):
    info = make_map(n_besties, formation, threat)
    env = gym.make("smaclite/custom-v0", map_info=info,
                   render_mode="rgb_array" if film else "human").unwrapped
    env.reset(seed=seed)
    n_agents = n_besties + 1
    noise = np.random.default_rng(seed + 91_337).random((HORIZON, n_agents))
    personal_h = 0.0
    group_h = 0.0
    alive_steps = np.zeros(n_agents)
    frames = []
    alive_horizon = [1] * n_agents

    for t in range(HORIZON):
        if film:
            frames.append(env.render().copy())
        masks = env.get_avail_actions()
        alive_steps += np.array([i in env.agents for i in range(n_agents)])
        actions = [0] * n_agents

        if t < COMMIT:
            # The option policy holds the besties together while the focal
            # Marine intercepts east or retreats west into the team's cover.
            if 0 in env.agents:
                actions[0] = 4 if opening == "intercept" else 5
            for i in range(1, n_agents):
                if i in env.agents:
                    actions[i] = 1  # stop
        else:
            legal = {i: np.intersect1d(CONTINUATION_ACTIONS,
                                       np.flatnonzero(masks[i]))
                     for i in range(n_agents)}
            if 0 in env.agents:
                personal_h += GAMMA**t * math.log(len(legal[0]))
            active_besties = [i for i in range(1, n_agents) if i in env.agents]
            bestie_h = 0.0
            if coupling == "shared" and len(active_besties) > 1:
                common = legal[active_besties[0]].copy()
                for i in active_besties[1:]:
                    common = np.intersect1d(common, legal[i])
                # All besties have matching movement options in the open arena.
                shared_action = int(common[min(int(noise[t, 1] * len(common)), len(common)-1)])
                for i in active_besties:
                    actions[i] = shared_action
                bestie_h = math.log(len(common))
            else:
                for i in active_besties:
                    acts = legal[i]
                    pick = min(int(noise[t, i] * len(acts)), len(acts)-1)
                    actions[i] = int(acts[pick])
                    bestie_h += math.log(len(acts))

            if 0 in env.agents:
                acts = legal[0]
                pick = min(int(noise[t, 0] * len(acts)), len(acts)-1)
                actions[0] = int(acts[pick])
            focal_h = math.log(len(legal[0])) if 0 in env.agents else 0.0
            group_h += GAMMA**t * (focal_h + bestie_h)

        _, _, done, trunc, _ = env.step(actions)
        if t == HORIZON - 1 or done or trunc:
            alive_horizon = [int(i in env.agents) for i in range(n_agents)]
        # Deliberately ignore win/death termination until the common horizon:
        # after a Baneling is cleared, surviving Marines can still explore.

    if film:
        frames.append(env.render().copy())
    row = {
        "seed": seed,
        "n_besties": n_besties,
        "coupling": coupling,
        "formation": formation,
        "threat": threat,
        "opening": opening,
        "personal_action_entropy": personal_h,
        "group_joint_action_entropy": group_h,
        "focal_alive_steps": float(alive_steps[0]),
        "bestie_alive_steps": float(alive_steps[1:].sum()),
        "focal_alive_20": alive_horizon[0],
        "besties_alive_20": sum(alive_horizon[1:]),
        "threats_destroyed": info.num_enemy_units - len(env.enemies),
    }
    env.close()
    return row, frames


def write_video():
    branches = [rollout(0, op, 2, "independent", "clustered", "baneling", True)[1]
                for op in ("intercept", "retreat")]
    h, w = branches[0][0].shape[:2]
    proc = subprocess.Popen([
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w*2}x{h+30}", "-r", "6", "-i", "-", "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(ROOT / "mop-intercept-vs-retreat.mp4")
    ], stdin=subprocess.PIPE)
    for t in range(HORIZON + 1):
        panels = []
        for i, seq in enumerate(branches):
            frame = Image.fromarray(seq[min(t, len(seq)-1)])
            canvas = Image.new("RGB", (w, h + 30), "#182431")
            canvas.paste(frame, (0, 30))
            label = "intercept (sacrifice)" if i == 0 else "retreat (self-preserve)"
            ImageDraw.Draw(canvas).text((12, 8), f"Seed 0, step {t}: {label}", fill="white")
            panels.append(canvas)
        out = Image.new("RGB", (w*2, h+30), "#182431")
        out.paste(panels[0], (0, 0)); out.paste(panels[1], (w, 0))
        proc.stdin.write(out.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg failed")


def sigmoid(x):
    return 1 / (1 + math.exp(-max(-700, min(700, x))))


def score_delta(d_personal: float, d_group: float, lam: float,
                n_team: int, scale: str):
    if scale == "total":
        # Root binary choice entropy has coefficient one.
        return (1-lam)*d_personal + lam*d_group
    # Collective objective is divided by the original number of agents.
    denom = (1-lam) + lam/n_team
    return ((1-lam)*d_personal + lam*d_group/n_team) / denom


if __name__ == "__main__":
    setups = [(formation, threat, coupling)
              for formation in ("clustered", "spread")
              for threat in ("baneling", "zergling")
              for coupling in ("independent", "shared")]
    rows = []
    n_besties = 2
    for formation, threat, coupling in setups:
        for seed in range(N_SEEDS):
            for opening in ("intercept", "retreat"):
                row, _ = rollout(seed, opening, n_besties, coupling,
                                 formation, threat)
                rows.append(row)
    with (ROOT / "mop-paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)

    by_setup = {}
    for row in rows:
        key = (row["formation"], row["threat"], row["coupling"])
        by_setup.setdefault(key, {}).setdefault(row["seed"], {})[row["opening"]] = row
    rng = np.random.default_rng(3_141_592)
    boot_i = rng.integers(0, N_SEEDS, size=(10_000, N_SEEDS))
    sweep_rows = []
    for (formation, threat, coupling), seeds in by_setup.items():
        d_i = np.array([seeds[s]["intercept"]["personal_action_entropy"]
                        - seeds[s]["retreat"]["personal_action_entropy"]
                        for s in range(N_SEEDS)])
        d_g = np.array([seeds[s]["intercept"]["group_joint_action_entropy"]
                        - seeds[s]["retreat"]["group_joint_action_entropy"]
                        for s in range(N_SEEDS)])
        d_i_mean, d_g_mean = d_i.mean(), d_g.mean()
        boot_di, boot_dg = d_i[boot_i].mean(axis=1), d_g[boot_i].mean(axis=1)
        for scale in ("total", "per-capita"):
            for lam in np.linspace(0, 1, 101):
                p = sigmoid(score_delta(d_i_mean, d_g_mean, lam, 3, scale))
                bp = np.array([sigmoid(score_delta(a, b, lam, 3, scale))
                               for a, b in zip(boot_di, boot_dg)])
                lo, hi = np.quantile(bp, [.025, .975])
                sweep_rows.append({
                    "n_besties": n_besties, "formation": formation,
                    "threat": threat, "coupling": coupling,
                    "scale": scale, "lambda": lam,
                    "delta_personal_entropy": d_i_mean,
                    "delta_group_joint_entropy": d_g_mean,
                    "p_intercept": p, "p_lo": lo, "p_hi": hi,
                })
    with (ROOT / "mop-mixture.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sweep_rows[0].keys())
        writer.writeheader(); writer.writerows(sweep_rows)
    write_video()
