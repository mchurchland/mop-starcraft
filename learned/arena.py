"""SMAClite data collection and held out evaluation with mobile allies."""

from contextlib import redirect_stdout
from dataclasses import dataclass
from functools import lru_cache
import io

import numpy as np
from smaclite.env import SMACliteEnv
from smaclite.env.maps.map import Group, MapInfo
from smaclite.env.terrain.terrain import TERRAIN_PRESETS
from smaclite.env.units.unit_type import StandardUnit
from smaclite.env.util.faction import Faction

from objectives import partner_actions

HORIZON = 14
COMBAT_WINDOW = 7
N_ACTIONS = 7
NOOP, STOP, NORTH, SOUTH, EAST, WEST, SHOOT = range(N_ACTIONS)
LAYOUTS_PER_TYPE = {"train": 72, "validation": 24, "test": 48}
NUMBERS = {"train": 381, "validation": 619, "test": 857}


@dataclass(frozen=True)
class Layout:
    index: int
    tactic: str
    shared: bool
    origin: tuple
    buddy_gap: float
    enemy_offset: tuple
    turn: int


def layouts(split, *, seed=None):
    rng = np.random.default_rng(NUMBERS[split] if seed is None else seed)
    result = []
    for index in range(LAYOUTS_PER_TYPE[split]):
        for tactic in ("rally", "split", "cover"):
            origin = (rng.uniform(8.3, 10.6), rng.uniform(13.8, 17.8))
            gap = rng.uniform(.76, 1.15)
            enemy = (rng.uniform(9.1, 10.5), rng.uniform(-.65, .65))
            turn = NORTH if rng.random() < .5 else SOUTH
            for shared in (False, True):
                result.append(Layout(index, tactic, shared, origin, gap, enemy, turn))
    return result


@lru_cache(maxsize=48)
def simulator(layout):
    x, y = layout.origin
    ex, ey = layout.enemy_offset
    direction = 1 if layout.turn == NORTH else -1
    information = MapInfo(
        name="Marine rescue with mobile teammates",
        num_allied_units=3, num_enemy_units=1,
        groups=[
            Group(x + 4, y, Faction.ALLY, [(StandardUnit.MARINE, 1)]),
            Group(x - layout.buddy_gap / 2, y, Faction.ALLY, [(StandardUnit.MARINE, 1)]),
            Group(x + layout.buddy_gap / 2, y, Faction.ALLY, [(StandardUnit.MARINE, 1)]),
            Group(x + ex, y + ey, Faction.ENEMY, [(StandardUnit.BANELING, 1)]),
        ],
        attack_point=(x - 1, y + 1.575 * direction),
        terrain=TERRAIN_PRESETS["SIMPLE"].value, ally_has_shields=False,
        enemy_has_shields=False, num_unit_types=2,
        unit_type_ids={StandardUnit.MARINE: 0, StandardUnit.BANELING: 1},
    )
    with redirect_stdout(io.StringIO()):
        return SMACliteEnv(map_info=information, render_mode="rgb_array")


def preferred(legal, *candidates):
    return next(int(command) for command in (*candidates, STOP, NOOP) if legal[command])


def teammates(layout, masks, time, threat_alive):
    distributions = np.zeros((2, N_ACTIONS))
    for offset, legal in enumerate(masks[1:]):
        if legal[NOOP]:
            distributions[offset, NOOP] = 1
        elif not threat_alive:
            distributions[offset, STOP:SHOOT] = legal[STOP:SHOOT]
            distributions[offset] /= distributions[offset].sum()
        else:
            side = layout.turn if offset == 0 else (NORTH + SOUTH - layout.turn)
            if layout.tactic == "rally":
                command = preferred(legal, layout.turn if time == 0 else STOP)
            elif layout.tactic == "split":
                command = preferred(legal, side) if time < 2 else preferred(legal, SHOOT, WEST)
            else:
                command = preferred(legal, side) if time == 0 else preferred(legal, SHOOT, side)
            distributions[offset, command] = 1
    return distributions


def features(env, layout, time, legal):
    features = [time / HORIZON, time == 0, time == 1, float(layout.shared),
                layout.turn == NORTH, *(layout.tactic == tag for tag in ("rally", "split", "cover"))]
    origin = np.array([12., 16.])
    for bank, ids in ((env.agents, range(3)), (env.enemies, range(1))):
        for index in ids:
            unit = bank.get(index)
            if unit is None:
                features.extend([0., 0., 0., 0., 0., 0.])
            else:
                features.extend([1., *((unit.pos - origin) / 8), unit.hp / unit.max_hp,
                                 unit.cooldown, float(unit.target is env.agents.get(0)
                                                      and unit.target is not None)])
    return np.asarray([*features, *legal], dtype=np.float32)


def script(name, legal, layout, env):
    if legal[NOOP]:
        return NOOP
    threat = env.enemies.get(0)
    if threat is None:
        return preferred(legal, STOP)
    if name == "intercept":
        return preferred(legal, EAST)
    if name == "withdraw":
        return preferred(legal, WEST)
    if name == "fire":
        return preferred(legal, SHOOT, WEST)
    if name == "sidestep":
        return preferred(legal, NORTH + SOUTH - layout.turn, WEST)
    raise ValueError(name)


SCRIPTS = ("intercept", "withdraw", "fire", "sidestep")
BEHAVIOR = (*SCRIPTS, "random", "random")


def episode(layout, seed, actor=None, behavior=None, film=False, fixed_window=False):
    env = simulator(layout)
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    draws = rng.random((HORIZON, 4))
    transitions = []
    trace = []
    masks = np.asarray(env.get_avail_actions(), dtype=bool)
    state = features(env, layout, 0, masks[0])
    for time in range(HORIZON):
        legal = masks[0]
        if film:
            trace.append(snapshot(env))
        if actor is not None:
            action = actor(state, legal, draws[time, 2])
        elif behavior is not None and behavior != "random" and draws[time, 2] < .85:
            action = script(behavior, legal, layout, env)
        else:
            options = np.flatnonzero(legal)
            action = int(options[int(draws[time, 3] * len(options))])
        commands, summed, joint = partner_actions(
            teammates(layout, masks, time,
                      time < COMBAT_WINDOW if fixed_window else bool(env.enemies)),
            layout.shared, draws[time, :2])
        env.step([int(action), *commands])
        if fixed_window and time + 1 == COMBAT_WINDOW and env.enemies:
            # End the encounter at the same step in all branches. Subsequent
            # actions still use the simulator's collision and terrain rules.
            for enemy in env.enemies.values():
                enemy.hp = 0
            env._SMACliteEnv__update_deaths()
            env.neighbour_finder_all.update()
            env.neighbour_finder_enemy.update()
        end = time + 1 == HORIZON
        next_masks = np.asarray(env.get_avail_actions(), dtype=bool)
        next_state = features(env, layout, time + 1, next_masks[0])
        rewards = (0., summed, joint, float(len(env.agents)) if end else 0.)
        transitions.append((state, action, rewards, next_state, next_masks[0], end))
        state, masks = next_state, next_masks
    alive = tuple(int(i in env.agents) for i in range(3))
    if film:
        trace.append(snapshot(env))
    return transitions, alive, trace


def scripted_actor(name, layout):
    def act(state, legal, draw):
        return script(name, legal, layout, simulator(layout))
    return act


def snapshot(env):
    focal = env.agents.get(0)
    return (env.render().copy(), tuple(i in env.agents for i in range(3)),
            None if focal is None else tuple(focal.pos))
