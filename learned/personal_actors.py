"""Per-Marine observations and policies shared by the SMAClite experiments."""
import numpy as np
import torch
from torch import nn

from arena import SHOOT


def observe(env, step, time_scale):
    legal = np.asarray(env.get_avail_actions(), dtype=bool)
    features = np.zeros((3, 10), dtype=np.float32)
    positions = np.array([agent.pos for agent in env.agents.values()])
    center = positions.mean(axis=0) if positions.size else None
    enemy = env.enemies.get(0)
    for i, agent in env.agents.items():
        features[i, :2] = (agent.pos - 16.) / 16.
        if enemy is not None:
            features[i, 2:4] = (enemy.pos - agent.pos) / 8.
            features[i, 4:6] = (agent.pos - center) / 4.
            features[i, 6] = 2. * legal[i, SHOOT] - 1.
            features[i, 7] = legal[:, SHOOT].sum() - 1.5
            features[i, 8] = enemy.hp / enemy.max_hp
            features[i, 9] = 1.
    return features, legal


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(10, 32)
        self.out = nn.Linear(32, 7)
        self.free = nn.Linear(2, 7)
        # Randomize all commands symmetrically. Initially uniform in empty arenas.
        nn.init.normal_(self.hidden.weight, std=.65)
        nn.init.normal_(self.out.weight, std=1.9)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.free.weight)
        nn.init.zeros_(self.free.bias)

    def forward(self, x, legal):
        active = self.out(self.hidden(x).tanh())
        logits = torch.where(x[:, 9:10].bool(), active, self.free(x[:, :2]))
        return torch.distributions.Categorical(logits=logits.masked_fill(~legal, -torch.inf))


def initialize(seed):
    torch.manual_seed(seed)
    actors = nn.ModuleList(Actor() for _ in range(3))
    # Identical starting function in each Marine's own coordinates.
    for actor in actors[1:]:
        actor.load_state_dict(actors[0].state_dict())
    return actors


def policy(actors):
    weights = [np.stack([tuple(a.parameters())[j].detach().numpy() for a in actors])
               for j in range(6)]
    hidden, bias, out, offset, free, free_bias = weights

    def predict(x, legal):
        if x[:, 9].any():
            h = np.tanh((hidden @ x[:, :, None]).squeeze(-1) + bias)
            logits = (out @ h[:, :, None]).squeeze(-1) + offset
        else:
            logits = (free @ x[:, :2, None]).squeeze(-1) + free_bias
        logits = np.where(legal, logits, -np.inf)
        mass = np.exp(logits - logits.max(axis=1, keepdims=True))
        return mass / mass.sum(axis=1, keepdims=True)

    return predict
