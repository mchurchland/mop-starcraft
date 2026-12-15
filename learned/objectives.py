"""Shared objective definitions for the two environments."""

import numpy as np

GAMMA = 0.95
OBJECTIVES = ("personal", "summed", "joint", "survival")


def entropy(probabilities):
    positive = np.asarray(probabilities)
    positive = positive[positive > 0]
    return float(-np.dot(positive, np.log(positive)))


def partner_actions(probabilities, shared, draws):
    """Sample the two commands and compute their conditional entropies."""
    left, right = probabilities
    cuts_left, cuts_right = np.cumsum(left), np.cumsum(right)
    cuts_left[-1] = cuts_right[-1] = 1
    summed = entropy(left) + entropy(right)
    if shared:
        # Intersections of inverse-CDF intervals give the joint distribution.
        # Each pair with positive mass has exactly one such interval.
        cuts = np.sort(np.r_[0., cuts_left, cuts_right])
        joint = entropy(np.diff(cuts))
    else:
        joint = summed
    commands = (int(np.searchsorted(cuts_left, draws[0], side="right")),
                int(np.searchsorted(cuts_right, draws[0 if shared else 1], side="right")))
    return commands, summed, joint
