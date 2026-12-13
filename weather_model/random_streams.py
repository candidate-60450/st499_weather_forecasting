"""Gaussian streams indexed by purpose/origin and simulation, independent of batching."""

import numpy as np


POLICY = "pathwise_pcg64_v1"


class PathwiseNormal:
    def __init__(self, seed, simulation_ids, stream_id=0):
        for name, value in (("seed", seed), ("stream_id", stream_id)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        self.generators = [np.random.Generator(np.random.PCG64(np.random.SeedSequence(
            [int(seed), int(stream_id), int(i)]))) for i in simulation_ids]

    def standard_normal(self, size):
        if size[0] != len(self.generators):
            raise ValueError("Gaussian batch size does not match simulation IDs")
        return np.stack([g.standard_normal(size[1:]) for g in self.generators])


def gaussian_rng(random_state):
    """Keep the established integer/Generator API as well as indexed streams."""
    return random_state if isinstance(random_state, PathwiseNormal) else np.random.default_rng(random_state)
