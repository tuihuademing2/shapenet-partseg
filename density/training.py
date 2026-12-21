"""Controlled local geometry experiments, one resolution per minibatch."""
import math
import numpy as np

MULTI = (512, 1024, 2048)
EXPERIMENTS = {
    'E0': ((1024,), 0.0),
    'E1': ((2048,), 0.0),
    'E2': ((2048,), 0.5),
    'E3': (MULTI, 0.0),
    'E4': (MULTI, 0.5),
}


class DensityBatches:
    def __init__(self, size, batch_size, resolutions, seed):
        self.size = size
        self.batch_size = batch_size
        self.resolutions = resolutions
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return math.ceil(self.size / self.batch_size)

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        order = rng.permutation(self.size)
        # Balanced cycles, with a random subset for an incomplete cycle.
        scales = []
        while len(scales) < len(self):
            scales.extend(rng.permutation(self.resolutions).tolist())
        for b, n in enumerate(scales[:len(self)]):
            start = b * self.batch_size
            yield [(int(i), n) for i in order[start:start+self.batch_size]]
