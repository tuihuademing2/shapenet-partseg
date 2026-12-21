import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from checkpoint import load_for_inference
from data import ShapeNetPart
from density.training import DensityBatches, MULTI
from model import build_model


class DensityTests(unittest.TestCase):
    def test_balanced_batches_and_resume(self):
        batches = DensityBatches(11, 2, MULTI, 42)
        epoch = list(batches)
        self.assertEqual(sorted(i for b in epoch for i, _ in b), list(range(11)))
        for b in epoch:
            self.assertEqual(len(set(n for _, n in b)), 1)
        self.assertEqual(sorted(b[0][1] for b in epoch), sorted(MULTI * 2))
        batches.epoch = 1
        self.assertNotEqual(epoch, list(batches))
        resumed = DensityBatches(11, 2, MULTI, 42)
        resumed.epoch = 1
        self.assertEqual(list(resumed), list(batches))

    def test_short_sample(self):
        ds = ShapeNetPart.__new__(ShapeNetPart)
        ds.items = [(None, 0)]
        ds.cache = {0: (np.zeros((4, 6)), np.arange(4))}
        ds.points, ds.normals, ds.split, ds.seed = 4, True, 'train', 42
        x, _, labels = ds[0, 5]
        self.assertEqual(x.shape, (6, 5))
        self.assertEqual(set(labels), set(range(4)))

    def test_checkpoint_scale_and_legacy_default(self):
        config = dict(variant='local_geometry', normals=True)
        model = build_model(True, 'local_geometry')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            for beta, expected in [(None, [(8,24)]*3), (0.5, [(6,17),(8,24),(11,34)])]:
                if beta is not None:
                    config['density_beta'] = beta
                torch.save(dict(config=config, model=model.state_dict(), epoch=0), path)
                loaded, _, _ = load_for_inference(path, 'cpu')
                self.assertEqual([loaded.neighborhood(n) for n in MULTI], expected)
