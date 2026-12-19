"""DataLoader construction in the TCN trainer."""

import unittest
from dataclasses import replace

import torch
from torch.utils.data import TensorDataset

from cryptolab.microstructure.train_tcn import Config, make_loader


class MakeLoaderTest(unittest.TestCase):
    def setUp(self):
        self.dataset = TensorDataset(torch.arange(10, dtype=torch.float32))

    def test_single_process_loader_iterates(self):
        config = replace(Config(), batch_size=4, num_workers=0, device="cpu")
        loader = make_loader(self.dataset, config, shuffle=False)
        self.assertEqual([len(batch[0]) for batch in loader], [4, 4, 2])
        self.assertFalse(loader.persistent_workers)
        self.assertFalse(loader.pin_memory)

    def test_worker_options_only_with_workers(self):
        config = replace(Config(), batch_size=4, num_workers=2, device="cpu")
        loader = make_loader(self.dataset, config, shuffle=False)
        self.assertTrue(loader.persistent_workers)
        self.assertEqual(loader.prefetch_factor, 2)


if __name__ == "__main__":
    unittest.main()
