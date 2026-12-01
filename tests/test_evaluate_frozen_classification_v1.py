"""Dependency-light checks for official-test evaluation safeguards."""
import importlib.util
from pathlib import Path
import unittest

import torch
from torch.utils.data import TensorDataset

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'evaluate_frozen_classification_v1.py'
spec = importlib.util.spec_from_file_location('eval_frozen', SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class TestFrozenClassification(unittest.TestCase):
    def setUp(self):
        self.split = {'split_index_sha256': 'fingerprint', 'dataset': 'svhn'}
        self.ckpt = {'dataset': 'svhn', 'method': 'splitnn64', 'seed': 7, 'epoch': 4,
                     'method_status': 'CANDIDATE_NOT_PUBLISHED_REPRODUCTION',
                     'split_index_sha256': 'fingerprint', 'state_dict': {},
                     'validation': {'accuracy_pct': 91.0}}
        self.config = {'args': {'dataset': 'svhn', 'method': 'splitnn64', 'seed': 7, 'epochs': 50},
                       'split': self.split, 'official_test_evaluated': False}

    def test_valid_metadata(self):
        mod.validate_metadata(self.ckpt, self.config, 'svhn', 'splitnn64', 7, self.split)

    def test_reject_wrong_dataset(self):
        with self.assertRaises(RuntimeError):
            mod.validate_metadata(self.ckpt, self.config, 'cifar10', 'splitnn64', 7, self.split)

    def test_reject_wrong_split(self):
        with self.assertRaises(RuntimeError):
            mod.validate_metadata(self.ckpt, self.config, 'svhn', 'splitnn64', 7,
                                  {'split_index_sha256': 'wrong'})

    def test_reject_wrong_seed(self):
        with self.assertRaises(RuntimeError):
            mod.validate_metadata(self.ckpt, self.config, 'svhn', 'splitnn64', 8, self.split)

    def test_exact_counts(self):
        class FixedModel(torch.nn.Module):
            def forward(self, x):
                logits = torch.zeros((len(x), 10))
                logits[:, 0] = 5
                return logits, x
        ds = TensorDataset(torch.zeros(5, 3, 32, 32), torch.tensor([0, 1, 0, 2, 0]))
        got = mod.evaluate(FixedModel(), ds, torch.device('cpu'), 2)
        self.assertEqual(got['correct_predictions'], 3)
        self.assertEqual(got['evaluated_images'], 5)
        self.assertAlmostEqual(got['accuracy_pct'], 60.0)


if __name__ == '__main__':
    unittest.main()
