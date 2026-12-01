import importlib.util
from pathlib import Path
import sys
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('candidate', ROOT / 'scripts' / 'run_published_baseline_candidates_v1.py')
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)
from baseline_objectives_v2 import distance_correlation, reverse_gradient


def test_epoch_shuffle_repeatable_and_epoch_dependent():
    data = torch.utils.data.TensorDataset(torch.arange(50))
    def order(epoch):
        return torch.cat([x[0] for x in candidate.deterministic_epoch_loader(data, 8, 20261017, epoch)]).tolist()
    assert order(2) == order(2)
    assert order(1) != order(2)


def test_nopeek_gradient():
    x = torch.randn(5, 12)
    z = torch.randn(5, 64, requires_grad=True)
    v = distance_correlation(x, z)
    assert torch.isfinite(v)
    v.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()


def test_gradient_reversal():
    x = torch.tensor([2.], requires_grad=True)
    (reverse_gradient(x, 0.5) ** 2).sum().backward()
    assert x.grad.item() == -2.


def test_methods_are_honestly_labeled():
    assert 'pnrf' not in candidate.METHODS
    assert 'mlpo' not in candidate.METHODS
    assert 'dp_sgd_candidate' in candidate.METHODS


def test_dp_resume_rejected():
    with pytest.raises(SystemExit):
        candidate.arguments(['--dataset','cifar10','--method','dp_sgd_candidate',
                             '--data-root','.', '--seed','1','--resume'])


def test_output_protection(tmp_path):
    p = tmp_path / 'checkpoint.pt'
    candidate.atomic_save(p, {'epoch': 1})
    assert torch.load(p, weights_only=True)['epoch'] == 1
