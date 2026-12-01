"""Lightweight v2 protocol checks; run from repository root with pytest."""
import ast
from pathlib import Path
import torch

SOURCE = Path(__file__).with_name('run_matched_five_methods_v2.py')


def test_runner_compiles():
    ast.parse(SOURCE.read_text(encoding='utf-8'))


def test_no_official_test_evaluation_call():
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    # Loader may instantiate the test dataset, but only val is passed to evaluate.
    evaluations = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Name) and n.func.id == 'evaluate']
    assert len(evaluations) == 1
    assert isinstance(evaluations[0].args[1], ast.Name)
    assert evaluations[0].args[1].id == 'val'


def test_ste_quantization_gradient():
    x = torch.tensor([0.13, -0.31], requires_grad=True)
    q = torch.round(x * 4) / 4
    y = x + (q - x).detach()
    assert torch.equal(y, q)
    y.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))
