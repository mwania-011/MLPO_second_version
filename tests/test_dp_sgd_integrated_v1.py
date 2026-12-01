import ast
from pathlib import Path
import pytest

SOURCE = Path(__file__).resolve().parents[1] / 'scripts' / 'dp_sgd_integrated_v1.py'

def test_compiles():
    ast.parse(SOURCE.read_text(encoding='utf-8'))

def test_freeze_parameters():
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    names = {x.targets[0].id: ast.literal_eval(x.value) for x in tree.body
             if isinstance(x, ast.Assign) and len(x.targets)==1 and isinstance(x.targets[0],ast.Name)
             and x.targets[0].id in ('TARGETS','DELTA','CLIP','EPOCHS','BATCH','SEED')}
    assert names == {'TARGETS':(2.0,4.0,8.0),'DELTA':1e-5,'CLIP':1.0,
                     'EPOCHS':50,'BATCH':128,'SEED':20261017}

def test_no_baseline_overwrite():
    source=SOURCE.read_text(encoding='utf-8')
    assert "default='results_dp_sgd_integrated_v1'" in source
    assert 'root.mkdir(parents=True, exist_ok=False)' in source
    assert "if out.exists(): raise FileExistsError" in source

def test_accountant_and_sampling_guards():
    source=SOURCE.read_text(encoding='utf-8')
    for token in ("accountant='prv'", 'poisson_sampling=True', 'ModuleValidator.validate',
                  'BatchMemoryManager', 'engine.get_epsilon', 'accountant_state',
                  'max_grad_norm', 'privacy_unit'):
        assert token in source
