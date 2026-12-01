import pytest
import torch
from security_evaluation.observation_export_r2 import adapter_transform
from mlpo_v5.checkpoint_utility_t2 import verify_config


def test_t1_t2_differ():
    h=torch.tensor([-2.0,0.0,1.0,2.0])
    t1=torch.tanh(h)
    t2=adapter_transform(h,1.0,2.0)
    assert torch.equal(t2,torch.tanh(h/2.0))
    assert not torch.equal(t1,t2)


def test_invalid_temperature():
    with pytest.raises(ValueError):
        adapter_transform(torch.ones(3),1.0,0.0)


class FakeOp:
    q=17; gamma=4; sigma=1.0; bound=2
class FakeModel:
    operator=FakeOp()


def test_checkpoint_config():
    cfg={'stage':'C','matrix_seed':71017,'adapter_bound':1.0,'adapter_tanh_temperature':2.0}
    verify_config(cfg,FakeModel())
    with pytest.raises(ValueError):
        verify_config({**cfg,'adapter_tanh_temperature':1.0},FakeModel())


def test_operator_bound_mismatch():
    class BadOp:
        q=17; gamma=4; sigma=1.0; bound=3
    class BadModel:
        operator=BadOp()
    with pytest.raises(ValueError, match="Operator bound"):
        verify_config({'stage':'C','matrix_seed':71017,'adapter_bound':1.0,'adapter_tanh_temperature':2.0},BadModel())
