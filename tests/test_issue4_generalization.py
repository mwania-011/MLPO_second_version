"""Issue 4 GPU-only smoke contracts; no historical artifacts are touched."""
import pytest
import torch
from mlpo_v5.issue4_generalization import MobileNetMLPO, verify_config, audit

@pytest.mark.skipif(not torch.cuda.is_available(), reason="Issue 4 requires local CUDA")
def test_mobilenet_dimensions_and_t2():
    model = MobileNetMLPO(71017).cuda().eval()
    with torch.no_grad():
        x = torch.randn(2, 3, 32, 32, device="cuda")
        h = model.hidden(x)
        assert h.shape == (2, 64)
        assert torch.all(h.abs() <= 1)
        assert model.operator.A.shape == (64, 64)
        assert model(x).shape == (2, 10)

def test_config_rejects_operator_drift():
    cfg = {"q": 17, "gamma": 4, "matrix_seed": 71017,
           "temperature": 2, "seeds": [20261017,20261018,20261019],
           "output_root": "results_issue4_generalization"}
    verify_config(cfg)
    cfg["temperature"] = 1
    with pytest.raises(AssertionError):
        verify_config(cfg)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="Issue 4 requires local CUDA")
def test_exact_authorized_receiver_equivalence():
    model = MobileNetMLPO(71017).cuda().eval()
    loader = [(torch.randn(2,3,32,32), torch.zeros(2,dtype=torch.long))]
    result = audit(model, loader, 91017, torch.device("cuda"), limit=2)
    assert result["n"] == 2
    assert result["exact_equivalence"]

def test_privacy_separates_linkability_and_unique_state_gate():
    from mlpo_v5.issue4_generalization import privacy_from_states
    from models.mlpo_operator import MLPOOperator
    operator = MLPOOperator(matrix_seed=71017)
    identical = [torch.zeros(64,dtype=torch.int64) for _ in range(8)]
    collapsed = privacy_from_states(identical,operator,91017)
    assert collapsed["unique_quantized_states"] == 1
    assert collapsed["state_identification"]["status"] == "INCONCLUSIVE_INSUFFICIENT_UNIQUE_STATES"
    assert collapsed["state_identification"]["public_v5"] is None
    assert collapsed["session_linkability"]["n"] == 8
    distinct = [torch.full((64,),i,dtype=torch.int64) for i in range(4)]
    result = privacy_from_states(distinct,operator,91017)
    assert result["state_identification"]["status"] == "EVALUATED"
    assert result["state_identification"]["unique_quantized_states"] == 4
    assert result["state_identification"]["public_v5"]["n"] == 4

@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA replay test")
def test_interrupted_vs_uninterrupted_epoch_boundary_replay():
    import random
    import numpy as np
    from mlpo_v5.issue4_generalization import rng_snapshot,rng_restore,seed_all
    from torch.utils.data import DataLoader,TensorDataset
    from copy import deepcopy

    device=torch.device("cuda")
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    x=torch.randn(4,3,32,32,generator=torch.Generator().manual_seed(12))
    y=torch.tensor([0,1,2,3])
    def setup():
        seed_all(71017)
        loader=DataLoader(TensorDataset(x,y),batch_size=2,shuffle=True,
                          generator=torch.Generator().manual_seed(71017),num_workers=0)
        model=MobileNetMLPO(71017).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=0.001)
        return loader,model,optimizer
    def epoch(loader,model,optimizer):
        model.train()
        for bx,by in loader:
            optimizer.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(model(bx.to(device)),by.to(device))
            loss.backward();optimizer.step()
    loader,model,opt=setup()
    epoch(loader,model,opt)
    epoch(loader,model,opt)
    expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    expected_opt=deepcopy(opt.state_dict())

    loader,model,opt=setup()
    epoch(loader,model,opt)
    checkpoint={"model":deepcopy(model.state_dict()),"optimizer":deepcopy(opt.state_dict()),
                "rng":rng_snapshot(loader)}
    loader,model,opt=setup()
    model.load_state_dict(checkpoint["model"])
    opt.load_state_dict(checkpoint["optimizer"])
    rng_restore(checkpoint["rng"],loader)
    epoch(loader,model,opt)
    for k,v in model.state_dict().items():
        assert torch.equal(v.detach().cpu(),expected[k]),f"Replay model mismatch: {k}"
    actual_opt=opt.state_dict()
    assert actual_opt["param_groups"]==expected_opt["param_groups"]
    for idx,state in expected_opt["state"].items():
        for k,v in state.items():
            got=actual_opt["state"][idx][k]
            if torch.is_tensor(v): assert torch.equal(v.detach().cpu(),got.detach().cpu()),f"Optimizer mismatch {idx}:{k}"
            else: assert v==got


def test_disk_checkpoint_preserves_cpu_rng_state(tmp_path):
    """Exercise actual torch.save/load and RNG restore, not only an in-memory copy."""
    from mlpo_v5.issue4_generalization import rng_snapshot, rng_restore, seed_all
    from torch.utils.data import DataLoader, TensorDataset
    seed_all(20261017)
    loader = DataLoader(TensorDataset(torch.arange(8)), batch_size=2,
                        shuffle=True, generator=torch.Generator().manual_seed(123), num_workers=0)
    expected = rng_snapshot(loader)
    path = tmp_path / "rng.pt"
    torch.save({"rng": expected}, path)
    loaded = torch.load(path, map_location="cpu", weights_only=False)["rng"]
    assert loaded["torch_cpu"].device.type == "cpu"
    assert loaded["torch_cpu"].dtype == torch.uint8
    torch.manual_seed(999)
    rng_restore(loaded, loader)
    assert torch.equal(torch.get_rng_state(), expected["torch_cpu"])
    assert torch.equal(loader.generator.get_state(), expected["loader_generator"])

def test_rng_snapshot_restore():
    import random
    import numpy as np
    from mlpo_v5.issue4_generalization import rng_snapshot,rng_restore
    class Loader:
        generator=torch.Generator().manual_seed(123)
    loader=Loader()
    random.seed(123); np.random.seed(123); torch.manual_seed(123)
    if torch.cuda.is_available():
        state=rng_snapshot(loader)
        expected=(random.random(),float(np.random.rand()),float(torch.rand(1)),float(torch.rand(1,generator=loader.generator)))
        rng_restore(state,loader)
        actual=(random.random(),float(np.random.rand()),float(torch.rand(1)),float(torch.rand(1,generator=loader.generator)))
        assert expected==actual
