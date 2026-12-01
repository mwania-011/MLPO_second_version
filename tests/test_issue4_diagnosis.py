import torch
from mlpo_v5.issue4_diagnosis import DiagnosticModel, ARMS, representation_metrics, validate

def test_all_four_arms_shapes_and_initialization():
    models=[]
    for arm in ARMS:
        torch.manual_seed(20261017)
        m=DiagnosticModel(arm)
        models.append(m)
        assert m(torch.randn(2,3,32,32)).shape==(2,10)
    for key in models[0].encoder.state_dict():
        assert torch.equal(models[0].encoder.state_dict()[key],models[1].encoder.state_dict()[key])
    for key in models[1].adapter.state_dict():
        assert torch.equal(models[1].adapter.state_dict()[key],models[2].adapter.state_dict()[key])

def test_collision_and_entropy_on_collapsed_states():
    r=torch.zeros(8,64)
    h=torch.tanh(r/2)
    y=torch.tensor([0,1,0,1,0,1,0,1])
    m=representation_metrics(r,h,y)
    assert m["unique_quantized_states"]==1
    assert m["state_entropy_bits"]==0
    assert m["cross_class_collision_pairs"]>0

def test_config_frozen():
    cfg={"seeds":[20261017,20261018,20261019],"output_root":"results_issue4_diagnosis",
         "matrix_seed":71017,"q":17,"gamma":4,"temperature":2,"epochs":30,"batch_size":128,
         "data_root":"C:/nonexistent"}
    try:validate(cfg)
    except FileNotFoundError:pass
    else:raise AssertionError("Data path should be checked")
