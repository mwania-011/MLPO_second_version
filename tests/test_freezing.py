import torch
from torch import nn
from models.resnet_cifar import make_resnet18,encoder_from_classifier
from models.adapter import RepresentationAdapter
from models.receiver import Receiver
from models.mlpo_operator import MLPOOperator
from training.train_stage_b import ProtectedModel

def test_freezing_policy_shapes():
    enc=encoder_from_classifier(make_resnet18()); adapter=RepresentationAdapter(); rec=Receiver(); op=MLPOOperator(1)
    for p in enc.parameters(): p.requires_grad=False
    for p in adapter.parameters(): p.requires_grad=True
    assert not any(p.requires_grad for p in enc.parameters()); assert any(p.requires_grad for p in adapter.parameters()); assert any(p.requires_grad for p in rec.parameters())
    model=ProtectedModel(enc,adapter,op,rec); out=model(torch.randn(2,3,32,32),noise_generator=torch.Generator().manual_seed(1)); assert out.shape==(2,10)
