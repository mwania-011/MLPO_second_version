import torch
from models.resnet_cifar import make_resnet18,encoder_from_classifier

def test_encoder_checkpoint_roundtrip(tmp_path):
    model=make_resnet18(); enc=encoder_from_classifier(model); p=tmp_path/'enc.pt'
    state={k:v for k,v in model.state_dict().items() if not k.startswith('fc.')}; torch.save({'encoder_state':state},p)
    ck=torch.load(p,map_location='cpu',weights_only=False); missing,unexpected=enc.load_state_dict(ck['encoder_state'],strict=False)
    assert not unexpected and not missing
