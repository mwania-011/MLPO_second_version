import json
import numpy as np
import pytest
from scripts.mlpo_validation_evidence import load_errors,paired_effect,analyze

def write(path,condition,seed,values,ids=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({"task":[condition,"paired",seed],"bundle_sha256":"abc",
        "official_test_accessed":False,"val_ids":ids if ids is not None else [f"cifar10_train:{i}" for i in range(5000)],
        "per_image_mse":values}))

def test_paired_effect_constant_delta():
    ids=np.array([f"cifar10_train:{i}" for i in range(10)])
    a=np.full(10,.1);b=np.full(10,.13)
    r=paired_effect(ids,a,ids,b,reps=100)
    assert r["v5_minus_v4_mse"]==pytest.approx(.03)
    assert r["ci95"]==pytest.approx([.03,.03])
    assert r["relative_change_percent"]==pytest.approx(30)

def test_reject_misaligned_ids():
    with pytest.raises(ValueError,match="match"):
        paired_effect(np.array(["a","b"]),np.array([.1,.2]),np.array(["b","a"]),np.array([.2,.3]),reps=10)

def test_reject_test_ids(tmp_path):
    p=tmp_path/"x.json"
    write(p,"v4_public",20261017,[.1]*5000,ids=[f"cifar10_test:{i}" for i in range(5000)])
    with pytest.raises(ValueError,match="training partition"):
        load_errors(p,("v4_public","paired",20261017),"abc")

def test_end_to_end_validation_only(tmp_path):
    film=tmp_path/"film";res=tmp_path/"res"
    for root,prefix in ((film,""),(res,"residual_mlp_")):
        for seed in (20261017,20261018,20261019):
            for c,mse in (("v4_public",.1),("v5_public",.12)):
                write(root/f"{prefix}{c}_paired_{seed}_val_errors.json",c,seed,[mse]*5000)
    result=analyze(film,res,"abc")
    assert result["film"]["20261017"]["v5_minus_v4_mse"]==pytest.approx(.02)
    assert result["residual_mlp"]["seed_summary"]["mean_of_seed_effects"]==pytest.approx(.02)
