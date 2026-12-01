from pathlib import Path
from unittest.mock import Mock
import pytest
from security_evaluation import mlpo_final_evaluation as evaluation

def test_launcher_invokes_actual_validation():
    root=Path(__file__).resolve().parents[1]
    launcher=(root/"scripts/windows/run_experiments.ps1").read_text(encoding="utf-8")
    assert "'--run-validation'" in launcher
    assert "'--status-only'" in launcher
    assert "'--run-official-test'" not in launcher
    assert "AllFeasible is blocked" in launcher
    assert "if ($LASTEXITCODE -ne 0)" in launcher

def test_run_validation_reuses_only_verified_six(monkeypatch,tmp_path):
    plan={"bundle_sha256":"frozen","conditions":["v4_public","v5_public"],
          "seeds":[20261017,20261018,20261019],
          "complementary_attacker":{"epochs":20,"batch_size":128,
              "learning_rate":0.001,"architecture":"residual_mlp"}}
    monkeypatch.setattr(evaluation.torch.cuda,"is_available",lambda:True)
    monkeypatch.setattr(evaluation,"sha256",lambda _: "frozen")
    monkeypatch.setattr(evaluation.torch,"load",lambda *a,**kw: {"channels":{}})
    monkeypatch.setattr(evaluation,"validate_public_pair",lambda *a:True)
    monkeypatch.setattr(evaluation,"fit_validation_attacker",
                        Mock(side_effect=AssertionError("should not train reused fit")))
    monkeypatch.setattr(evaluation,"inspect_task",lambda root,c,s,p:
        {"task":[c,"paired",s],"stem":f"{c}_{s}","status":"VERIFIED_EXISTING"})
    monkeypatch.setattr(evaluation,"write_run_manifest",lambda *a:tmp_path/"manifest.json")
    result=evaluation.run_validation(plan,tmp_path/"bundle.pt",tmp_path,"cuda")
    assert result["complementary_fits_planned"]==6
    assert result["complementary_fits_trained_this_run"]==0
    assert result["complementary_fits_reused_verified"]==6
    assert result["all_six_verified"] is True

def test_run_validation_missing_fit_invokes_training(monkeypatch,tmp_path):
    plan={"bundle_sha256":"frozen","conditions":["v4_public","v5_public"],
          "seeds":[20261017,20261018,20261019],
          "complementary_attacker":{"epochs":20,"batch_size":128,
              "learning_rate":0.001,"architecture":"residual_mlp"}}
    monkeypatch.setattr(evaluation.torch.cuda,"is_available",lambda:True)
    monkeypatch.setattr(evaluation,"sha256",lambda _: "frozen")
    monkeypatch.setattr(evaluation.torch,"load",lambda *a,**kw: {"channels":{
        "v4_public":{"val_ids":list(range(5000))},
        "v5_public":{"val_ids":list(range(5000))}}})
    monkeypatch.setattr(evaluation,"validate_public_pair",lambda *a:True)
    monkeypatch.setattr(evaluation,"partition",lambda *a:("tx","ty","vx","vy"))
    calls=[]
    class Model:
        def state_dict(self):
            import torch
            return {"weight":torch.tensor([1.0])}
    def fit(*args,**kwargs):
        calls.append(kwargs["seed"])
        return {"best_validation_mse":0.1},Model()
    monkeypatch.setattr(evaluation,"fit_validation_attacker",fit)
    monkeypatch.setattr(evaluation,"validation_per_image_mse",lambda *a,**kw:[0.1]*5000)
    monkeypatch.setattr(evaluation,"atomic_checkpoint",lambda *a:None)
    monkeypatch.setattr(evaluation,"atomic_json",lambda *a:None)
    counter={}
    def inventory(root,c,s,p):
        key=(c,s)
        counter[key]=counter.get(key,0)+1
        return {"task":[c,"paired",s],"stem":f"{c}_{s}",
                "status":"MISSING" if counter[key]==1 else "VERIFIED_EXISTING"}
    monkeypatch.setattr(evaluation,"inspect_task",inventory)
    monkeypatch.setattr(evaluation,"write_run_manifest",lambda *a:tmp_path/"manifest.json")
    result=evaluation.run_validation(plan,tmp_path/"bundle.pt",tmp_path,"cuda")
    assert len(calls)==6
    assert result["complementary_fits_trained_this_run"]==6
    assert result["complementary_fits_reused_verified"]==0

def test_official_test_still_locked(tmp_path,monkeypatch):
    config=tmp_path/"plan.json"
    import json
    config.write_text(json.dumps({"schema":"mlpo-final-evaluation-plan-v1",
        "official_test":{"status":"LOCKED"},"formal_dp_claim":False,
        "conditions":["v4_public","v5_public"],"seeds":[20261017,20261018,20261019],
        "complementary_attacker":{"architecture":"residual_mlp"}}))
    plan=evaluation.load_config(config)
    assert plan["official_test"]["status"]=="LOCKED"
