import copy
import json
from pathlib import Path
import pytest
import torch
from security_evaluation.phase2b import tasks,partition,atomic_json,calibrate_from_validation_logits,run_film
PLAN=json.loads(Path("configs/phase2_confirmatory.json").read_text())

def test_budget():
    assert len(tasks(PLAN))==12 and len(set(tasks(PLAN)))==12

def test_partition_never_reads_test():
    class NoTest(dict):
        def __getitem__(self,key):
            if key.startswith("test"):
                raise AssertionError("test accessed")
            return super().__getitem__(key)
    x=NoTest(train_ids=["train:0"],val_ids=["val:0"],train_obs=[[0.]],train_images=torch.zeros(1,3,32,32),
             val_obs=[[1.]],val_images=torch.zeros(1,3,32,32))
    assert len(partition(x))==4

def test_partition_rejects_overlap():
    x=dict(train_ids=["same"],val_ids=["same"],train_obs=[[0.]],train_images=torch.zeros(1,3,32,32),
           val_obs=[[1.]],val_images=torch.zeros(1,3,32,32))
    with pytest.raises(ValueError,match="overlap"):
        partition(x)

def test_immutable_report(tmp_path):
    f=tmp_path/"r.json"
    atomic_json(f,{"status":"PASS"})
    with pytest.raises(FileExistsError):
        atomic_json(f,{"status":"FAIL"})
    assert json.loads(f.read_text())["status"]=="PASS"

def test_validation_only_calibration():
    logits=torch.zeros(4,10)
    logits[:,0]=1
    labels=torch.zeros(4,dtype=torch.long)
    result=calibrate_from_validation_logits(logits,labels,[logits],[0.2])
    assert result["status"]=="UNMATCHED" and not result["official_test_used"]

def test_full_run_blocked_without_approval(tmp_path):
    plan=copy.deepcopy(PLAN)
    with pytest.raises((PermissionError,ValueError)):
        run_film(tmp_path/"missing.pt",plan,tmp_path/"out",device="cpu")
