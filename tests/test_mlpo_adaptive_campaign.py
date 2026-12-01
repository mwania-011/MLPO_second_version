import pytest
from scripts.mlpo_adaptive_campaign import jobs,paths,validate_artifacts

def test_campaign_is_matched():
    tasks=jobs()
    assert len(tasks)==12
    assert {a for a,_,_ in tasks}=={"conv","observation_unet"}
    for a in ("conv","observation_unet"):
        for seed in (20261017,20261018,20261019):
            assert {c for x,s,c in tasks if x==a and s==seed}=={"v4_public","v5_public"}

def test_new_and_partial_outputs(tmp_path):
    assert not validate_artifacts(tmp_path,"conv",20261017,"v4_public","abc")
    ckpt,_,_=paths(tmp_path,"conv",20261017,"v4_public")
    ckpt.write_bytes(b"partial")
    with pytest.raises(RuntimeError,match="partial"):
        validate_artifacts(tmp_path,"conv",20261017,"v4_public","abc")

def test_no_test_indexing_in_runner():
    from pathlib import Path
    source=(Path(__file__).resolve().parents[1]/"scripts"/"mlpo_adaptive_campaign.py").read_text()
    assert '["test_obs"]' not in source
    assert '["test_images"]' not in source
    assert '["test_ids"]' not in source
