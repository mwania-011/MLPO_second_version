import json
from pathlib import Path
from scripts.windows.mlpo_preflight import inspect

def test_preflight_blocks_missing_artifacts(tmp_path):
    result=inspect(tmp_path/"missing.json",tmp_path/"missing.pt",
                   tmp_path/"missing_film",tmp_path/"out",False)
    assert result["status"]=="BLOCKED"
    assert result["checks"]["bundle_exists"] is False

def test_preflight_blocks_unlocked_test(tmp_path):
    cfg=tmp_path/"plan.json"
    cfg.write_text(json.dumps({"schema":"mlpo-final-evaluation-plan-v1",
        "official_test":{"status":"UNLOCKED"},"bundle_sha256":"bad"}))
    bundle=tmp_path/"bundle.pt";bundle.write_bytes(b"fixture")
    film=tmp_path/"film";film.mkdir()
    result=inspect(cfg,bundle,film,tmp_path/"out",False)
    assert result["status"]=="BLOCKED"
    assert result["checks"]["official_test_locked"] is False
    assert result["checks"]["bundle_hash_matches"] is False
