import json
import pytest
from scripts.temperature_study import SEEDS, MATRIX_SEED, paired_summary, validate_split, stage_a_paths, b1_paths, history_metrics, assert_pair_configs_match, write_json_new_or_same, reconstruct_split, validate_tensor_state, stage_split_copy

def test_seed_plan_and_matrix_seed_fixed():
    assert SEEDS == [20261017,20261018,20261019,20261020,20261021]
    assert MATRIX_SEED == 71017

def test_split_rejects_wrong_seed(tmp_path):
    p=tmp_path/"split.json"; p.write_text(json.dumps({"seed":8,"val_fraction":.1,"train_indices":list(range(45000)),"val_indices":list(range(45000,50000))}))
    with pytest.raises(RuntimeError,match="seed mismatch"): validate_split(p,20261017)

def test_split_requires_disjoint_indices(tmp_path):
    p=tmp_path/"split.json"; p.write_text(json.dumps({"seed":20261017,"val_fraction":.1,"train_indices":list(range(45000)),"val_indices":list(range(44999,50000))}))
    with pytest.raises(RuntimeError,match="overlapping"): validate_split(p,20261017)

def test_split_accepts_valid_cifar_split(tmp_path):
    p=tmp_path/"split.json"; p.write_text(json.dumps({"seed":20261017,"val_fraction":.1,"train_indices":list(range(45000)),"val_indices":list(range(45000,50000))}))
    assert len(validate_split(p,20261017)["train_indices"])==45000

def test_paired_summary_uses_seed_pairs_and_qualified_interval():
    result=paired_summary([{"d":.10},{"d":.02},{"d":-.03},{"d":.04},{"d":.07}],"d")
    assert result["n_training_seed_pairs"]==5
    assert result["ci95_t"]["method"].startswith("two-sided paired-difference")
    assert "five training seeds" in result["ci95_t"]["interpretation"]

def test_single_pair_has_no_confidence_interval():
    result=paired_summary([{"d":.1}],"d")
    assert result["n_training_seed_pairs"]==1 and result["ci95_t"] is None

def test_artifact_paths_are_seed_specific():
    from pathlib import Path
    assert Path(stage_a_paths(20261018)["best"]).parts[-4:] == ("results", "seed_20261018", "stage_a", "best.pt")
    assert Path(b1_paths(20261021)["bundle"]).parts[-2:] == ("seed_20261021", "stage_b1_initialization.pt")

def test_aggregation_metrics_and_final_release_stats(tmp_path,monkeypatch):
    import scripts.temperature_study as study
    monkeypatch.setattr(study,"STUDY_DIR",tmp_path/"configs"); study.STUDY_DIR.mkdir()
    seed=20261017; out=tmp_path/"out"; rd=out/f"seed_{seed}"/"stage_c"; rd.mkdir(parents=True)
    stage_a=tmp_path/"stage_a.pt"; stage_a.write_bytes(b"stage-a")
    bundle=tmp_path/"b1.pt"; bundle.write_bytes(b"b1-bundle")
    vals=[.1,.2,.3,.15]+[.2]*11+[.5,.4,.6,.55,.45]
    hist=[]
    for i,v in enumerate(vals,1):
        hist.append({"epoch":i,"val_accuracy":v,"gradient_clip_fraction":.25,"representation_diagnostics":{"adapter_tanh_saturation_fraction_abs_ge_0_95":.9},"validation_multi_release":{"mean_single_release_accuracy":.51,"std_release_accuracy":.02,"release_accuracies":[.49,.5,.51,.52,.53]}})
    (rd/"history.json").write_text(json.dumps(hist))
    (rd/"summary.json").write_text(json.dumps({"seed":seed,"stage":"C","initialization_audit":{
        "stage_a_encoder":{"file_sha256":study.sha256_file(stage_a),"source_matches_loaded_encoder":True},
        "b1_initialization_bundle":{"file_sha256":study.sha256_file(bundle),"adapter_source_matches_loaded":True,"receiver_source_matches_loaded":True,"seed_matches":True,"matrix_seed_matches":True}
    }}))
    cfg={"output_dir":str(out),"seed":seed,"stage":"C","adapter_tanh_temperature":1.0,
         "stage_a_checkpoint":str(stage_a),"initialization_bundle":str(bundle)}
    config_path=study.STUDY_DIR/f"stage_c_seed_{seed}_T1.json"; config_path.write_text(json.dumps(cfg))
    (rd/"last.pt").write_bytes(b"fake-checkpoint")
    monkeypatch.setattr(study,"torch_load",lambda path:{"config":cfg})
    row=history_metrics(seed,"T1",1.0,{"config":str(config_path),"output_dir":str(out)})
    assert row["mean_validation_accuracy_epochs_16_20"]==pytest.approx(sum(vals[15:20])/5)
    assert row["largest_consecutive_epoch_decline"]==pytest.approx(.15)
    assert row["final_adapter_saturation_fraction"]==pytest.approx(.9)
    assert row["final_epoch_multi_release_accuracy_std"]==pytest.approx(.02)


def test_pair_config_allows_only_temperature_and_output_directory():
    t1 = {"seed": 20261018, "epochs": 20, "lr": 0.0003,
          "adapter_tanh_temperature": 1.0, "output_dir": "results/T1"}
    t2 = {"seed": 20261018, "epochs": 20, "lr": 0.0003,
          "adapter_tanh_temperature": 2.0, "output_dir": "results/T2"}
    assert_pair_configs_match(t1, t2, 20261018)


def test_pair_config_rejects_optimizer_or_schedule_drift():
    t1 = {"seed": 20261018, "epochs": 20, "lr": 0.0003,
          "adapter_tanh_temperature": 1.0, "output_dir": "results/T1"}
    t2 = {"seed": 20261018, "epochs": 20, "lr": 0.0002,
          "adapter_tanh_temperature": 2.0, "output_dir": "results/T2"}
    with pytest.raises(RuntimeError, match="Pair config mismatch"):
        assert_pair_configs_match(t1, t2, 20261018)


def test_preparation_writer_is_idempotent_and_refuses_overwrite(tmp_path):
    path = tmp_path / "seed_config.json"
    value = {"seed": 20261018, "stage": "A"}
    write_json_new_or_same(path, value)
    write_json_new_or_same(path, value)
    assert json.loads(path.read_text()) == value
    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        write_json_new_or_same(path, {"seed": 20261019, "stage": "A"})


def test_historical_checkpoint_only_mode_does_not_require_auxiliary_stage_a_or_b1_training_files(tmp_path, monkeypatch):
    import torch
    import scripts.temperature_study as study
    from pathlib import Path
    stage_a_path = tmp_path / "results" / "seed_20261017" / "stage_a" / "best.pt"
    bundle_path = tmp_path / "results" / "seed_20261017" / "stage_b1_initialization.pt"
    stage_a_path.parent.mkdir(parents=True)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    stage_a_path.write_bytes(b"checkpoint")
    bundle_path.write_bytes(b"bundle")
    monkeypatch.setattr(study, "stage_a_paths", lambda seed: {"best": stage_a_path, "split": tmp_path / "missing_split.json"})
    monkeypatch.setattr(study, "b1_paths", lambda seed: {"bundle": bundle_path})
    monkeypatch.setattr(study, "HISTORICAL_OUTPUTS", {"T1": tmp_path / "hist_T1", "T2": tmp_path / "hist_T2"})
    monkeypatch.setattr(study, "sha256_file", lambda path: (
        study.HISTORICAL_STAGE_A_SHA256 if Path(path) == stage_a_path else
        study.HISTORICAL_B1_BUNDLE_SHA256 if Path(path) == bundle_path else "audit"))
    stage_a_ck = {"config": {"seed": 20261017, "stage": "A", "matrix_seed": 71017},
                  "epoch": 189, "model": {"weight": torch.ones(2)}}
    bundle = {"seed": 20261017, "matrix_seed": 71017,
              "adapter": {"weight": torch.ones(2)}, "receiver": {"weight": torch.ones(2)}}
    expected = {}
    for label, temp in (("T1", 1.0), ("T2", 2.0)):
        cfg = study.historical_expected_config(label, temp)
        expected[label] = cfg
        run = study.stage_c_run_dir(cfg)
        run.mkdir(parents=True)
        audit = {
            "stage_a_encoder": {"file_sha256": study.HISTORICAL_STAGE_A_SHA256,
                                "source_matches_loaded_encoder": True},
            "b1_initialization_bundle": {
                "file_sha256": study.HISTORICAL_B1_BUNDLE_SHA256,
                "adapter_source_matches_loaded": True, "receiver_source_matches_loaded": True,
                "seed_matches": True, "matrix_seed_matches": True}}
        (run / "history.json").write_text("[]", encoding="utf-8")
        (run / "summary.json").write_text(json.dumps({
            "seed": 20261017, "stage": "C", "initialization_audit": audit}), encoding="utf-8")
        (run / "initialization_audit.json").write_text(json.dumps(audit), encoding="utf-8")
        (run / "last.pt").write_bytes(b"placeholder")
    def fake_load(path):
        path = Path(path)
        if path == stage_a_path:
            return stage_a_ck
        if path == bundle_path:
            return bundle
        return {"config": expected["T1"] if "hist_T1" in str(path) else expected["T2"]}
    monkeypatch.setattr(study, "torch_load", fake_load)
    result = study.audit_historical_seed17()
    assert result["mode"] == "audited_historical_checkpoint_only"
    assert result["stage_a_auxiliary_outputs_required"] is False
    assert result["b1_training_directory_required"] is False


def test_initialization_hash_mismatch_fails_closed(tmp_path, monkeypatch):
    import scripts.temperature_study as study
    monkeypatch.setattr(study, "stage_a_paths", lambda seed: {"best": tmp_path / "best.pt"})
    monkeypatch.setattr(study, "b1_paths", lambda seed: {"bundle": tmp_path / "bundle.pt"})
    (tmp_path / "best.pt").write_bytes(b"bad checkpoint")
    (tmp_path / "bundle.pt").write_bytes(b"bad bundle")
    monkeypatch.setattr(study, "sha256_file", lambda path: "mismatch")
    with pytest.raises(RuntimeError, match="Stage A checkpoint SHA-256 mismatch"):
        study.audit_historical_seed17()


def test_missing_historical_split_data_fails_closed(tmp_path):
    with pytest.raises(RuntimeError, match="Cannot deterministically reconstruct CIFAR-10 split"):
        reconstruct_split(20261017, .1, str(tmp_path / "no_cifar_data"))


def test_paired_split_copy_is_byte_identical_and_refuses_mismatch(tmp_path):
    canonical = tmp_path / "canonical.json"
    payload = json.dumps({"seed": 20261018, "val_fraction": .1,
                          "train_indices": list(range(45000)),
                          "val_indices": list(range(45000, 50000))}, indent=2)
    canonical.write_text(payload, encoding="utf-8")
    t1, t2 = tmp_path / "T1" / "split.json", tmp_path / "T2" / "split.json"
    stage_split_copy(canonical, t1, 20261018)
    stage_split_copy(canonical, t2, 20261018)
    assert t1.read_bytes() == t2.read_bytes() == canonical.read_bytes()
    t2.write_text(payload.replace('"seed": 20261018', '"seed": 20261019'), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Existing split differs"):
        stage_split_copy(canonical, t2, 20261018)


def test_tensor_state_validation_rejects_nonfinite():
    import torch
    with pytest.raises(RuntimeError, match="non-finite"):
        validate_tensor_state({"x": torch.tensor([float("nan")])}, "test")
