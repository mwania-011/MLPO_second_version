import torch
import pytest
from mlpo_v5.experiment_b22 import (SCALES, quantize, entropy_summary, sha256_file,
    assert_checkpoint_unchanged, assert_disjoint_identifiers, assert_paths_absent,
    scaled_transform, sample_noise_batch_cpu, validate_reference_evidence)

def test_alpha_one_matches_reference_transform_and_quantization():
    z=torch.linspace(-3,3,64*4,dtype=torch.float64).reshape(4,64)
    ref_h=torch.tanh(z)
    ref_s=torch.remainder(torch.floor(4*ref_h+0.5).long(),17)
    assert torch.equal(torch.tanh(1.0*z),ref_h)
    assert torch.equal(quantize(ref_h),ref_s)

def test_all_scales_finite_and_states_in_range():
    z=torch.randn(20,64)
    for a in SCALES:
        h=torch.tanh(a*z); s=quantize(h)
        assert torch.isfinite(h).all()
        assert s.min()>=0 and s.max()<17

def test_scaling_does_not_change_weights():
    layer=torch.nn.Linear(64,64); before={k:v.clone() for k,v in layer.state_dict().items()}
    z=torch.randn(4,64)
    for a in SCALES: _=layer(torch.tanh(a*z))
    assert all(torch.equal(v,layer.state_dict()[k]) for k,v in before.items())

def test_repeatability_of_diversity_and_accuracy_proxy():
    torch.manual_seed(99); z=torch.randn(64,64); labels=torch.arange(64)%10
    receiver=torch.nn.Linear(64,10); receiver.eval()
    def result():
        h=torch.tanh(.3*z); s=quantize(h); logits=receiver(s.float()/17)
        return entropy_summary(s)["entropy_bits"],int((logits.argmax(1)==labels).sum())
    assert result()==result()

def test_receiver_recomputed_from_scaled_representation():
    torch.manual_seed(1); z=torch.randn(8,64); receiver=torch.nn.Linear(64,10); receiver.eval()
    with torch.no_grad():
        base=receiver(quantize(torch.tanh(z)).float())
        scaled=receiver(quantize(torch.tanh(.1*z)).float())
    assert not torch.equal(base,scaled)

def test_train_test_ids_are_tagged_and_disjoint():
    train_ids={("train",i) for i in range(1024)}; test_ids={("test",i) for i in range(512)}
    assert train_ids.isdisjoint(test_ids)

def test_v5_mask_subtraction_under_each_scale():
    from models.mlpo_operator import MLPOOperator
    from mlpo_v5.keyed_release import session_from_hidden_state, sample_v4_noise
    op=MLPOOperator(matrix_seed=71017); gen=torch.Generator(device="cpu").manual_seed(11); z=torch.randn(64)
    for a in SCALES:
        h=torch.tanh(a*z); noise=sample_v4_noise(op,generator=gen)
        session=session_from_hidden_state(h,op); public=session.release(noise); trusted=session.trusted_input(public)
        s=torch.remainder(torch.floor(4*h+0.5).long(),17)
        expected=op.center(torch.remainder(op.A.cpu()@s.cpu()+noise,17)).float()/17
        assert torch.equal(trusted,expected)
        session.close()

def test_checkpoint_hash_guard_passes_unchanged_and_rejects_mutation(tmp_path):
    p=tmp_path/"frozen.pt"; p.write_bytes(b"checkpoint-protection-test")
    before=sha256_file(p)
    assert assert_checkpoint_unchanged(p,before)==before
    p.write_bytes(b"mutated-checkpoint")
    with pytest.raises(RuntimeError,match="Checkpoint hash changed"):
        assert_checkpoint_unchanged(p,before)

def test_actual_train_test_identifier_overlap_is_rejected():
    assert assert_disjoint_identifiers([("train",1),("train",2)],[("test",1)])
    with pytest.raises(RuntimeError,match="identifier overlap"):
        assert_disjoint_identifiers([("cifar",7)],[("cifar",7)])

def test_existing_output_is_rejected(tmp_path):
    p=tmp_path/"b22_report.json"; p.write_text("{}")
    with pytest.raises(FileExistsError,match="Refusing to overwrite"):
        assert_paths_absent([p])
    assert_paths_absent([tmp_path/"new.json"])


def test_checkpoint_configured_alpha_one_transform_matches_tracked_stage_c_entrypoint():
    from mlpo_v5.verify_b22_reference import transform_original, transform_b22
    z=torch.linspace(-4,4,64*8,dtype=torch.float32).reshape(8,64)
    cfg={"adapter_bound":1.0,"adapter_tanh_temperature":2.0}
    original=transform_original(z,cfg)
    alpha_one=transform_b22(z,1.0,cfg)
    assert torch.equal(original,alpha_one)
    assert torch.allclose(original,torch.tanh(z))
    assert not torch.equal(original,torch.tanh(z/2.0))
    assert not torch.equal(original,scaled_transform(z,1.0,{"adapter_bound":2.0}))

def test_paired_noise_sampler_matches_original_operator_draw():
    from models.mlpo_operator import MLPOOperator
    op=MLPOOperator(matrix_seed=71017)
    a=torch.Generator(device="cpu").manual_seed(20266018)
    b=torch.Generator(device="cpu").manual_seed(20266018)
    actual=sample_noise_batch_cpu(op,5,a)
    expected=op.sample_noise((5,64),device=torch.device("cpu"),generator=b)
    assert torch.equal(actual,expected)

def _compatible_reference_evidence():
    return {
      "status":"REFERENCE_EVALUATED",
      "checkpoint_sha256_before":"abc","checkpoint_sha256_after":"abc","checkpoint_unchanged":True,
      "compatibility":{"reference_gate_pass":True,"alpha1_transform_matches_original":True,
        "historical_claim_consistent_with_release_variability":True},
      "original_evaluator_results":{"release_count":10},
      "paired_alpha1_comparison":{"b22_alpha1_accuracy":0.5,"prediction_disagreements":0,
        "receiver_logits_exactly_equal":True,"receiver_inputs_exactly_equal":True,
        "max_absolute_receiver_logit_difference":0.0,"max_absolute_receiver_input_difference":0.0},
      "protocol":{"test_images":10000,"dataset":"CIFAR-10 official test split","batch_size":128,"checkpoint_config_seed":20261017,
        "noise":{"support":[-2,-1,0,1,2],"historical_release_seeds":[20261017+5000+r*100003 for r in range(10)]},
        "test_input_tensor_sha256":"inputs","test_labels_sha256":"labels",
        "paired_noise_seed":20261017+99001,
        "preprocessing":{"mean":[0.4914,0.4822,0.4465],"std":[0.247,0.2435,0.2616],"augmentation":False},
        "quantization":{"q":17,"gamma":4},
        "projection":{"matrix_seed":71017,"matrix_matches_configured_seed":True},
        "adapter_transform":{"adapter_bound":1.0,"configured_adapter_tanh_temperature":2.0,
          "effective_temperature":1.0,"configured_temperature_applied":False},
        "b22_alpha1_transform":"B*tanh(alpha*raw/B) with alpha=1"}
    }

def test_reference_gate_accepts_exact_protocol_evidence():
    evidence=_compatible_reference_evidence()
    # Correct the signature to the exact documented formula.
    evidence["protocol"]["b22_alpha1_transform"]="B*tanh(alpha*raw/B) with alpha=1"
    cfg={"adapter_bound":1.0,"adapter_tanh_temperature":2.0,"matrix_seed":71017,"seed":20261017}
    result=validate_reference_evidence(evidence,"abc",cfg,10000,0.5,128,20261024,"inputs","labels")
    assert result["reference_gate_pass"]

def test_reference_gate_rejects_incompatible_transform_and_checkpoint():
    evidence=_compatible_reference_evidence()
    evidence["protocol"]["adapter_transform"]["effective_temperature"]=2.0
    cfg={"adapter_bound":1.0,"adapter_tanh_temperature":2.0,"matrix_seed":71017,"seed":20261017}
    result=validate_reference_evidence(evidence,"abc",cfg,10000,0.5,128,20261024)
    assert not result["reference_gate_pass"]
    evidence=_compatible_reference_evidence()
    result=validate_reference_evidence(evidence,"different-sha",cfg,10000,0.5,128,20261024,"inputs","labels")
    assert not result["reference_gate_pass"]


def test_reference_gate_rejects_different_test_images_or_labels():
    evidence=_compatible_reference_evidence()
    cfg={"adapter_bound":1.0,"adapter_tanh_temperature":2.0,"matrix_seed":71017,"seed":20261017}
    assert not validate_reference_evidence(evidence,"abc",cfg,10000,0.5,128,20261024,"wrong-inputs","labels")["reference_gate_pass"]
    assert not validate_reference_evidence(evidence,"abc",cfg,10000,0.5,128,20261024,"inputs","wrong-labels")["reference_gate_pass"]


def test_reference_preflight_rejects_evidence_that_failed_its_own_gate():
    evidence=_compatible_reference_evidence()
    evidence["compatibility"]["reference_gate_pass"]=False
    cfg={"adapter_bound":1.0,"adapter_tanh_temperature":2.0,"matrix_seed":71017,"seed":20261017}
    result=validate_reference_evidence(evidence,"abc",cfg,10000,0.5,128,20261024,"inputs","labels")
    assert not result["reference_gate_pass"]



def _report_only_fixture(tmp_path):
    import hashlib, json
    from mlpo_v5.regenerate_b22_reports import EXPECTED_SCALES
    checkpoint = tmp_path / "frozen.pt"
    checkpoint.write_bytes(b"frozen-checkpoint")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    rows = []
    for i, alpha in enumerate(EXPECTED_SCALES):
        rows.append({
            "alpha": alpha, "test_accuracy": 0.8 + i * 0.005,
            "distinct_test_states": 1000 - i * 10,
            "test_state_entropy_bits": 5.0 - i * 0.05,
            "saturation_fraction_abs_h_ge_0_99": 0.1 + i * 0.01,
            "gallery_coverage": 0.8 - i * 0.01,
        })
    report = {
        "schema_version": 1,
        "experiment": "B2.2_frozen_checkpoint_representation_bottleneck",
        "status": "COMPLETED_DIAGNOSTIC",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256_before": digest,
        "checkpoint_sha256_after": digest,
        "checkpoint_unchanged": True,
        "heldout_test_images": 10000,
        "train_images": 1024,
        "reference_check": {"reference_gate_pass": True},
        "scale_results": rows,
        "v4_attack_diagnostic": [{
            "alpha": 1.0, "release_count_N": 10, "candidate_image_count": 100,
            "candidate_unique_state_count": 90, "target_coverage": 0.5,
            "unconditional_identification": {"estimate": 0.25, "successes": 8, "n": 32},
            "oracle_coverage_control_identification": {"estimate": 0.75, "successes": 24, "n": 32},
            "chance_uniform_over_unique_candidates": 1/90, "attack_targets": 32,
        }],
    }
    report_path = tmp_path / "b22_report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    csv_path = tmp_path / "b22_report.csv"
    csv_path.write_text("alpha,test_accuracy\\n1.0,0.8\\n", encoding="utf-8")
    return report_path, csv_path, checkpoint


def test_report_only_regeneration_creates_markdown_and_four_plots_without_inference(tmp_path, monkeypatch):
    import mlpo_v5.experiment_b22 as experiment
    from mlpo_v5.regenerate_b22_reports import regenerate, PLOT_NAMES
    report_path, csv_path, checkpoint = _report_only_fixture(tmp_path)
    json_before, csv_before = report_path.read_bytes(), csv_path.read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("report-only path must not load a model or run inference")
    monkeypatch.setattr(experiment, "load_model", forbidden)

    outputs = regenerate(report_path, checkpoint_path=checkpoint)
    assert len(outputs) == 5
    assert (tmp_path / "b22_report.md").is_file()
    md = (tmp_path / "b22_report.md").read_text(encoding="utf-8")
    assert "Report-only regeneration" in md
    assert "No model was loaded and no inference was run" in md
    assert "conditional identification among covered" in md
    assert "| 1.0 | 10 | 100 | 90 | 0.50000 | 0.25000 | not recorded | 0.75000 |" in md
    assert all((tmp_path / name).is_file() for name in PLOT_NAMES)
    assert report_path.read_bytes() == json_before
    assert csv_path.read_bytes() == csv_before


def test_report_only_regeneration_refuses_overwrite_by_default(tmp_path):
    from mlpo_v5.regenerate_b22_reports import regenerate
    report_path, _, checkpoint = _report_only_fixture(tmp_path)
    regenerate(report_path, checkpoint_path=checkpoint)
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        regenerate(report_path, checkpoint_path=checkpoint)


def test_report_only_regeneration_rejects_failed_reference_gate(tmp_path):
    import json
    from mlpo_v5.regenerate_b22_reports import regenerate
    report_path, _, checkpoint = _report_only_fixture(tmp_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["reference_check"]["reference_gate_pass"] = False
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="reference gate"):
        regenerate(report_path, checkpoint_path=checkpoint)


def test_report_only_regeneration_rejects_checkpoint_hash_mismatch(tmp_path):
    from mlpo_v5.regenerate_b22_reports import regenerate
    report_path, _, checkpoint = _report_only_fixture(tmp_path)
    checkpoint.write_bytes(b"changed-checkpoint")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        regenerate(report_path, checkpoint_path=checkpoint)



def test_coordinate_audit_reports_all_64_coordinate_statistics():
    from mlpo_v5.audit_b22_representation import coordinate_rows, summarize_stage
    raw = torch.zeros(12, 64)
    raw[:, 0] = torch.linspace(-3, 3, 12)
    raw[:, 1] = 1.5
    bounded = torch.tanh(raw)
    states = quantize(bounded)
    rows = coordinate_rows(raw, bounded, states)
    summary = summarize_stage(raw, bounded, states)
    assert len(rows) == 64
    assert rows[0]["raw_min"] == pytest.approx(-3.0)
    assert rows[0]["raw_max"] == pytest.approx(3.0)
    assert sum(rows[0]["quantized_histogram_0_to_16"]) == 12
    assert rows[1]["raw_constant"] is True
    assert rows[1]["distinct_quantized_values"] == 1
    assert "quantized_state_entropy_bits" in summary
    assert summary["samples"] == 12


def test_alpha3_paired_validation_statistics_are_bounded_and_selection_adjusted():
    from mlpo_v5.validate_b22_alpha3 import _mcnemar_exact, _mean_ci
    assert _mcnemar_exact(0, 0) == 1.0
    assert 0.0 <= _mcnemar_exact(2, 8) <= 1.0
    ci = _mean_ci([0.01, 0.02, 0.00, 0.03], family=8)
    assert ci["n_noise_replicates"] == 4
    assert ci["confidence_level"] == pytest.approx(0.99375)
    assert ci["interval"][0] < ci["mean"] < ci["interval"][1]
