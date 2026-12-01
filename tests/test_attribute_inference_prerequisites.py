"""Sensitive-attribute prerequisites are explicit and fail closed."""
from security_evaluation.attribute_inference import run_attribute_inference


def test_celeba_attribute_attack_requires_license_review_before_data_access():
    result=run_attribute_inference({"attribute_dataset":"celeba","attribute_license_reviewed":False},device="cpu")
    assert result["status"]=="BLOCKED"
    assert "non-commercial research use only" in result["reason"]
    assert result["official_terms_url"].startswith("https://")


def test_celeba_attribute_attack_blocks_without_compatible_target_checkpoints():
    result=run_attribute_inference({"attribute_dataset":"celeba","attribute_license_reviewed":True},device="cpu")
    assert result["status"]=="BLOCKED"
    assert "target Stage A checkpoint" in result["reason"]
