from pathlib import Path


def test_new_r4_scripts_are_syntactically_valid():
    root = Path(__file__).resolve().parents[1]
    for relative in (
        "scripts/analyze_reconstruction_r3.py",
        "scripts/run_r4_validation_diagnostic.py",
        "scripts/evaluate_r4_privacy_utility.py",
        "scripts/run_r4_gaussian_reconstruction.py",
        "scripts/audit_compromised_equivalence.py",
        "mlpo_v5/checkpoint_utility.py",
    ):
        source = (root / relative).read_text(encoding="utf-8")
        compile(source, relative, "exec")
