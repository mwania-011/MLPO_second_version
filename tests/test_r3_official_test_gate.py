"""Source-level safety regression: R3 must never enter official test during validation."""
import ast
from pathlib import Path

def test_validation_only_returns_before_test_evaluation():
    path=Path(__file__).resolve().parents[1]/"scripts"/"run_reconstruction_r3.py"
    source=path.read_text(encoding="utf-8")
    ast.parse(source)
    assert "if args.execute_training and not args.validation_only:" in source
    assert 'official-test evaluation is LOCKED' in source
    assert 'if args.validation_only:' in source
    assert 'VALIDATION_COMPLETE_OFFICIAL_TEST_LOCKED' in source
    assert source.index('if args.validation_only:') < source.index('test_images = torch.as_tensor(ch0["test_images"])')
    assert source.index('raise RuntimeError("official-test evaluation remains LOCKED")') < source.index('test_images = torch.as_tensor(ch0["test_images"])')

def test_no_early_test_ids_read_in_runner():
    source=(Path(__file__).resolve().parents[1]/"scripts"/"run_reconstruction_r3.py").read_text()
    pre=source.split('if args.validation_only:',1)[0]
    assert '["test_ids"]' not in pre
    assert '["test_obs"]' not in pre
    assert '["test_images"]' not in pre
