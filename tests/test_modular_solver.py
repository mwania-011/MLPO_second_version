"""Small synthetic correctness tests for the optional bounded modular solver."""
import numpy as np
import pytest

z3 = pytest.importorskip("z3")
from security_evaluation.modular_solver import solve_bounded_modular


def test_solver_finds_valid_witness_for_known_synthetic_instance():
    q=17
    A=np.array([[1,2],[3,4],[5,6],[7,8]],dtype=np.int64)
    true_state=np.array([4,7],dtype=np.int64)
    true_error=np.array([-2,1,0,2],dtype=np.int64)
    y=(A @ true_state + true_error) % q
    result=solve_bounded_modular(A,y,q=q,noise_values=(-2,-1,0,1,2),timeout_ms=5000,rlimit=500000)
    assert result["status"]=="SAT", result
    witness=np.asarray(result["state"],dtype=np.int64)
    errors=np.asarray(result["error_witness"],dtype=np.int64)
    assert witness.shape==(2,)
    assert errors.shape==(4,)
    assert np.all((witness>=0)&(witness<q))
    assert set(errors.tolist()).issubset({-2,-1,0,1,2})
    assert np.array_equal((A @ witness + errors) % q,y)
    # The known planted assignment is itself a valid solution; do not assume uniqueness.
    assert np.array_equal((A @ true_state + true_error) % q,y)


def test_solver_rejects_malformed_matrix_observation_dimensions():
    with pytest.raises(ValueError,match="one row per observation"):
        solve_bounded_modular(np.zeros((2,3),dtype=np.int64),np.zeros(1,dtype=np.int64))
