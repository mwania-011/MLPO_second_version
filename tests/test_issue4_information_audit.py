import torch
from mlpo_v5.keyed_release import StateMaskSession, center_modular

def test_authorized_unmask_exactly_recovers_noisy_projection():
    q=17
    A=torch.arange(64*64,dtype=torch.int64).reshape(64,64).remainder(q)
    state=torch.arange(64,dtype=torch.int64).remainder(q)
    noise=torch.arange(64,dtype=torch.int64).remainder(5)-2
    projection=torch.remainder(A @ state,q)
    expected=center_modular(projection+noise,q).float()/q
    session=StateMaskSession(state,A,q)
    public=session.release(noise)
    actual=session.trusted_input(public)
    assert torch.equal(expected,actual)
    session.close()

def test_session_rejects_use_after_close():
    A=torch.eye(64,dtype=torch.int64)
    state=torch.zeros(64,dtype=torch.int64)
    session=StateMaskSession(state,A,17)
    session.close()
    try:
        session.release(torch.zeros(64,dtype=torch.int64))
    except RuntimeError:
        return
    raise AssertionError("Closed mask session must reject release")
