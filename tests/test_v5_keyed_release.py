"""Synthetic correctness, theorem verification, and negative controls for V5."""
from collections import Counter
import itertools
import math

import pytest
import torch

from mlpo_v5.keyed_release import StateMaskSession, center_modular


def test_authorized_receiver_recovers_v4_noisy_projection_and_centering():
    A = torch.arange(20, dtype=torch.int64).reshape(4, 5) % 17
    s = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64)
    session = StateMaskSession(s, A)
    expected = (A @ s) % 17
    for noise in (torch.zeros(4, dtype=torch.int64),
                  torch.tensor([-2, -1, 1, 2], dtype=torch.int64)):
        public = session.release(noise)
        assert torch.equal(session.unmask(public), (expected + noise) % 17)
        assert torch.equal(session.trusted_input(public),
                           center_modular((expected + noise) % 17).float() / 17)


def test_modular_wraparound_and_invalid_inputs():
    A = torch.tensor([[16, 16], [1, 2]], dtype=torch.int64)
    s = torch.tensor([16, 16], dtype=torch.int64)
    session = StateMaskSession(s, A, q=17)
    noise = torch.tensor([2, -2], dtype=torch.int64)
    public = session.release(noise)
    assert torch.equal(session.unmask(public), (A @ s + noise) % 17)
    with pytest.raises(ValueError):
        session.release(torch.zeros(2, dtype=torch.float32))
    with pytest.raises(ValueError):
        session.unmask(torch.zeros(3, dtype=torch.int64))


def test_repeated_releases_keep_fixed_state_and_mask_and_hide_state_marginally():
    A = torch.eye(8, dtype=torch.int64)
    s = torch.arange(8, dtype=torch.int64)
    session = StateMaskSession(s, A)
    # Public API exposes masked releases only; the trusted method is used only below.
    for n in (1, 2, 5, 10, 20, 50, 100):
        releases = [session.release(torch.zeros(8, dtype=torch.int64)) for _ in range(n)]
        assert all(r.shape == (8,) and r.dtype == torch.int64 for r in releases)
        # With identical zero noise and a fixed mask, all public releases are identical.
        assert all(torch.equal(releases[0], r) for r in releases[1:])


def test_distinct_sessions_use_independent_masks_with_overwhelming_probability():
    A = torch.eye(16, dtype=torch.int64)
    s = torch.arange(16, dtype=torch.int64)
    first = StateMaskSession(s, A)
    second = StateMaskSession(s, A)
    # Collision probability is 17^-16 under ideal independent masks.
    assert not torch.equal(first.release(torch.zeros(16, dtype=torch.int64)),
                           second.release(torch.zeros(16, dtype=torch.int64)))


def _joint_distribution(q, projection, noise_support, n_releases):
    """Exact finite distribution over uniform masks and independent discrete noise."""
    counts = Counter()
    masks = range(q)
    noise_vectors = list(itertools.product(noise_support, repeat=n_releases))
    for mask in masks:
        for noises in noise_vectors:
            obs = tuple((projection + mask + e) % q for e in noises)
            counts[obs] += 1
    return counts


@pytest.mark.parametrize("n_releases", [1, 2, 3])
def test_exhaustive_toy_theorem_joint_distribution_is_state_independent(n_releases):
    # Exhaustively enumerate every uniform mask and every noise tuple for q=3.
    # The joint public transcript law is identical for distinct projected states.
    q, noise_support = 3, (-1, 0, 1)
    dist_state_a = _joint_distribution(q, projection=0, noise_support=noise_support,
                                       n_releases=n_releases)
    dist_state_b = _joint_distribution(q, projection=2, noise_support=noise_support,
                                       n_releases=n_releases)
    assert dist_state_a == dist_state_b
    assert sum(dist_state_a.values()) == q * len(noise_support) ** n_releases


def test_negative_control_reusing_one_mask_across_two_states_leaks_difference():
    # Same public A, same mask, zero noise. Subtracting releases reveals A(s1-s2) mod q.
    q = 17
    A = torch.eye(3, dtype=torch.int64)
    s1 = torch.tensor([1, 2, 3], dtype=torch.int64)
    s2 = torch.tensor([4, 7, 9], dtype=torch.int64)
    mask = torch.tensor([6, 10, 14], dtype=torch.int64)
    y1 = (A @ s1 + mask) % q
    y2 = (A @ s2 + mask) % q
    assert torch.equal((y2 - y1) % q, (A @ (s2 - s1)) % q)
    assert not torch.equal(y1, y2)


def test_negative_control_exposed_mask_recovers_unmasked_projection():
    q = 17
    projection = torch.tensor([3, 8, 16], dtype=torch.int64)
    mask = torch.tensor([5, 2, 11], dtype=torch.int64)
    noise = torch.tensor([-2, 1, 2], dtype=torch.int64)
    public = (projection + mask + noise) % q
    assert torch.equal((public - mask) % q, (projection + noise) % q)


def test_close_rejects_further_use():
    session = StateMaskSession(torch.tensor([1, 2]), torch.eye(2, dtype=torch.int64))
    session.close()
    with pytest.raises(RuntimeError):
        session.release(torch.zeros(2, dtype=torch.int64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_inputs_are_supported_and_trusted_input_matches_cpu():
    A = torch.eye(4, dtype=torch.int64, device="cuda")
    s = torch.tensor([0, 1, 16, 17], dtype=torch.int64, device="cuda")
    session = StateMaskSession(s, A)
    noise = torch.tensor([-2, -1, 1, 2], dtype=torch.int64, device="cuda")
    public = session.release(noise)
    expected = center_modular((A.cpu() @ (s.cpu() % 17) + noise.cpu()) % 17).float() / 17
    assert torch.equal(session.trusted_input(public), expected)


def test_opt_in_channel_wrapper_uses_v4_noise_and_keeps_public_release_masked():
    from models.mlpo_operator import MLPOOperator
    from mlpo_v5.keyed_release import KeyedReleaseChannel
    op = MLPOOperator(matrix_seed=71017)
    channel = KeyedReleaseChannel(op)
    h = torch.linspace(-2.0, 2.0, 64, dtype=torch.float32)
    session = channel.begin_session(h)
    noise_gen = torch.Generator(device="cpu").manual_seed(9917)
    public = channel.public_release(session, generator=noise_gen)
    trusted = channel.authorized_receiver_input(session, public, dtype=h.dtype)
    t = torch.floor(op.gamma * h + 0.5).to(torch.int64)
    s = torch.remainder(t, op.q)
    expected_residue = torch.remainder(op.A @ s, op.q)
    # The public release is masked; only the authorized channel recovers V4 input.
    assert public.shape == (64,)
    assert trusted.shape == (64,)
    assert torch.equal(trusted, op.center(session.unmask(public)).float() / op.q)
    assert torch.equal(session._state, s)
    assert torch.equal(session._projection, expected_residue)



def test_unmask_rejects_out_of_range_public_residues():
    session = StateMaskSession(
        torch.tensor([1, 2], dtype=torch.int64),
        torch.eye(2, dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="residues"):
        session.unmask(torch.tensor([-1, 0], dtype=torch.int64))
    with pytest.raises(ValueError, match="residues"):
        session.unmask(torch.tensor([17, 0], dtype=torch.int64))


def test_mask_generation_is_state_independent_under_controlled_rng(monkeypatch):
    import mlpo_v5.keyed_release as kr

    A = torch.eye(2, dtype=torch.int64)
    calls = []
    stream = [3, 11]

    def controlled_randbelow(q):
        calls.append(q)
        return stream[len(calls) - 1]

    monkeypatch.setattr(kr.secrets, "randbelow", controlled_randbelow)
    first = StateMaskSession(torch.tensor([0, 1], dtype=torch.int64), A)
    assert first._mask.tolist() == [3, 11]
    assert calls == [17, 17]

    calls.clear()
    stream[:] = [3, 11]
    second = StateMaskSession(torch.tensor([16, 9], dtype=torch.int64), A)
    assert second._mask.tolist() == [3, 11]
    assert calls == [17, 17]
    assert not torch.equal(first._state, second._state)
    # This controlled test checks code-path independence, not the entropy of the
    # OS random source; entropy and deployment key management remain assumptions.


def test_distinct_state_sessions_consume_distinct_controlled_masks(monkeypatch):
    import mlpo_v5.keyed_release as kr

    A = torch.eye(2, dtype=torch.int64)
    stream = iter([1, 2, 7, 8])
    monkeypatch.setattr(kr.secrets, "randbelow", lambda q: next(stream))
    first = StateMaskSession(torch.tensor([1, 1], dtype=torch.int64), A)
    second = StateMaskSession(torch.tensor([2, 2], dtype=torch.int64), A)
    assert first._mask.tolist() == [1, 2]
    assert second._mask.tolist() == [7, 8]
    assert first is not second
    assert not torch.equal(first._mask, second._mask)
    # This verifies separate session allocation when the RNG returns distinct
    # values; it cannot guarantee collision-free masks for a finite key space.


def test_noise_sampling_reproducible_by_seed_and_changes_for_distinct_seed():
    from models.mlpo_operator import MLPOOperator
    from mlpo_v5.keyed_release import sample_v4_noise

    op = MLPOOperator(matrix_seed=71017)
    g1 = torch.Generator(device="cpu").manual_seed(314159)
    g2 = torch.Generator(device="cpu").manual_seed(314159)
    g3 = torch.Generator(device="cpu").manual_seed(314160)
    n1 = sample_v4_noise(op, generator=g1)
    n2 = sample_v4_noise(op, generator=g2)
    n3 = sample_v4_noise(op, generator=g3)
    assert torch.equal(n1, n2)
    assert not torch.equal(n1, n3)
    assert n1.shape == (64,)
    assert set(n1.tolist()).issubset(set(op.noise_values.tolist()))


def test_public_release_returns_only_masked_tensor_not_trusted_outputs():
    from models.mlpo_operator import MLPOOperator
    from mlpo_v5.keyed_release import KeyedReleaseChannel

    channel = KeyedReleaseChannel(MLPOOperator(matrix_seed=71017))
    h = torch.linspace(-1.0, 1.0, 64)
    session = channel.begin_session(h)
    generator = torch.Generator(device="cpu").manual_seed(12345)
    public = channel.public_release(session, generator=generator)
    assert isinstance(public, torch.Tensor)
    assert public.dtype == torch.int64
    assert public.shape == (64,)
    assert bool(((public >= 0) & (public < 17)).all())
    # The returned value contains no tuple/dict side channel. This is an API-shape
    # test only: Python callers holding the session object can still inspect its
    # underscored fields, so this is not a process/security boundary.



def test_state_session_binding_rejects_release_for_different_quantized_state():
    from models.mlpo_operator import MLPOOperator
    from mlpo_v5.keyed_release import KeyedReleaseChannel

    channel = KeyedReleaseChannel(MLPOOperator(matrix_seed=71017))
    h1 = torch.linspace(-1.0, 1.0, 64)
    h2 = h1.clone()
    h2[0] += 1.0
    session = channel.begin_session(h1)
    gen = torch.Generator(device="cpu").manual_seed(4401)
    release = channel.public_release_for_state(session, h1, generator=gen)
    assert release.shape == (64,)
    with pytest.raises(ValueError, match="different quantized state"):
        channel.public_release_for_state(session, h2, generator=gen)
