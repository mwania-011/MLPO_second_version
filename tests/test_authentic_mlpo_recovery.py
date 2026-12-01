import unittest
import torch

from scripts.verified_recovery.authentic_mlpo import (
    build_authentic_mlpo,
    adapter_representation,
    forward_with_observation,
)


class TestAuthenticMLPO(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(20261017)
        cls.model = build_authentic_mlpo().eval()
        cls.images = torch.randn(2, 3, 32, 32)

    def test_architecture_shapes(self):
        with torch.no_grad():
            h = adapter_representation(
                self.model, self.images
            )
        self.assertEqual(tuple(h.shape), (2, 64))

    def test_temperature_two(self):
        with torch.no_grad():
            raw = self.model.adapter(
                self.model.encoder(self.images)
            )
            actual = adapter_representation(
                self.model, self.images
            )
            expected = torch.tanh(raw / 2.0)

        self.assertTrue(
            torch.allclose(actual, expected, atol=1e-7)
        )

    def test_original_modular_parameters(self):
        operator = self.model.operator

        self.assertEqual(operator.q, 17)
        self.assertEqual(operator.gamma, 4)
        self.assertEqual(tuple(operator.A.shape), (64, 64))
        self.assertEqual(operator.A.dtype, torch.int64)

    def test_exact_forward_consistency(self):
        with torch.no_grad():
            h = adapter_representation(
                self.model, self.images
            )

            g1 = torch.Generator().manual_seed(71017)
            g2 = torch.Generator().manual_seed(71017)

            exact = self.model.operator.exact_forward(
                h, generator=g1
            )
            actual = self.model.operator(
                h, generator=g2
            )

        self.assertTrue(torch.equal(exact, actual))

    def test_receiver_consistency(self):
        with torch.no_grad():
            g = torch.Generator().manual_seed(71017)
            logits, z = forward_with_observation(
                self.model,
                self.images,
                noise_generator=g,
            )

        self.assertEqual(tuple(logits.shape), (2, 10))
        self.assertEqual(tuple(z.shape), (2, 64))
        self.assertTrue(
            torch.equal(logits, self.model.receiver(z))
        )


if __name__ == "__main__":
    unittest.main()
