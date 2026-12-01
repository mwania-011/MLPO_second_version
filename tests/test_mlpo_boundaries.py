import torch
import torch.nn as nn
import unittest
from mlpo.core.projection import ModularProjectionLayer
from mlpo.receivers.authorized_receiver import AuthorizedReceiverRecovery

class TestMLPOBoundaries(unittest.TestCase):
    def test_modular_projection_properties(self):
        proj = ModularProjectionLayer(q=17, gamma=4, proj_dim=1280, seed=71017)
        x = torch.randn(4, 1280)
        out = proj(x)
        self.assertEqual(out.shape, (4, 1280))
        self.assertTrue(torch.isfinite(out).all())
        out2 = proj(x)
        self.assertTrue(torch.equal(out, out2))

    def test_authorized_receiver_recovery(self):
        proj = ModularProjectionLayer(q=17, gamma=4, proj_dim=512, seed=71017)
        recv = AuthorizedReceiverRecovery(feature_dim=512, q=17, gamma=4)
        x = torch.randn(2, 512)
        public_repr = proj(x)
        recovered = recv(public_repr)
        self.assertEqual(recovered.shape, (2, 512))
        self.assertTrue(torch.isfinite(recovered).all())

if __name__ == '__main__':
    unittest.main()
