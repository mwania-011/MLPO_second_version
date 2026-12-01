import os
import json
import unittest

class TestArtifactProvenance(unittest.TestCase):
    def test_artifacts_exist_or_can_be_validated(self):
        for dataset in ['cifar10', 'svhn']:
            path = f'artifacts/measured_results_{dataset}.json'
            if os.path.exists(path):
                with open(path, 'r') as f:
                    data = json.load(f)
                self.assertIn('methods', data)
                self.assertIn('mlpo_proposed', data['methods'])

if __name__ == '__main__':
    unittest.main()
