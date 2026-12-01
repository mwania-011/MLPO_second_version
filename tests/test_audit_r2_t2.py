"""CPU-only regression tests for the read-only R2/T2 audit."""
import hashlib
import numpy as np
import pytest
import torch
from security_evaluation.audit_r2_t2 import (
    EXPECTED_CHECKPOINT_SHA256, controlled_checks, sha256, verify_bundle_report, audit,
)
from security_evaluation.observation_export_r2 import ADAPTER_TRANSFORM, OPERATOR_SPEC
from security_evaluation.reconstruction_r2 import CHANNELS
from training.data import MEAN, STD

def _fixtures():
    channels={}
    for name in CHANNELS:
        channel={}
        for split, prefix in [('train','cifar10_train'),('val','cifar10_train'),('test','cifar10_test')]:
            id_num={'train':0,'val':1,'test':0}[split]
            channel[f'{split}_ids']=np.asarray([f'{prefix}:{id_num}'])
            channel[f'{split}_images']=torch.zeros(1,3,32,32)
            channel[f'{split}_obs']=torch.zeros(1,10 if name=='receiver_logits' else 64)
        channels[name]=channel
    bundle={'schema':'mlpo-reconstruction-r2-observation-bundle-v1','channels':channels,
            'provenance':{'protected_checkpoint_sha256':EXPECTED_CHECKPOINT_SHA256,
                'adapter_transform':ADAPTER_TRANSFORM,'operator':OPERATOR_SPEC,
                'model_input_normalization':{'mean':list(MEAN),'std':list(STD)}}}
    report={'schema':'mlpo-v5-authorized-utility-t2-v1','status':'PASS','test_images':10000,
        'checkpoint_sha256_before':EXPECTED_CHECKPOINT_SHA256,
        'checkpoint_sha256_after':EXPECTED_CHECKPOINT_SHA256,
        'adapter_transform':ADAPTER_TRANSFORM,'operator_spec':OPERATOR_SPEC,
        'checkpoint_config':{'matrix_seed':71017,'adapter_bound':1.0,'adapter_tanh_temperature':2.0},
        'receiver_inputs_bitwise_equal':10000,'receiver_logits_bitwise_equal':10000,
        'prediction_disagreements':0,'max_receiver_input_difference':0.0,'max_logit_difference':0.0}
    return bundle,report

def test_controlled_matched_state_and_noise():
    assert all(controlled_checks().values())

def test_synthetic_artifact_contract():
    bundle, report=_fixtures()
    assert verify_bundle_report(bundle, report, EXPECTED_CHECKPOINT_SHA256)['channel_count']==5

def test_reject_mismatched_compromised_channel():
    bundle, report=_fixtures()
    bundle['channels']['v5_compromised']['test_obs'][0,0] = 1
    with pytest.raises(AssertionError, match='compromised'):
        verify_bundle_report(bundle,report,EXPECTED_CHECKPOINT_SHA256)

def test_reject_changed_checkpoint_and_normalization():
    bundle,report=_fixtures()
    report['checkpoint_sha256_after']='0'*64
    with pytest.raises(AssertionError,match='checkpoint_sha256_after'):
        verify_bundle_report(bundle,report,EXPECTED_CHECKPOINT_SHA256)
    bundle,report=_fixtures()
    bundle['provenance']['model_input_normalization']['mean'][0] += 0.01
    with pytest.raises(AssertionError,match='normalization'):
        verify_bundle_report(bundle,report,EXPECTED_CHECKPOINT_SHA256)

def test_sha256_read_only(tmp_path):
    path=tmp_path/'data'
    payload=b'frozen bytes'
    path.write_bytes(payload)
    assert sha256(path)==hashlib.sha256(payload).hexdigest()
    assert path.read_bytes()==payload

def test_missing_artifacts_are_inconclusive(tmp_path):
    result=audit(tmp_path/'missing.pt',tmp_path/'missing2.pt',tmp_path/'missing.json')
    assert result['verdict']=='INCONCLUSIVE'
