import torch
from mlpo_v5.gallery_quantization_audit import state_frequency,coverage_mask,conditional_accuracy,wilson,quantize_states,quantization_audit

def test_duplicate_states_are_counted_not_deduplicated():
 x=torch.tensor([[1,2],[1,2],[3,4],[1,2]])
 s=state_frequency(x)
 assert s["sampled_image_count"]==4 and s["unique_state_count"]==2 and s["duplicate_image_count"]==2
 assert s["most_frequent_states"][0]["count"]==3

def test_exact_coverage_membership():
 g=torch.tensor([[1,2],[1,2],[3,4]])
 t=torch.tensor([[1,2],[9,9],[3,4]])
 assert coverage_mask(g,t)==[True,False,True]

def test_conditional_denominator_and_out_of_gallery():
 m=conditional_accuracy([True,False,False,False],[True,True,False,False])
 assert m["unconditional_identification"]["n"]==4
 assert m["conditional_on_target_state_present"]["n"]==2
 assert m["conditional_on_target_state_present"]["successes"]==1
 assert m["uncovered_target_count"]==2 and m["target_out_of_gallery"]["n"]==4

def test_wilson_zero_trials_and_bounds():
 assert wilson(0,0)["ci95"]==[None,None]
 x=wilson(57,64)
 assert x["estimate"]==57/64 and x["ci95"][0]<x["estimate"]<x["ci95"][1]

def test_v4_quantization_rounding_and_shape():
 h=torch.zeros((2,64)); h[0,0]=-.125; h[1,0]=.125
 s=quantize_states(h)
 assert s.shape==(2,64) and s[0,0].item()==0 and s[1,0].item()==1

def test_audit_pre_and_post_uniqueness():
 raw=torch.zeros((3,64)); raw[1,0]=.1; raw[2,0]=.2
 s=quantize_states(raw)
 a=quantization_audit(raw,raw,s,2.0)
 assert a["prequantization_unique_raw_vectors"]==3
 assert a["postquantization_unique_states"]<=3 and len(a["per_coordinate"])==64
 assert len(a["per_coordinate"][0]["quantized_histogram_0_to_16"])==17

def test_zero_covered_targets_has_null_conditional_accuracy():
 m=conditional_accuracy([False,False,False],[False,False,False])
 assert m["covered_target_count"]==0
 assert m["conditional_on_target_state_present"]["n"]==0
 assert m["conditional_on_target_state_present"]["estimate"] is None
 assert m["conditional_on_target_state_present"]["ci95"]==[None,None]
