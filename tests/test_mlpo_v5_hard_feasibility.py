import numpy as np
from scripts.mlpo_v5_hard_feasibility import solve_feasibility

def test_feasible():
    h=np.repeat(np.eye(10,dtype=np.int64)*5,2,axis=0)
    r=solve_feasibility(h,target=50,total_tolerance=0,class_tolerance=0,time_limit=20)
    assert r["status"]=="FEASIBLE"
    assert r["validation_class_counts"]==[5]*10

def test_proven_infeasible():
    h=np.zeros((2,10),dtype=np.int64)
    h[0,0]=20
    h[1,1]=20
    r=solve_feasibility(h,target=20,total_tolerance=0,class_tolerance=0,time_limit=20)
    assert r["status"]=="PROVEN_INFEASIBLE"
