"""Bounded-error modular feasibility attack (optional z3-solver dependency).

The solver receives only public A/q/noise support and released residues y. It never
receives the true state or sampled error. A SAT result is a feasible witness, not
a uniqueness certificate; state correctness is evaluated separately by the caller.
"""
from __future__ import annotations
import time
import numpy as np


def solve_bounded_modular(A, y, q=17, noise_values=(-2,-1,0,1,2),
                         timeout_ms=1000, rlimit=100000):
    started=time.perf_counter()
    try:
        import z3
    except ImportError:
        return {"status":"BLOCKED","reason":"Optional dependency z3-solver is not installed.",
                "runtime_seconds":time.perf_counter()-started}
    a=np.asarray(A,dtype=np.int64); obs=np.asarray(y,dtype=np.int64).reshape(-1)
    if a.ndim!=2 or a.shape[0]!=len(obs):
        raise ValueError("A must be 2-D with one row per observation coordinate")
    if q<2 or timeout_ms<1 or rlimit<1 or not noise_values:
        raise ValueError("q, time/resource budgets, and noise support must be valid")
    m,k=a.shape
    if np.any(a<0) or np.any(a>=q) or np.any(obs<0) or np.any(obs>=q):
        raise ValueError("A and y must contain canonical residues in [0,q)")
    if len(set(int(v) for v in noise_values))!=len(noise_values):
        raise ValueError("noise support must not contain duplicate values")
    solver=z3.Solver()
    solver.set(timeout=int(timeout_ms),rlimit=int(rlimit))
    state=[z3.Int(f"mlpo_state_{j}") for j in range(k)]
    for s in state: solver.add(s>=0,s<q)
    errors=[z3.Int(f"mlpo_error_{i}") for i in range(m)]
    for e in errors: solver.add(z3.Or(*[e==int(v) for v in noise_values]))
    for i in range(m):
        linear=sum(int(a[i,j])*state[j] for j in range(k))+errors[i]
        # Integer quotient makes the modular relation exact, not floating-point.
        quotient=z3.Int(f"mlpo_quotient_{i}")
        solver.add(linear-int(obs[i])==int(q)*quotient)
    result=solver.check()
    elapsed=time.perf_counter()-started
    if result==z3.sat:
        model=solver.model()
        return {"status":"SAT","state":[model.eval(s).as_long() for s in state],
                "error_witness":[model.eval(e).as_long() for e in errors],
                "runtime_seconds":elapsed,"timeout_ms":int(timeout_ms),"rlimit":int(rlimit),
                "interpretation":"One feasible state/error witness; not proof of uniqueness or exact recovery."}
    if result==z3.unsat:
        return {"status":"UNSAT","runtime_seconds":elapsed,"timeout_ms":int(timeout_ms),"rlimit":int(rlimit),
                "interpretation":"No state/error assignment satisfies the encoded constraints; check the model and support."}
    return {"status":"TIMEOUT_OR_UNKNOWN","reason":solver.reason_unknown(),"runtime_seconds":elapsed,
            "timeout_ms":int(timeout_ms),"rlimit":int(rlimit),
            "interpretation":"Solver did not establish SAT or UNSAT; this is not evidence of attack resistance."}
