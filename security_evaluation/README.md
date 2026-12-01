# MLPO-v4 security validation

This package evaluates existing checkpoints. It does **not** retrain or alter the Stage A/B1/B2/C classifier, the MLPO forward operator, modular arithmetic, noise distribution, or STE. Run it only from the authorized `mlpo-v4-improvements` branch.

## Install and CPU smoke test

From the repository root in PowerShell:

```powershell
git switch mlpo-v4-improvements
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest -q tests
python run_mlpo_security_validation.py --smoke-test
```

The smoke test runs CPU arithmetic, matrix, noise, normalization, and gradient checks without requiring checkpoints or CIFAR-10 downloads. It is not a security experiment and will mark data-dependent experiments NOT_RUN.

## Optional single-release bounded modular solver

The single-release feasibility attack uses Z3 integer constraints for the equation
y = (A s + e) mod q, with each state coordinate in [0,q) and each error coordinate
restricted to the operator's actual discrete support. It receives only public A,
q, the support, and released residues—not the planted state or sampled error.
A SAT answer is one feasible witness, **not** a uniqueness proof. UNSAT is reported
separately. TIMEOUT/UNKNOWN is unresolved and is never treated as evidence of security.

Install the optional dependency before running the solver experiment:

```powershell
python -m pip install -r requirements-security-solver.txt
```

The default configuration limits the solver to 16 test instances, 1,000 ms and
100,000 Z3 resource units per instance. Adjust these budgets only in a copied
configuration. The CI suite installs the optional solver dependency and checks a
small synthetic instance before any full evaluation.

The supplied sufficient-condition expression is also evaluated numerically for
q=17, B=2, m=k=64. The inequality is not satisfied for nonnegative eta.
This failure does not prove uniqueness impossible. The original theorem source and
its full assumptions are not identified in the repository, so its derivation and
applicability remain explicitly unverified.

## Full bounded run

Confirm these local artifacts exist before running:

- `results/seed_20261017/stage_a/best.pt`
- `results_stage_c_adapter_tanh_T2_20261024/seed_20261017/stage_c/best.pt`
- Local CIFAR-10 files under `data/`
- Optionally, `checkpoint_archive/global_multirelease_epoch14/summary.json` and its associated checkpoint

The output directories/results listed in the research brief may be local-only and are not necessarily present in the GitHub checkout. Missing artifacts are reported BLOCKED rather than replaced by guessed data.

```powershell
python run_mlpo_security_validation.py --run --device cuda --config configs/security_validation.json
```

If the CIFAR-10 dataset is not already present and downloading is permitted, explicitly add `--download-data`. CUDA requests fail rather than silently falling back to CPU.

The default run is bounded: up to 512 official test samples for utility, up to 256 targets for candidate testing, candidate sets of at most 50, 128 inputs with up to 100 repeated releases, and a reconstruction attacker trained on up to 2,048 CIFAR-10 training examples with 512 disjoint validation examples. Two reconstruction interfaces are trained under three independent attacker seeds for three epochs each. These are attacker-only training runs, not classifier training. Adjust budgets in a copied config before launching if needed.

## Resume and artifact policy

```powershell
python run_mlpo_security_validation.py --resume --device cuda --config configs/security_validation.json
```

Resume selects the latest full run containing `run_state.json` and requires the same canonical configuration hash. Existing result files are opened exclusively and never overwritten. Each result has an immutable SHA-256 sidecar; resume verifies both the configuration hash and the exact result-file hash before skipping it. Completed, failed, and blocked result artifacts are immutable for that run. If a blocked prerequisite becomes available or a failed experiment needs a clean rerun, use `--run` to create a new timestamped output directory instead of overwriting the earlier record.

## Outputs

Each run is written to a new directory under `results_security_validation/run_YYYYMMDD_HHMMSS/`. The pipeline produces the requested JSON artifacts, `research_summary.md`, `ieee_results_tables.tex`, and plots when the corresponding empirical data exist. It also records checkpoint SHA-256 hashes, configuration hash, environment, experiment statuses, and explicit blocked reasons.

## Interpretation and limitations

- Candidate likelihood ranking assumes the true target is inserted into the candidate set. It is candidate identification, not general-purpose exact-state inversion.
- Repeated-release maximum-likelihood estimation uses independent noise draws for the same underlying state. Release count is not an independent training-seed count.
- A generic single-release bounded-error modular solver is BLOCKED unless a verified solver is added. The dependency-independent repeated-release estimator remains available.
- The repository copy did not contain the formal repeated-release proposition/bound expression. The theoretical comparison is marked BLOCKED rather than reconstructed from memory.
- Sensitive-attribute inference is BLOCKED until a genuine documented attribute dataset and compatible target model are configured. CIFAR-10 class labels are not treated as sensitive attributes.
- Reconstruction SSIM uses an 11x11 Gaussian window with sigma 1.5; a separately labeled global SSIM proxy is also retained for diagnostic comparison.
- Decoder selection uses validation MSE; test metrics are computed only after selection. Nearest-neighbor retrieval uses auxiliary training images, not evaluation images.
- Benchmark results are hardware-, precision-, batch-, and software-dependent. They are not security guarantees.
- No result is considered empirically supported until the run finishes and the generated JSON outputs are inspected.
