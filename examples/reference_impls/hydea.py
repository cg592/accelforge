"""Reference for examples/workloads/hydea/hydea.yaml: one DLSM step of hydea_einsums.dlsm.

The YAML's G is a precomputed input, while trunk_net builds the grid itself, so `inputs`
sets G to that grid before verification (and sets realistic BatchNorm statistics).

Run: python scripts/verify_workload.py examples/workloads/hydea/hydea.yaml \
         examples/reference_impls/hydea.py -D GRID_H=16 -D GRID_W=16 -D C_BASE=2
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from hydea_einsums import dlsm, sub, trunk_net  # noqa: E402
from hydea_names import batchnorm_inputs, hydea_params  # noqa: E402


def inputs(t):
    """Random inputs -> inputs the reference agrees with: G is trunk_net's grid, and
    BatchNorm statistics are realistic (see batchnorm_inputs)."""
    H, W, _ = t["G"].shape
    G = np.zeros((H, W, 2))
    G[:, :, 0] = np.linspace(0, 1, W)[None, :]
    G[:, :, 1] = np.linspace(0, 1, H)[:, None]
    return {**batchnorm_inputs(t), "G": G}


def reference(t):
    H, W, _ = t["G"].shape
    p = hydea_params(t)
    X, RNORM, ALPHA = dlsm(t["X"], t["A"], t["B"], H, W, p, num_dlsm=1, atol=-np.inf)
    return {"RNORM": RNORM[0], "TN": trunk_net(H, W, sub(p, "trunknet.")), "ALPHA": ALPHA[0], "XN": X[1]}
