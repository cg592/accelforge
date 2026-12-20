"""Reference for examples/workloads/hydea/up.yaml: hydea_einsums.up (transposed conv,
concat with the skip connection, DoubleConv).

Run: python scripts/verify_workload.py examples/workloads/hydea/up.yaml \
         examples/reference_impls/up.py -D H=8 -D W=8 -D CIN=8
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hydea_einsums import up  # noqa: E402
from hydea_names import batchnorm_inputs, up_params  # noqa: E402


def inputs(t):
    return batchnorm_inputs(t)


def reference(t):
    return {"R1": up(t["IN"][None], t["SK"][None], up_params(t, ""))[0]}
