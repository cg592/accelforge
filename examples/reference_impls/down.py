"""Reference for examples/workloads/hydea/down.yaml: hydea_einsums.down (max pool, DoubleConv).

Run: python scripts/verify_workload.py examples/workloads/hydea/down.yaml \
         examples/reference_impls/down.py -D H=16 -D W=16
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hydea_einsums import down  # noqa: E402
from hydea_names import batchnorm_inputs, down_params  # noqa: E402


def inputs(t):
    return batchnorm_inputs(t)


def reference(t):
    return {"R1": down(t["IN"][None], down_params(t, ""))[0]}
