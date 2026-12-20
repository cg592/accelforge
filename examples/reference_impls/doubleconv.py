"""Reference for examples/workloads/hydea/doubleconv.yaml: hydea_einsums.double_conv.

Run: python scripts/verify_workload.py examples/workloads/hydea/doubleconv.yaml \
         examples/reference_impls/doubleconv.py -D H=16 -D W=16
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hydea_einsums import double_conv  # noqa: E402
from hydea_names import batchnorm_inputs, double_conv_params  # noqa: E402


def inputs(t):
    return batchnorm_inputs(t)


def reference(t):
    return {"R1": double_conv(t["IN"][None], double_conv_params(t, ""))[0]}
