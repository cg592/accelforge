"""Names and layouts: accelforge's HyDEA YAML tensors -> hydea_einsums.py arguments.

hydea_einsums.py is an unchanged copy of
petibm-hydea/applications/einsums/hydea_einsums.py; it takes PyTorch state-dict weights.
The YAML names weights by call prefix p (DC_, D0_..D3_, U3_..U0_, OC_; "" in the
single-block workloads), and activations have no batch dim (the reference's b = 1):

    YAML                     reference
    {p}K{i} [CO, CI, 3, 3]   '{0,3}.weight' [d, c, y, x]        conv i of a DoubleConv
    {p}KB{i} [CO]            '{0,3}.bias'
    {p}MU{i}, {p}BETA{i}     '{1,4}.running_mean', '{1,4}.bias'  BatchNorm after conv i
    {p}BS{i}                 '{1,4}.weight' = BS, '{1,4}.running_var' = 1 - eps: the YAML's
                             precomputed scale GAMMA / sqrt(VAR + eps) passes through as is
    {p}K0S, {p}K0U           Up's '0.weight' split by input channel: skip connection, then CT
    {p}KT, {p}KTB            'up.weight' [c, d, y, x], 'up.bias'
    OC_K [CO, CI]            'outc.conv.weight' [d, c, 1, 1]
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from hydea_einsums import EPS  # noqa: E402


def batchnorm_inputs(t, seed=0):
    """Replace every BatchNorm's MU, BS, BETA with the statistics hydea_einsums.verify() uses
    for an untrained network (fully random ones can make a ReLU zero out a whole layer,
    which hides every difference before it)."""
    rng, t = np.random.default_rng(seed), dict(t)
    for name in [n for n in t if re.search(r"MU[01]$", n)]:
        p, i, c = name[:-3], name[-1], t[name].shape
        t[name] = rng.normal(0, 0.1, c)                                    # running_mean
        var, gamma = rng.uniform(0.5, 1.5, c), rng.uniform(0.5, 1.5, c)
        t[f"{p}BS{i}"] = gamma / np.sqrt(var + EPS)
        t[f"{p}BETA{i}"] = rng.normal(0, 0.1, c)                           # bias
    return t


def prefixed(prefix, params):
    return {prefix + k: v for k, v in params.items()}


def double_conv_params(t, p, k0=None):
    """DoubleConv weights of YAML call p. k0 replaces conv 0's weight (Up's concat)."""
    out = {}
    for i, (conv, bn) in enumerate([("0.", "1."), ("3.", "4.")]):
        out[conv + "weight"] = k0 if i == 0 and k0 is not None else t[f"{p}K{i}"]
        out[conv + "bias"] = t[f"{p}KB{i}"]
        out[bn + "running_mean"], out[bn + "weight"], out[bn + "bias"] = t[f"{p}MU{i}"], t[f"{p}BS{i}"], t[f"{p}BETA{i}"]
        out[bn + "running_var"] = np.full_like(t[f"{p}BS{i}"], 1 - EPS)
    return out


def down_params(t, p):
    return prefixed("maxpool_conv.1.double_conv.", double_conv_params(t, p))


def up_params(t, p):
    k0 = np.concatenate([t[p + "K0S"], t[p + "K0U"]], axis=1)  # skip connection's channels first
    return {"up.weight": t[p + "KT"], "up.bias": t[p + "KTB"],
            **prefixed("conv.double_conv.", double_conv_params(t, p, k0))}


def hydea_params(t):
    """All DeepONet weights of hydea.yaml, as dlsm() expects them."""
    branch = prefixed("inc.double_conv.", double_conv_params(t, "DC_"))
    for l in range(4):  # down1..down4 output levels 1..4; up1..up4 output levels 3..0
        branch.update(prefixed(f"down{l + 1}.", down_params(t, f"D{l}_")))
        branch.update(prefixed(f"up{l + 1}.", up_params(t, f"U{3 - l}_")))
    branch.update({
        "outc.conv.weight": t["OC_K"][:, :, None, None], "outc.conv.bias": t["OC_KB"],
        "branchfnn.branchfnn.0.weight": t["BW0"], "branchfnn.branchfnn.0.bias": t["BB0"],
        "branchfnn.branchfnn.2.weight": t["BW1"],
    })
    trunk = {"trunk.0.weight": t["TW0"], "trunk.0.bias": t["TB0"], "trunk.2.weight": t["TW1"],
             "trunk.2.bias": t["TB1"], "trunk.4.weight": t["TW2"]}
    return {**prefixed("branchnet.", branch), **prefixed("trunknet.", trunk)}
