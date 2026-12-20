"""Reference for doubleconv.yaml: DoubleConv from the HyDEA einsum cascade.

The functions below are copied unchanged from
petibm-hydea/applications/einsums/hydea_einsums.py. `reference` maps names and layouts
between them and the YAML:

    YAML tensor          reference
    IN [CIN, H, W]       IN [b=1, c, h, w]
    K{i} [CO, CI, 3, 3]  p['{0,3}.weight'] [d, c, y, x]
    KB{i} [CO]           p['{0,3}.bias']
    MU{i}, BETA{i}       BatchNorm p['{1,4}.running_mean'], p['{1,4}.bias']
    BS{i}                BatchNorm scale GAMMA / sqrt(VAR + eps): p['{1,4}.weight'] = BS,
                         with p['{1,4}.running_var'] = 1 - eps so that the sqrt is 1
    R1 [COUT, H, W]      double_conv output [b=1, d, h, w]

Run: python scripts/verify_workload.py examples/workloads/hydea/doubleconv.yaml \
         examples/reference_impls/doubleconv.py -D H=16 -D W=16
"""
import numpy as np

EPS = 1e-5  # BatchNorm epsilon


def ein(subscripts, *operands):
    return np.einsum(subscripts, *operands, optimize=True)


def relu(X):
    return np.maximum(X, 0)


def batch_norm(IN, p):
    BS = p['weight'] / np.sqrt(p['running_var'] + EPS)                       # BS_c = GAMMA_c / sqrt(VAR_c + eps)
    return ein('bchw,c->bchw', IN - p['running_mean'][:, None, None], BS) + p['bias'][:, None, None]


def conv3x3(IN, K, KB):
    # C_{b,d,h,w} = IN_{b,c,h+y-1,w+x-1} * K_{d,c,y,x} + KB_d, IN = 0 outside the grid
    P = np.pad(IN, [(0, 0), (0, 0), (1, 1), (1, 1)])
    WIN = np.lib.stride_tricks.sliding_window_view(P, (3, 3), axis=(2, 3))  # WIN_{b,c,h,w,y,x} = P_{b,c,h+y,w+x}
    return ein('bchwyx,dcyx->bdhw', WIN, K) + KB[:, None, None]


def double_conv(IN, p):
    C0 = conv3x3(IN, p['0.weight'], p['0.bias'])
    R0 = relu(batch_norm(C0, sub(p, '1.')))
    C1 = conv3x3(R0, p['3.weight'], p['3.bias'])
    return relu(batch_norm(C1, sub(p, '4.')))


def sub(p, prefix):
    """The weights in p whose names start with prefix, with it removed."""
    return {k[len(prefix):]: v for k, v in p.items() if k.startswith(prefix)}


# --- Names and layouts: YAML <-> reference ----------------------------------------------------

def reference(t):
    """YAML-named inputs -> YAML-named outputs, running the whole DoubleConv."""
    p = {}
    for i, (conv, bn) in enumerate([("0.", "1."), ("3.", "4.")]):
        p[conv + "weight"], p[conv + "bias"] = t[f"K{i}"], t[f"KB{i}"]
        p[bn + "running_mean"], p[bn + "weight"], p[bn + "bias"] = t[f"MU{i}"], t[f"BS{i}"], t[f"BETA{i}"]
        p[bn + "running_var"] = np.full_like(t[f"BS{i}"], 1 - EPS)
    return {"R1": double_conv(t["IN"][None], p)[0]}
