"""The DLSM steps of HyDEASolver as the einsum cascade of hydea-einsums.tex, in numpy.

Each function and tensor name follows the .tex (default ModelConfig, network grid = CFD grid).
Each pass of the loop in dlsm() is one coordinate i of the iteration rank I, so the einsum
strings inside it leave out i. Letters in the einsum strings:

    b batch (B = 1)              h, w  spatial (H, W at the current UNet level)
    c, d input, output channels  y, x  kernel offsets (kh, kw)
    n flattened grid n = h*W + w

Running it checks this cascade against hydea_model's HyDEASolver.dlsm_step on the 192 x 192
cavity matrix, starting from the solution after the first 3 CG-type iterations:

    python hydea_einsums.py            # untrained network, random BatchNorm statistics
    python hydea_einsums.py --trained  # trained weights (newest complete 192 x 192 run)
"""
import itertools

import numpy as np

EPS = 1e-5  # BatchNorm epsilon


def ein(subscripts, *operands):
    return np.einsum(subscripts, *operands, optimize=True)


# --- Functions -------------------------------------------------------------------------------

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


def down(IN, p):
    b, c, H, W = IN.shape
    MP = IN.reshape(b, c, H // 2, 2, W // 2, 2).max(axis=(3, 5))  # MP_{b,c,h,w} = max_{y,x} IN_{b,c,2h+y,2w+x}
    return double_conv(MP, sub(p, 'maxpool_conv.1.double_conv.'))


def up(IN, SK, p):
    b, c, H, W = IN.shape
    CT = ein('bchw,cdyx->bdhywx', IN, p['up.weight'])            # CT_{b,d,2h+y,2w+x} = IN_{b,c,h,w} * KT_{c,d,y,x}
    CTB = CT.reshape(b, -1, 2 * H, 2 * W) + p['up.bias'][:, None, None]
    CC = np.concatenate([SK, CTB], axis=1)                           # skip connection's channels first
    return double_conv(CC, sub(p, 'conv.double_conv.'))


def out_conv(IN, p):
    return ein('bchw,dc->bdhw', IN, p['conv.weight'][:, :, 0, 0]) + p['conv.bias'][:, None, None]


# --- Cascade ---------------------------------------------------------------------------------

def branch_net(RN, p):
    DC = double_conv(RN, sub(p, 'inc.double_conv.'))
    D0 = down(DC, sub(p, 'down1.'))
    D1 = down(D0, sub(p, 'down2.'))
    D2 = down(D1, sub(p, 'down3.'))
    D3 = down(D2, sub(p, 'down4.'))
    U3 = up(D3, D2, sub(p, 'up1.'))
    U2 = up(U3, D1, sub(p, 'up2.'))
    U1 = up(U2, D0, sub(p, 'up3.'))
    U0 = up(U1, DC, sub(p, 'up4.'))
    OC = out_conv(U0, sub(p, 'outc.'))
    FFN0 = ein('dc,bchw->bdhw', p['branchfnn.branchfnn.0.weight'], OC) + p['branchfnn.branchfnn.0.bias'][:, None, None]
    FFN1 = relu(FFN0)
    return ein('dc,bchw->bdhw', p['branchfnn.branchfnn.2.weight'], FFN1)  # BN


def trunk_net(H, W, p):
    G = np.zeros((H, W, 2))
    G[:, :, 0] = np.linspace(0, 1, W)[None, :]                       # G_{h,w,0} = w / (W - 1)
    G[:, :, 1] = np.linspace(0, 1, H)[:, None]                       # G_{h,w,1} = h / (H - 1)
    T0 = ein('dc,hwc->dhw', p['trunk.0.weight'], G) + p['trunk.0.bias'][:, None, None]
    TR0 = relu(T0)
    T1 = ein('dc,chw->dhw', p['trunk.2.weight'], TR0) + p['trunk.2.bias'][:, None, None]
    TR1 = relu(T1)
    return ein('dc,chw->dhw', p['trunk.4.weight'], TR1)             # TN


def network(RN, TN, p):
    BN = branch_net(RN, sub(p, 'branchnet.'))
    return ein('bchw,chw->bhw', BN, TN)                               # NN


def dlsm(X0, A, B, H, W, p, num_dlsm=2, atol=1e-6):
    """DLSM steps from X_0 until RNORM_i <= atol or i = num_dlsm: returns X_i, RNORM_i, ALPHA_i.

    A: scipy sparse matrix; A_{n,m} * X_m is the sparse product A @ X.
    """
    TN = trunk_net(H, W, sub(p, 'trunknet.'))                         # no I rank: once
    X, RNORM, ALPHA = [X0], [], []
    for i in itertools.count():
        # Residual
        AX = A @ X[i]                                                 # AX_n = A_{n,m} * X_m
        RF = B - AX
        RNORM.append(np.sqrt(ein('n,n->', RF, RF)))
        if RNORM[i] <= atol or i == num_dlsm:                         # stopping condition
            break
        R = RF.reshape(1, 1, H, W)                                    # R_{0,0,h,w} = RF_{h*W+w}
        RN = R / RNORM[i]

        # BranchNet, TrunkNet, combine
        NN = network(RN, TN, p)

        # Compute scaling factor
        QF = ein('bhw->hw', NN).reshape(H * W)                        # QF_{h*W+w} = NN_{b,h,w}
        RQ = ein('n,n->', QF, RF)
        AQ = A @ QF                                                   # AQ_n = A_{n,m} * QF_m
        QAQ = ein('n,n->', AQ, QF)
        ALPHA.append(RQ / QAQ)

        # Update solution
        X.append(X[i] + ALPHA[i] * QF)
    return np.array(X), np.array(RNORM), np.array(ALPHA)


def sub(p, prefix):
    """The weights in p whose names start with prefix, with it removed."""
    return {k[len(prefix):]: v for k, v in p.items() if k.startswith(prefix)}


# --- Verification against HyDEASolver --------------------------------------------------------

def verify():
    import argparse
    import contextlib
    import io
    import sys
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--trained', action='store_true', help='trained weights instead of random ones')
    parser.add_argument('--checkpoint', default=None, help='with --trained: run folder or .state file '
                                                           '(default: newest complete run)')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'Training_code'))
    import torch
    from hydea_model import ModelConfig, build_model, default_matrix_path, load_model, read_dgsparse
    from hydea_model.solver import HyDEASolver

    H = W = 192
    dt, num_cg, num_dlsm, atol = 0.002, 3, 2, 1e-6
    torch.manual_seed(args.seed)
    if not args.trained:
        model = build_model(ModelConfig()).eval()
        with torch.no_grad():  # non-trivial BatchNorm statistics, so BatchNorm is tested too
            for m in model.modules():
                if isinstance(m, torch.nn.BatchNorm2d):
                    m.running_mean.normal_(0, 0.1), m.running_var.uniform_(0.5, 1.5)
                    m.weight.uniform_(0.5, 1.5), m.bias.normal_(0, 0.1)
    else:
        model, chosen = load_model(ModelConfig(), (W, H), args.checkpoint)
        print(f"model: {chosen.describe()}")
    p = {k: v.detach().cpu().double().numpy() for k, v in model.state_dict().items()}
    p = sub(p, 'deeponet.')

    A = read_dgsparse(default_matrix_path(W, H)).astype(np.float64).tocsr()
    rng = np.random.default_rng(args.seed)
    b = rng.standard_normal(H * W)
    b = (b - b.mean()) / np.linalg.norm(b - b.mean())
    rhs2 = -dt * b

    quiet = contextlib.redirect_stdout(io.StringIO())  # the solver's debug prints
    with quiet:
        solver = HyDEASolver(model, (W, H), (-dt * A).tocsr(), (W, H), dt, num_cg=num_cg, num_dlsm=num_dlsm,
                             atol=atol, max_it=800)
        # X_0: the solution after the first num_cg CG-type iterations, as in HyDEASolver._solve
        dP, rhs_vec, ksp = solver.setup(np.zeros(H * W), rhs2, num_cg)
        ksp.solve(rhs_vec, dP)
        rhs = rhs_vec.getArray().reshape(-1, 1).copy()
        x0 = dP.getArray().copy()
        x, ref_x, ref_rnorm = x0.reshape(-1, 1).copy(), [], []
        for _ in range(num_dlsm):
            x, rnorm = solver.dlsm_step(x, rhs, torch.tensor(rhs).float())
            ref_x.append(x.ravel().copy()), ref_rnorm.append(rnorm)
        # the network alone, on the first step's normalized residual
        r0 = rhs.ravel() - A @ x0
        rn0 = (r0 / np.linalg.norm(r0)).reshape(1, 1, H, W)
        ref_nn = solver.network(torch.from_numpy(rn0).float()).numpy().reshape(H, W)

    X, RNORM, ALPHA = dlsm(x0, A, rhs.ravel(), H, W, p, num_dlsm, atol)
    NN = network(rn0, trunk_net(H, W, sub(p, 'trunknet.')), p).reshape(H, W)

    def rel(a, ref):
        return np.linalg.norm(np.asarray(a) - np.asarray(ref)) / np.linalg.norm(ref)

    checks = [("network output NN (step 1)", rel(NN, ref_nn))]
    for i in range(num_dlsm):
        checks += [(f"X_{i + 1}", rel(X[i + 1] - x0, ref_x[i] - x0)),  # the DLSM updates, not X_0 itself
                   (f"RNORM_{i + 1} ({RNORM[i + 1]:.6e} vs {ref_rnorm[i]:.6e})", rel(RNORM[i + 1], ref_rnorm[i]))]
    print(f"RNORM_0 = {RNORM[0]:.6e}, ALPHA = {ALPHA}")
    tol = 1e-4  # the solver runs the network and alpha in float32, this script in float64
    for name, err in checks:
        print(f"{'ok  ' if err < tol else 'FAIL'} {name}: relative error {err:.2e}")
    sys.exit(0 if all(err < tol for _, err in checks) else 1)


if __name__ == '__main__':
    verify()
