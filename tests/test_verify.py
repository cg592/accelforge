import importlib.util
import itertools
import unittest

import numpy as np

import accelforge as af
from accelforge.frontend._workload_isl._isl import get_einsum_operation_space
from accelforge.verify import evaluate, random_inputs, tensor_layout, verify
from accelforge.verify.engine import torch

try:
    from .paths import EXAMPLES_DIR, CURRENT_DIR
except ImportError:
    from paths import EXAMPLES_DIR, CURRENT_DIR

BASIC = EXAMPLES_DIR / "workloads" / "basic"
HYDEA = EXAMPLES_DIR / "workloads" / "hydea"
EDGE = CURRENT_DIR / "input_files" / "verify_edge.workload.yaml"
SMALL_HYDEA = dict(GRID_H=16, GRID_W=16, C_BASE=2)
SMALL_DOUBLECONV = dict(H=8, W=8, CIN=3, COUT=4)


def load(path, **jinja):
    return af.Spec.from_yaml(path, jinja_parse_data=jinja).workload


def brute_force(w, einsum, tensors, max_points=2e5):
    """OUT[proj_out(p)] += prod IN[proj_in(p)], one point at a time, with the operation
    space's constraints evaluated as Python expressions (independent of the engine).
    Points are enumerated over ISL's bounding box widened by 2. None if too many points."""
    e = w.einsums[einsum]
    layout = tensor_layout(w)
    rvs = list(e.rank_variables)
    sizes = {**{r: int(s) for r, s in w.rank_sizes.items()}, **{r: int(s) for r, s in e.rank_sizes.items()}}
    conds = list(e.iteration_space_shape) + [w.iteration_space_shape[v] for v in rvs if v in w.iteration_space_shape]
    conds += [f"0 <= ({t.projection[r]}) < {sizes[r]}" for t in e.tensor_accesses for r in t.projection if r in sizes]
    cond = compile(" and ".join(conds) or "True", "cond", "eval")
    space = get_einsum_operation_space(w, einsum)
    if space.is_empty():
        ranges = [range(0)] * len(rvs)
    else:
        ranges = [range(space.dim_min_val(i).to_python() - 2, space.dim_max_val(i).to_python() + 3)
                  for i in range(len(rvs))]
    if np.prod([len(r) for r in ranges]) > max_points:
        return None
    accesses = [(t, [compile(t.projection[r], "proj", "eval") for r in layout[t.name][0]]) for t in e.tensor_accesses]
    out_t, out_proj = next(a for a in accesses if a[0].output)
    out = np.zeros(layout[out_t.name][1])
    for point in itertools.product(*ranges):
        env = dict(zip(rvs, point))
        if not eval(cond, {}, env):
            continue
        val = 1.0
        for t, proj in accesses:
            if not t.output:
                val *= tensors[t.name][tuple(eval(p, {}, env) for p in proj)]
        out[tuple(eval(p, {}, env) for p in out_proj)] += val
    return out


class TestEngine(unittest.TestCase):
    def check_against_brute_force(self, w, fast):
        tensors, paths = evaluate(w, random_inputs(w), fast=fast)
        n_checked = 0
        for e in w.einsums:
            out = next(t.name for t in e.tensor_accesses if t.output)
            expected = brute_force(w, e.name, tensors)
            if expected is not None:
                np.testing.assert_allclose(tensors[out], expected, rtol=1e-9, atol=1e-12, err_msg=e.name)
                n_checked += 1
        self.assertGreater(n_checked, 0)
        return paths

    def test_brute_force(self):
        workloads = [load(EDGE), load(HYDEA / "doubleconv.yaml", **SMALL_DOUBLECONV)]
        workloads += [load(BASIC / f, M=8, KN=4) for f in ("matmuls.yaml", "matvecmatvec.yaml")]
        workloads += [load(BASIC / "matvecs.yaml")]
        for w in workloads:
            for fast in (True, False):
                with self.subTest(einsums=w.einsum_names[:3], fast=fast):
                    self.check_against_brute_force(w, fast)

    def test_edge_closed_forms(self):
        w = load(EDGE)
        ins = random_inputs(w)
        t, _ = evaluate(w, ins)
        A, X, W = ins["A"], ins["X"], ins["W"]
        np.testing.assert_allclose(t["TRI"], [A[m, : m + 1].sum() for m in range(7)])
        np.testing.assert_allclose(t["FC"], np.convolve(X, W)[:9])
        np.testing.assert_allclose(t["SC"], np.convolve(X, W)[:9])
        np.testing.assert_allclose(t["RV"], A.T[:, ::-1])
        np.testing.assert_allclose(t["DG"], np.trace(A[:5, :5]))
        np.testing.assert_allclose(t["AB3"], A[:, :3] @ ins["B"][:3])

    @unittest.skipIf(torch is None, "torch not installed")
    def test_fast_paths_match_gather(self):
        workloads = [load(EDGE), load(HYDEA / "hydea.yaml", **SMALL_HYDEA)]
        workloads += [load(BASIC / f) for f in ("three_matmuls_annotated.yaml", "matvecs_clean.yaml")]
        paths = {}
        for w in workloads:
            ins = random_inputs(w)
            fast, p = evaluate(w, ins)
            slow, _ = evaluate(w, ins, fast=False)
            for name in fast:
                np.testing.assert_allclose(fast[name], slow[name], rtol=1e-9, atol=1e-12, err_msg=name)
            paths.update(p)
        self.assertEqual(paths["DC_Conv0Mul"], "conv")
        self.assertEqual(paths["U0_TConvMul"], "conv")
        self.assertEqual(paths["DC_Conv0Pad"], "einsum")
        self.assertEqual(paths["AX"], "einsum")

    @unittest.skipIf(torch is None, "torch not installed")
    def test_edge_conv_detection(self):
        _, paths = evaluate(load(EDGE), random_inputs(load(EDGE)))
        for name in ("CONVSD", "CONV1D", "TCONV"):
            self.assertEqual(paths[name], "conv", name)
        for name in ("FULLCONV", "DEPTHWISE", "TRI", "SKEW"):
            self.assertEqual(paths[name], "gather", name)

    def test_random_inputs(self):
        w = load(HYDEA / "doubleconv.yaml", **SMALL_DOUBLECONV)
        a, b = random_inputs(w, seed=3), random_inputs(w, seed=3)
        self.assertEqual(a.keys(), b.keys())
        for n in a:
            np.testing.assert_array_equal(a[n], b[n])
        self.assertEqual(a["K0"].shape, (4, 3, 3, 3))  # [CMID, CIN, KH, KW], projection order


def matmuls_reference(t):
    out, x = {}, t["I"]
    for name in "ABC":
        x = out[name] = x @ t["W" + name]
    return out


class TestVerify(unittest.TestCase):
    def setUp(self):
        self.w = load(BASIC / "matmuls.yaml", N_EINSUMS=3, M=8, KN=4)

    def test_pass(self):
        report = verify(self.w, matmuls_reference)
        self.assertTrue(report.ok, str(report))
        self.assertEqual([c.tensor for c in report.checks], ["A", "B", "C"])

    def test_first_failure(self):
        def wrong(t):
            out = matmuls_reference(t)
            out["B"] = out["A"] @ t["WB"].T
            out["C"] = out["B"] @ t["WC"]
            return out

        report = verify(self.w, wrong)
        self.assertFalse(report.ok)
        self.assertEqual(report.first_failure.einsum, "MatmulB")
        self.assertIn("first failure: B", str(report))

    def test_partial_and_shape_mismatch(self):
        report = verify(self.w, lambda t: {"C": matmuls_reference(t)["C"].T})
        self.assertFalse(report.ok)
        self.assertIn("shape", report.checks[0].note)
        self.assertEqual(report.unchecked, ["A", "B"])

    def test_unknown_tensor(self):
        with self.assertRaises(ValueError):
            verify(self.w, lambda t: {"NOPE": t["I"]})

    def test_doubleconv_reference(self):
        """examples/reference_impls/doubleconv.py, with its non-mul-add operators swapped for the mul-add
        forms the YAML uses until operators are supported, matches the YAML end to end."""
        spec = importlib.util.spec_from_file_location("dc_ref", EXAMPLES_DIR / "reference_impls" / "doubleconv.py")
        r = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(r)
        conv3x3 = r.conv3x3
        r.relu = lambda X: X
        r.conv3x3 = lambda IN, K, KB: conv3x3(IN, K, 0 * KB) * KB[:, None, None]
        r.batch_norm = lambda IN, p: IN * (p["running_mean"] * p["weight"] * p["bias"])[:, None, None]
        w = load(HYDEA / "doubleconv.yaml", **SMALL_DOUBLECONV)
        report = verify(w, r.reference)
        self.assertTrue(report.ok, str(report))


if __name__ == "__main__":
    unittest.main()
