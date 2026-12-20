"""Functional evaluation of a workload's Einsums.

For every point p of an Einsum's operation space, the Einsum's `map` operation combines
its input values, and its `reduce` operation folds the mapped values that land on the
same output element:

    OUT[o] = reduce over {p : proj_out(p) = o} of  map(IN_1[proj_1(p)], IN_2[proj_2(p)], ...)

With the defaults (map mul, reduce sum) this is the usual OUT[...] += prod_i IN_i[...].
The operation space is accelforge's ISL set: the Einsum's (and matching global)
iteration_space_shape, and 0 <= projection < size for every sized rank of every access,
inputs and outputs. Out-of-bounds accesses are not zero-filled; those points are simply
not in the space. Output elements that no point reaches are zero.

Each Einsum takes the first path that applies:
  einsum       torch.einsum: map mul, reduce sum, every projection a plain rank variable
               (plus a constant);
  conv         torch conv{1,2,3}d / conv_transpose{1,2,3}d: map mul, reduce sum, conv form;
  elementwise  numpy broadcasting: any map, when no rank variable is reduced and every
               projection is a plain rank variable (plus a constant);
  gather       a vectorized loop over the operation space's points (numpy): anything.
Without torch installed, the einsum and conv paths are skipped.
"""

from dataclasses import dataclass
from math import prod
from string import ascii_letters

import islpy as isl
import numpy as np

from accelforge.frontend._workload_isl._isl import get_einsum_operation_space
from accelforge.frontend.operations import MAP_OPS, REDUCE_OPS

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None

GATHER_CHUNK = 1 << 16  # points per gather step; small chunks stay in cache


def _int(val: isl.Val) -> int:
    if not val.is_int():
        raise NotImplementedError(f"non-integer value {val}")
    return val.to_python()


@dataclass
class _Access:
    """A tensor access with its projection as affine terms in the tensor's dim order."""

    name: str
    terms: list[tuple[int, dict[str, int]]]  # per dim: (constant, {rank_var: coefficient})

    @property
    def plain(self) -> list[str] | None:
        """The rank variable indexing each dim, if every dim is one rank variable plus a
        constant (v or v + c; the constant just shifts the slice)."""
        rvs = [next(iter(c)) for _, c in self.terms if list(c.values()) == [1]]
        return rvs if len(rvs) == len(self.terms) else None


def _affine(einsum, access, ranks) -> _Access:
    rvs = list(einsum.rank_variables)
    proj = ", ".join(f"{r}={access.projection[r]}" for r in ranks)
    ma = isl.MultiAff(f"{{ [{','.join(rvs)}] -> [{proj}] }}")
    terms = []
    for i in range(len(ranks)):
        aff = ma.get_aff(i)
        if aff.dim(isl.dim_type.div):
            raise NotImplementedError(f"{einsum.name}/{access.name}: non-affine projection")
        coefs = {v: _int(aff.get_coefficient_val(isl.dim_type.in_, j)) for j, v in enumerate(rvs)}
        terms.append((_int(aff.get_constant_val()), {v: a for v, a in coefs.items() if a}))
    return _Access(access.name, terms)


def tensor_layout(workload) -> dict[str, tuple[list[str], tuple[int, ...]]]:
    """{tensor: (ranks, shape)}. Dim order is the tensor's first access's projection order.
    Sizes come from rank_sizes (the Einsum's, then the workload's). An unsized rank gets the
    largest index any access touches, plus one."""
    sizes = {r: int(s) for r, s in workload.rank_sizes.items()}
    ranks, shape = {}, {}
    for e in workload.einsums:
        local = {**sizes, **{r: int(s) for r, s in e.rank_sizes.items()}}
        space = None
        for t in e.tensor_accesses:
            rs = ranks.setdefault(t.name, list(t.projection))
            if set(rs) != set(t.projection):
                raise ValueError(f"{e.name}: {t.name} accessed with ranks {list(t.projection)}, elsewhere {rs}")
            sh = shape.setdefault(t.name, {})
            for i, r in enumerate(rs):
                if r in local:
                    sh[r] = local[r]
                    continue
                space = space or get_einsum_operation_space(workload, e.name)
                rvs = ",".join(e.rank_variables)
                img = space.apply(isl.Map(f"{{ {e.name}_operation[{rvs}] -> [{t.projection[r]}] }}"))
                if not img.is_empty():
                    sh[r] = max(sh.get(r, 0), _int(img.dim_max_val(0)) + 1)
    return {n: (rs, tuple(shape[n].get(r, 0) for r in rs)) for n, rs in ranks.items()}


def _bounds(space, rvs):
    """Bounding box of a non-empty ISL set: ({rv: low}, {rv: extent})."""
    lo = {v: _int(space.dim_min_val(i)) for i, v in enumerate(rvs)}
    return lo, {v: _int(space.dim_max_val(i)) - lo[v] + 1 for i, v in enumerate(rvs)}


class _Einsum:
    """One Einsum's operation space and accesses, ready to evaluate."""

    def __init__(self, workload, einsum, layout):
        self.name = einsum.name
        self.rvs = list(einsum.rank_variables)
        self.map, self.reduce = MAP_OPS[einsum.map][0], REDUCE_OPS[einsum.reduce]
        self.mul_sum = (einsum.map, einsum.reduce) == ("mul", "sum")
        outs = [t for t in einsum.tensor_accesses if t.output]
        if len(outs) != 1:
            raise NotImplementedError(f"{self.name}: {len(outs)} outputs; exactly one is supported")
        self.ins = [_affine(einsum, t, layout[t.name][0]) for t in einsum.tensor_accesses if not t.output]
        self.out = _affine(einsum, outs[0], layout[outs[0].name][0])
        if self.out.name in {a.name for a in self.ins}:
            raise NotImplementedError(f"{self.name}: {self.out.name} is both read and written")

        self.space = get_einsum_operation_space(workload, self.name).coalesce()
        self.empty = self.space.is_empty()
        if self.empty:
            return
        self.lo, self.ext = _bounds(self.space, self.rvs)
        # Set.is_box() misses boxes with redundant constraints, so test box ⊆ space instead.
        box = " and ".join(f"{self.lo[v]} <= {v} < {self.lo[v] + self.ext[v]}" for v in self.rvs)
        self.is_box = isl.Set(
            f"{{ {self.name}_operation[{','.join(self.rvs)}] : {box or 'true'} }}"
        ).is_subset(self.space)

    def window(self, c0, coefs):
        """Index range a dim covers over the box, for c0 + s*o + d*k: slice(start, stop)."""
        start = c0 + sum(c * self.lo[v] for v, c in coefs.items())
        return slice(start, start + sum(c * (self.ext[v] - 1) for v, c in coefs.items()) + 1)

    def box_view(self, acc):
        """Slices of acc's tensor that the box covers, for accesses with plain dims."""
        return tuple(self.window(c0, coefs) for c0, coefs in acc.terms)

    # ---------------- paths ----------------

    def via_einsum(self, tensors, out):
        if not self.is_box or not self.ins:
            return False
        plains = [a.plain for a in self.ins]
        oplain = self.out.plain
        if None in plains or oplain is None or len(set(oplain)) != len(oplain):
            return False
        if not set(self.rvs) <= {v for p in plains for v in p}:
            return False  # torch.einsum has no output-only indices
        letter = {v: ascii_letters[i] for i, v in enumerate(self.rvs)}
        eq = ",".join("".join(letter[v] for v in p) for p in plains) + "->" + "".join(letter[v] for v in oplain)
        ops = [torch.from_numpy(np.asarray(tensors[a.name][self.box_view(a)])) for a in self.ins]
        out[self.box_view(self.out)] += torch.einsum(eq, *ops).numpy()
        return True

    def via_conv(self, tensors, out):
        if not self.is_box or len(self.ins) != 2:
            return False
        for x, w in (self.ins, self.ins[::-1]):
            for transposed in (False, True):
                m = self._conv_roles(x, w, transposed)
                if m:
                    self._run_conv(tensors, out, x, w, transposed, *m)
                    return True
        return False

    def _conv_roles(self, x, w, transposed):
        """Match Y[b,co,o] += X[b,ci, s*o + d*k + c] * W[co,ci,k] (forward), or
        Y[b,co, s*i + d*k + c] += X[b,ci,i] * W[ci,co,k] (transposed). Returns
        (batch, cin, cout, spatial), spatial = [(dim of windowed tensor, o_or_i, k, s, d)]."""
        win, small = (self.out, x) if transposed else (x, self.out)
        wp, sp = w.plain, small.plain
        if wp is None or sp is None or len(set(wp)) != len(wp) or len(set(sp)) != len(sp):
            return None
        spatial, win_plain = [], []
        for dim, (c0, coefs) in enumerate(win.terms):
            if list(coefs.values()) == [1]:
                win_plain.append(next(iter(coefs)))
                continue
            o = [v for v in coefs if v in sp and v not in wp]
            k = [v for v in coefs if v in wp and v not in sp]
            if len(coefs) != 2 or len(o) != 1 or len(k) != 1 or min(coefs.values()) <= 0:
                return None
            spatial.append((dim, o[0], k[0], coefs[o[0]], coefs[k[0]]))
        if not 1 <= len(spatial) <= 3 or len(set(win_plain)) != len(win_plain):
            return None
        os_, ks = {s[1] for s in spatial}, {s[2] for s in spatial}
        if len(os_) != len(spatial) or len(ks) != len(spatial) or (os_ | ks) & set(win_plain):
            return None
        I, O = (sp, win_plain) if transposed else (win_plain, sp)
        I, O, W = set(I) - os_, set(O) - os_, set(wp) - ks
        if I ^ O ^ W or set(self.rvs) != I | O | W | os_ | ks:
            return None  # every non-spatial rank variable must be in exactly two tensors
        order = lambda s: [v for v in self.rvs if v in s]
        return order(I & O), order(I & W), order(W & O), spatial

    def _run_conv(self, tensors, out, x, w, transposed, batch, cin, cout, spatial):
        ext = self.ext
        os_, ks = [s[1] for s in spatial], [s[2] for s in spatial]
        stride, dilation = [s[3] for s in spatial], [s[4] for s in spatial]

        def view(acc, arr):
            """Slice acc's tensor to the box; label dims by rank variable (window dims by o)."""
            sl, labels = [], []
            for c0, coefs in acc.terms:
                sl.append(self.window(c0, coefs))
                labels.append(next((s[1] for s in spatial if set(coefs) == {s[1], s[2]}), next(iter(coefs))))
            return arr[tuple(sl)], labels

        def to(arr, labels, groups):
            """Permute to (*g0, *g1, *spatial) and flatten g0 and g1 into one dim each."""
            arr = np.ascontiguousarray(arr.transpose([labels.index(v) for g in groups for v in g]))
            a, b = len(groups[0]), len(groups[0]) + len(groups[1])
            return torch.from_numpy(arr.reshape(prod(arr.shape[:a]), prod(arr.shape[a:b]), *arr.shape[b:]))

        xa, xl = view(x, tensors[x.name])
        wa, wl = view(w, tensors[w.name])
        ya, yl = view(self.out, out)
        conv = [F.conv1d, F.conv2d, F.conv3d, F.conv_transpose1d, F.conv_transpose2d, F.conv_transpose3d]
        res = conv[len(spatial) - 1 + 3 * transposed](
            to(xa, xl, [batch, cin, os_]),
            to(wa, wl, [cin, cout, ks] if transposed else [cout, cin, ks]),
            stride=stride, dilation=dilation).numpy()
        res = res.reshape([ext[v] for v in batch + cout] + list(res.shape[2:]))
        rl = batch + cout + os_
        ya += res.transpose([rl.index(v) for v in yl])

    def via_elementwise(self, tensors, out):
        oplain = self.out.plain
        if not self.is_box or oplain is None or len(set(oplain)) != len(oplain) or set(oplain) != set(self.rvs):
            return False  # some rank variable is reduced, or output dims aren't plain
        ops = []
        for a in self.ins:
            p = a.plain
            if p is None or len(set(p)) != len(p):
                return False
            arr = tensors[a.name][self.box_view(a)]  # dims labeled p; reorder to output order
            arr = arr.transpose(sorted(range(len(p)), key=lambda i: oplain.index(p[i])))
            ops.append(arr.reshape([self.ext[v] if v in p else 1 for v in oplain]))
        view = self.box_view(self.out)
        out[view] = np.broadcast_to(self.map(*ops), out[view].shape)
        return True

    def via_gather(self, tensors, out):
        if self.empty:
            return
        shape = [self.ext[v] for v in self.rvs]
        n = prod(shape)
        # Fold into acc from the reduce op's identity; elements no point reaches end up 0.
        acc = np.full(out.size, {np.maximum: -np.inf, np.minimum: np.inf}.get(self.reduce, self.reduce.identity),
                      out.dtype)
        touched = np.zeros(out.size, bool)
        for start in range(0, n, GATHER_CHUNK):
            idx = np.unravel_index(np.arange(start, min(n, start + GATHER_CHUNK)), shape) if shape else ()
            pt = {v: i + self.lo[v] for v, i in zip(self.rvs, idx)}
            if not self.is_box:
                keep = self._mask(pt)
                pt = {v: p[keep] for v, p in pt.items()}
            count = len(next(iter(pt.values()))) if pt else 1
            vals = [tensors[a.name].reshape(-1)[self._flat_index(a, tensors[a.name].shape, pt, count)]
                    for a in self.ins]
            lin = self._flat_index(self.out, out.shape, pt, count)
            self.reduce.at(acc, lin, self.map(*vals))
            touched[lin] = True
        out.reshape(-1)[:] = np.where(touched, acc, 0)

    @staticmethod
    def _flat_index(acc, shape, pt, count):
        lin = np.zeros(count, np.int64)
        for (c0, coefs), n in zip(acc.terms, shape):
            lin = lin * n + c0 + sum(c * pt[v] for v, c in coefs.items())
        return lin

    def _mask(self, pt):
        """Which points lie in the (non-box) operation space, from its ISL constraints."""
        keep = np.zeros(len(next(iter(pt.values()))), bool)
        for bset in self.space.get_basic_sets():
            if bset.dim(isl.dim_type.div):
                raise NotImplementedError(f"{self.name}: existential constraints in {self.space}")
            b = np.ones_like(keep)
            for con in bset.get_constraints():
                e = _int(con.get_constant_val()) + sum(
                    _int(con.get_coefficient_val(isl.dim_type.set, j)) * pt[v] for j, v in enumerate(self.rvs))
                b &= (e == 0) if con.is_equality() else (e >= 0)
            keep |= b
        return keep


def evaluate_einsum(workload, einsum_name, tensors, layout=None, *, fast=True, dtype=np.float64):
    """Evaluate one Einsum from `tensors` (name -> array). Returns (output array, path)."""
    layout = layout or tensor_layout(workload)
    e = _Einsum(workload, workload.einsums[einsum_name], layout)
    out = np.zeros(layout[e.out.name][1], dtype)
    if e.empty:
        return out, "empty"
    if fast and torch is not None and e.mul_sum:
        if e.via_einsum(tensors, out):
            return out, "einsum"
        if e.via_conv(tensors, out):
            return out, "conv"
    if fast and e.via_elementwise(tensors, out):
        return out, "elementwise"
    e.via_gather(tensors, out)
    return out, "gather"


def input_names(workload) -> list[str]:
    """Tensors that are read but never written, in first-use order."""
    produced = {t.name for e in workload.einsums for t in e.tensor_accesses if t.output}
    names = dict.fromkeys(t.name for e in workload.einsums for t in e.tensor_accesses)
    return [n for n in names if n not in produced]


def random_inputs(workload, seed=0, dtype=np.float64) -> dict[str, np.ndarray]:
    """Standard-normal inputs, each scaled by 1/sqrt(reduction size of its first reader) so
    values stay O(1) down long chains of contractions."""
    workload = getattr(workload, "workload", workload)  # accept a Spec
    rng, layout = np.random.default_rng(seed), tensor_layout(workload)
    scale = {}
    for e in workload.einsums:
        new = [t for t in e.input_tensor_names if t not in scale]
        space = get_einsum_operation_space(workload, e.name)
        if not new or space.is_empty():
            continue
        out_rvs = {v for t in e.tensor_accesses if t.output for v in t.rank_variables}
        _, ext = _bounds(space, list(e.rank_variables))
        n = prod(n for v, n in ext.items() if v not in out_rvs)
        scale.update({t: n**-0.5 for t in new})
    return {n: (rng.standard_normal(layout[n][1]) * scale.get(n, 1)).astype(dtype) for n in input_names(workload)}


def evaluate(workload, inputs, *, fast=True, dtype=np.float64):
    """Evaluate every Einsum in order.

    Returns (tensors, paths): tensors maps every input and produced tensor to its array;
    paths maps each Einsum to the path that evaluated it ("einsum", "conv", "elementwise",
    "gather", or "empty").
    """
    workload = getattr(workload, "workload", workload)  # accept a Spec
    layout = tensor_layout(workload)
    missing = set(input_names(workload)) - set(inputs)
    if missing:
        raise ValueError(f"missing inputs: {sorted(missing)}")
    tensors = {}
    for name in input_names(workload):
        arr = np.ascontiguousarray(inputs[name], dtype)
        if arr.shape != layout[name][1]:
            raise ValueError(f"input {name}: shape {arr.shape}, expected {layout[name][1]} for ranks {layout[name][0]}")
        tensors[name] = arr
    paths = {}
    for e in workload.einsums:
        out = next(t.name for t in e.tensor_accesses if t.output)
        tensors[out], paths[e.name] = evaluate_einsum(workload, e.name, tensors, layout, fast=fast, dtype=dtype)
    return tensors, paths
