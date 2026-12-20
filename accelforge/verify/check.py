"""Check a workload's Einsums against a reference Python implementation."""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from accelforge.verify.engine import evaluate, random_inputs, tensor_layout


@dataclass
class TensorCheck:
    """Comparison of one produced tensor against the reference."""

    tensor: str
    einsum: str
    path: str
    ok: bool
    max_abs_err: float = float("nan")
    max_rel_err: float = float("nan")  # max_abs_err / max |expected|
    worst: dict[str, int] | None = None  # rank -> index of the element furthest out of tolerance
    note: str = ""

    def __str__(self):
        s = f"{'PASS' if self.ok else 'FAIL'}  {self.tensor:<14} {self.einsum:<20} {self.path:<7}"
        if self.note:
            return f"{s} {self.note}"
        s += f" abs {self.max_abs_err:.2e}  rel {self.max_rel_err:.2e}"
        return s if self.ok else f"{s}  worst at {self.worst}"


@dataclass
class VerificationReport:
    """Per-tensor results in Einsum order, plus the produced tensors the reference didn't return."""

    checks: list[TensorCheck]
    unchecked: list[str] = field(default_factory=list)
    tensors: dict[str, np.ndarray] = field(default_factory=dict, repr=False)  # engine's results
    paths: dict[str, str] = field(default_factory=dict)  # Einsum -> evaluation path
    degenerate: list[str] = field(default_factory=list)  # produced tensors all zero or non-finite

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    @property
    def first_failure(self) -> TensorCheck | None:
        """The earliest failing tensor in Einsum order: the most likely bug site."""
        return next((c for c in self.checks if not c.ok), None)

    def __str__(self):
        lines = [str(c) for c in self.checks]
        n_ok = sum(c.ok for c in self.checks)
        lines.append(f"{n_ok}/{len(self.checks)} checked tensors match; "
                     f"{len(self.unchecked)} produced tensors not checked")
        if self.first_failure:
            lines.append(f"first failure: {self.first_failure.tensor} (einsum {self.first_failure.einsum})")
        if self.degenerate:
            lines.append(f"warning: {len(self.degenerate)} produced tensors are all zero or non-finite, so "
                         f"they hide differences in the Einsums before them: {' '.join(self.degenerate)}")
        return "\n".join(lines)


def _compare(got, expected, ranks, rtol, atol):
    if got.shape != expected.shape:
        return dict(ok=False, note=f"shape {expected.shape} from reference, expected {got.shape} for ranks {ranks}")
    err = np.abs(got - expected)
    excess = err - (atol + rtol * np.abs(expected))
    worst = np.unravel_index(np.nanargmax(np.where(np.isnan(excess), np.inf, excess)), got.shape) if got.size else ()
    return dict(
        ok=bool(np.allclose(got, expected, rtol=rtol, atol=atol)),
        max_abs_err=float(err.max(initial=0)),
        max_rel_err=float(err.max(initial=0) / max(np.abs(expected).max(initial=0), np.finfo(float).tiny)),
        worst={r: int(i) for r, i in zip(ranks, worst)},
    )


def verify(
    workload,
    reference: Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]],
    inputs: dict[str, np.ndarray] | None = None,
    *,
    seed: int = 0,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    fast: bool = True,
    dtype=np.float64,
) -> VerificationReport:
    """Evaluate `workload` and compare its produced tensors against `reference`.

    Args:
        workload: a Workload or Spec.
        reference: runs the whole sequence. Takes the input arrays by YAML tensor name
            (each indexed in its YAML projection's rank order) and returns a dict of the
            produced tensors it computes, usually the final outputs. Only the returned
            tensors are checked.
        inputs: input arrays; default `random_inputs(workload, seed)`.
        fast: use the torch einsum/conv paths where they apply.
    """
    workload = getattr(workload, "workload", workload)  # accept a Spec
    inputs = random_inputs(workload, seed, dtype) if inputs is None else inputs
    tensors, paths = evaluate(workload, inputs, fast=fast, dtype=dtype)
    given = {n: tensors[n].view() for n in inputs}
    for a in given.values():
        a.flags.writeable = False  # the reference must not modify the engine's inputs
    expected = {n: np.asarray(a, dtype) for n, a in reference(given).items()}

    producer = {t.name: e.name for e in workload.einsums for t in e.tensor_accesses if t.output}
    unknown = set(expected) - set(producer)
    if unknown:
        raise ValueError(f"reference returned tensors no Einsum produces: {sorted(unknown)}")
    layout = tensor_layout(workload)
    checks = [
        TensorCheck(t, e, paths[e], **_compare(tensors[t], expected[t], layout[t][0], rtol, atol))
        for t, e in producer.items() if t in expected
    ]
    degenerate = [t for t in producer if tensors[t].size and (not tensors[t].any() or not np.isfinite(tensors[t]).all())]
    return VerificationReport(checks, [t for t in producer if t not in expected], tensors, paths, degenerate)
