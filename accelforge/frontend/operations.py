"""Operations an Einsum applies to its values.

`Einsum.map` combines the input values at each point of the iteration space (inputs in
`tensor_accesses` order). `Einsum.reduce` combines the mapped values that land on the same
output element. Each Einsum has exactly one of each; a compound computation is a chain of
Einsums. The defaults, mul and sum, are the usual Einsum. The mapper ignores these fields;
functional verification (accelforge.verify) uses them.
"""

from functools import reduce as _fold
from typing import Literal

import numpy as np

MAP_OPS = {
    # name: (function of the input arrays, (min inputs, max inputs or None))
    "mul": (lambda *x: _fold(np.multiply, x), (1, None)),
    "add": (lambda *x: _fold(np.add, x), (1, None)),
    "max": (lambda *x: _fold(np.maximum, x), (1, None)),
    "min": (lambda *x: _fold(np.minimum, x), (1, None)),
    "sub": (np.subtract, (2, 2)),
    "div": (np.divide, (2, 2)),
    "copy": (lambda x: x, (1, 1)),
    "relu": (lambda x: np.maximum(x, 0), (1, 1)),
    "sqrt": (np.sqrt, (1, 1)),
    "square": (np.square, (1, 1)),
    "neg": (np.negative, (1, 1)),
    "exp": (np.exp, (1, 1)),
}
"""Map operations: name -> (numpy function of the input values, allowed number of inputs)."""

REDUCE_OPS = {"sum": np.add, "max": np.maximum, "min": np.minimum, "prod": np.multiply}
"""Reduce operations: name -> numpy ufunc that folds values into an output element."""

MapOp = Literal[tuple(MAP_OPS)]
ReduceOp = Literal[tuple(REDUCE_OPS)]


def check_map_inputs(map_op: str, n_inputs: int) -> str | None:
    """An error message if `map_op` can't take `n_inputs` inputs, else None."""
    lo, hi = MAP_OPS[map_op][1]
    if lo <= n_inputs and (hi is None or n_inputs <= hi):
        return None
    allowed = f"exactly {lo}" if lo == hi else f"at least {lo}"
    return f"map: {map_op} takes {allowed} input(s), got {n_inputs}"
