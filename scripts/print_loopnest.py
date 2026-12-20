"""
Print an accelforge Mapping as a program-style loop nest.

Shows the same information as ``Mapping.render()`` (the SVG): storage nodes,
reservations, temporal/spatial loops with iteration counts and tile shapes,
splits into branches, and compute nodes -- but as indented pseudo-code.

Library use:
    from print_loopnest import format_loopnest
    print(format_loopnest(mapping))          # mapping = result.mapping()

CLI (on a pickled Mapping, since the YAML dump loses node types and loop
iteration counts):
    python scripts/print_loopnest.py scripts/outputs/mapping.pkl [--no-reservations]
        [--no-tile-shape] [--color {auto,always,never}] [--indent N]
"""

from __future__ import annotations

import argparse
import pickle
import sys

from accelforge.frontend.mapping.mapping import (
    Compute,
    Loop,
    Mapping,
    MappingNode,
    MappingNodeWithChildren,
    Nested,
    Pipeline,
    Reservation,
    Sequential,
    Spatial,
    Split,
    Temporal,
    TensorHolder,
    Toll,
)
from accelforge.util._visualization import ColorMap


class _Painter:
    """Colors tensor names the same way the SVG render does (ANSI truecolor)."""

    def __init__(self, mapping: MappingNode, enabled: bool):
        self.enabled = enabled
        keys = set()
        for node in mapping._flatten():
            if isinstance(node, TensorHolder):
                keys.update(node.tensors)
            if isinstance(node, Reservation):
                keys.update(node.purposes)
        self.color_map = ColorMap(sorted(keys)).color_map

    def tensor(self, name: str) -> str:
        color = self.color_map.get(name)
        if not self.enabled or not color or not color.startswith("#"):
            return name
        r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
        return f"\x1b[1;38;2;{r};{g};{b}m{name}\x1b[0m"

    def tensors(self, names) -> str:
        return ", ".join(self.tensor(n) for n in names)

    def dim(self, s: str) -> str:
        return f"\x1b[2m{s}\x1b[0m" if self.enabled else s

    def kw(self, s: str) -> str:
        return f"\x1b[1m{s}\x1b[0m" if self.enabled else s


def _rank_var_str(loop: Loop) -> str:
    rv = loop.rank_variable
    if isinstance(rv, (set, frozenset)) or (
        not isinstance(rv, str) and hasattr(rv, "__iter__")
    ):
        rv = ",".join(sorted(rv))
    return str(rv)


def _loop_line(loop: Loop, p: _Painter, with_tile_shape: bool) -> str:
    pattern = loop.tile_pattern.as_str(
        with_initial_tile_shape=True, with_tile_shape=with_tile_shape
    )
    pattern = f" {pattern}" if pattern else ""
    if isinstance(loop, Spatial):
        where = ".".join(str(x) for x in (loop.component, loop.name) if x is not None)
        where = f"  {p.dim('# spatial across ' + where)}" if where else ""
        return f"{p.kw('parallel_for')} {_rank_var_str(loop)}{pattern}:{where}"
    return f"{p.kw('for')} {_rank_var_str(loop)}{pattern}:"


def _leaf_line(node: MappingNode, p: _Painter) -> str | None:
    if node.text is not None and not isinstance(node, Loop):
        return node.text
    if isinstance(node, Toll):
        return f"{node.component} passes {p.tensors(node.tensors)}"
    if isinstance(node, TensorHolder):
        return f"{node.component} reuses {p.tensors(node.tensors)}"
    if isinstance(node, Reservation):
        return p.dim(f"{node.resource} reserved for ") + p.tensors(node.purposes)
    if isinstance(node, Compute):
        return f"{p.kw(str(node.component))} computes {p.kw(str(node.einsum))}"
    return str(node)


def _split_kind(node: Split) -> str:
    if isinstance(node, Sequential):
        return "sequential"
    if isinstance(node, Pipeline):
        return "pipeline"
    return type(node).__name__.lstrip("_").lower()


def _branch_name(branch: MappingNode) -> str:
    einsums = [c.einsum for c in branch.get_nodes_of_type(Compute)]
    return ", ".join(str(e) for e in einsums) if einsums else "?"


def _emit(
    node: MappingNode,
    depth: int,
    out: list[str],
    p: _Painter,
    opts: dict,
) -> int:
    """Emit `node` at `depth`; return the depth subsequent siblings should use."""
    pad = " " * (opts["indent"] * depth)

    if isinstance(node, Split):
        out.append(f"{pad}{p.kw(_split_kind(node))}:")
        for i, branch in enumerate(node.nodes):
            out.append(
                f"{pad}{' ' * opts['indent']}"
                f"{p.kw('branch')} {i}:  {p.dim('# ' + _branch_name(branch))}"
            )
            _emit(branch, depth + 2, out, p, opts)
        return depth

    if isinstance(node, MappingNodeWithChildren):  # Nested / Mapping: a sequence
        d = depth
        for child in node.nodes:
            d = _emit(child, d, out, p, opts)
        return depth

    if isinstance(node, Reservation) and not opts["with_reservations"]:
        return depth

    if isinstance(node, Loop):
        line = node.text if node.text is not None else _loop_line(
            node, p, opts["with_tile_shape"]
        )
        out.append(pad + line)
        return depth + 1  # everything after a loop is its body

    out.append(pad + _leaf_line(node, p))
    return depth


def format_loopnest(
    mapping: Mapping,
    with_reservations: bool = True,
    with_tile_shape: bool = True,
    color: bool = False,
    indent: int = 2,
) -> str:
    """Return `mapping` rendered as an indented, program-style loop nest."""
    p = _Painter(mapping, color)
    out: list[str] = []
    if getattr(mapping, "title", None):
        out.append(p.dim(f"# {mapping.title}"))
    _emit(
        mapping,
        0,
        out,
        p,
        dict(
            with_reservations=with_reservations,
            with_tile_shape=with_tile_shape,
            indent=indent,
        ),
    )
    return "\n".join(out)


def print_loopnest(mapping: Mapping, color: bool | None = None, **kwargs) -> None:
    if color is None:
        color = sys.stdout.isatty()
    print(format_loopnest(mapping, color=color, **kwargs))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("mapping", help="Pickled accelforge Mapping (.pkl)")
    ap.add_argument("--no-reservations", action="store_true")
    ap.add_argument("--no-tile-shape", action="store_true")
    ap.add_argument("--color", choices=["auto", "always", "never"], default="auto")
    ap.add_argument("--indent", type=int, default=2)
    args = ap.parse_args()

    with open(args.mapping, "rb") as f:
        mapping = pickle.load(f)
    if hasattr(mapping, "mapping") and not isinstance(mapping, MappingNode):
        mapping = mapping.mapping()  # allow pickled mapper results too

    color = {"always": True, "never": False, "auto": None}[args.color]
    print_loopnest(
        mapping,
        color=color,
        with_reservations=not args.no_reservations,
        with_tile_shape=not args.no_tile_shape,
        indent=args.indent,
    )


if __name__ == "__main__":
    main()
