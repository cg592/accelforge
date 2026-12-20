#!/usr/bin/env python3
"""Sanity checks for a (macro-generated) workload YAML.

Usage: python scripts/check_workload.py examples/workloads/hydea/hydea.yaml [-D VAR=VALUE ...]

Checks: each tensor has at most one producer; every einsum accesses a tensor with
the same rank names; every rank has a size unless iteration_space_shape bounds it;
no einsum has an empty iteration space; every rank variable has the same bounds in
all einsums (the mapper requires this). Also prints inputs, final outputs, and tensors that are written
but never read.
"""
import argparse
from collections import defaultdict

import accelforge as af
from accelforge.mapper.FFM._make_pmappings.make_pmappings import get_rank_variable_bounds
from accelforge.util._yaml import load_file_and_includes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload")
    ap.add_argument("-D", action="append", default=[], help="Jinja variable, VAR=VALUE")
    ap.add_argument("--render", action="store_true", help="Print the rendered YAML and exit")
    args = ap.parse_args()
    jinja = {k: eval(v) for k, v in (d.split("=", 1) for d in args.D)}

    if args.render:
        print(load_file_and_includes(args.workload, dict(jinja))[0])
        return

    w = af.Spec.from_yaml(args.workload, jinja_parse_data=jinja).workload
    errors = []
    producers = defaultdict(list)
    ranks = defaultdict(dict)
    readers = defaultdict(list)
    for e in w.einsums:
        for t in e.tensor_accesses:
            (producers if t.output else readers)[t.name].append(e.name)
            ranks[t.name][e.name] = tuple(t.projection.keys())
    for t, ps in producers.items():
        if len(ps) > 1:
            errors.append(f"tensor {t} has multiple producers: {ps}")
    for t, per_einsum in ranks.items():
        if len(set(per_einsum.values())) > 1:
            errors.append(f"tensor {t} accessed with different ranks: {per_einsum}")
    sized = set(w.rank_sizes.keys())
    for e in w.einsums:
        for r in e.ranks:
            if r not in sized and r not in e.rank_sizes and not e.iteration_space_shape:
                errors.append(f"einsum {e.name}: rank {r} has no size")
        if w.n_computes(e.name) == 0:
            errors.append(f"einsum {e.name}: empty iteration space")
    bounds = defaultdict(dict)
    for e in w.einsum_names:
        for rv, b in get_rank_variable_bounds(w, e).items():
            bounds[rv][e] = b
    for rv, per_einsum in bounds.items():
        if len(set(per_einsum.values())) > 1:
            by_bound = defaultdict(list)
            for e, b in per_einsum.items():
                by_bound[b].append(e)
            errors.append(f"rank variable {rv} has different bounds: "
                          + "; ".join(f"{b}: {es[:3]}{'...' if len(es) > 3 else ''}" for b, es in by_bound.items()))
    unused_ranks = sized - {r for e in w.einsums for r in e.ranks}

    inputs = sorted(t for t in readers if t not in producers)
    finals = sorted(t for t in producers if t not in readers)
    print(f"{len(w.einsums)} einsums, {len(ranks)} tensors, {w.n_computes():,} computes")
    print(f"inputs ({len(inputs)}): {' '.join(inputs)}")
    print(f"never-read outputs: {' '.join(finals)}")
    if unused_ranks:
        print(f"ranks with sizes that no einsum uses: {sorted(unused_ranks)}")
    for msg in errors:
        print("ERROR:", msg)
    print("OK" if not errors else f"{len(errors)} errors")
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
