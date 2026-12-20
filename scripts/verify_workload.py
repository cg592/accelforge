#!/usr/bin/env python3
"""Functionally verify a workload YAML against a reference Python implementation.

Usage: python scripts/verify_workload.py WORKLOAD.yaml REFERENCE.py [-D VAR=VALUE ...]

REFERENCE.py must define `reference(tensors) -> dict`: it gets the workload's input
tensors by YAML name (each indexed in its YAML projection's rank order), runs the whole
sequence, and returns the produced tensors it computes, by YAML name. Those are compared
against accelforge's evaluation of the Einsums. Inputs are random (--seed).
"""
import argparse
import importlib.util
from collections import Counter

import accelforge as af
from accelforge.verify import verify


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workload")
    ap.add_argument("reference", help="Python file defining reference(tensors) -> dict")
    ap.add_argument("-D", action="append", default=[], help="Jinja variable, VAR=VALUE")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--atol", type=float, default=1e-9)
    ap.add_argument("--no-fast", action="store_true", help="evaluate every Einsum with the gather path")
    args = ap.parse_args()
    jinja = {k: eval(v) for k, v in (d.split("=", 1) for d in args.D)}

    spec = importlib.util.spec_from_file_location("reference", args.reference)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    w = af.Spec.from_yaml(args.workload, jinja_parse_data=jinja).workload
    report = verify(w, module.reference, seed=args.seed, rtol=args.rtol, atol=args.atol, fast=not args.no_fast)
    print(report)
    print("paths:", dict(Counter(report.paths.values())))
    raise SystemExit(0 if report.ok else 1)


if __name__ == "__main__":
    main()
