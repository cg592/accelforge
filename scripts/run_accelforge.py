from pathlib import Path 
import os 
import argparse
import accelforge as af
from print_loopnest import print_loopnest
# from accelforge.tracegen import trace_accesses
# from print_loopnest import format_loopnest
# import pickle

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workload",
        default="doubleconv",
        help="Name of a workload in examples/workloads/hydea (e.g. max_pool), "
        "or a path to a workload YAML file.",
    )
    args = parser.parse_args(argv)

    if Path(args.workload).is_file():
        workload_yaml = Path(args.workload)
    else:
        workload_yaml = getattr(af.examples.workloads.hydea, args.workload)
    print(f"Using workload: {workload_yaml}")

    af.set_n_parallel_jobs(os.cpu_count() // 2, print_message=True)

    spec = af.Spec.from_yaml(
        af.examples.arches.eyeriss_like_scaledup,
        workload_yaml,
    )
    spec.mapper.metrics = af.mapper.Metrics.LATENCY
    # spec.mapper.max_fused_loops = inf

    mapping = spec.map_workload_to_arch()

    # save mapping loopnest to file
    mp = mapping.mapping()
    mp.to_yaml(Path("scripts/outputs/test_mapping.yaml"))

    # save mapping image to file
    r = mp.render()
    svg = r._repr_svg_() if hasattr(r, "_repr_svg_") else str(r)
    with open("scripts/outputs/test_mapping.svg", "w" if isinstance(svg, str) else "wb") as f:
        f.write(svg)

    # print user output
    print(mp.compact_str())
    print_loopnest(mp)
    print(f"Energy: {mapping.energy()}J, {mapping.per_compute().energy()}J/compute")
    for k, v in mapping.per_compute().energy(per_component=True).items():
        print(f"\t{k}: {v}J/compute")
    print(f"Latency: {mapping.latency()}s, {mapping.per_compute().latency()}s/compute")
    for k, v in mapping.per_compute().latency(per_component=True).items():
        print(f"\t{k}: {v}s/compute")
    w = spec.workload
    for e in w.einsum_names:
        print(f"{e:>12}: {w.n_computes(e):,}")
    print(f"{'total':>12}: {w.n_computes():,}")

    # other
    # with open("scripts/outputs/mapping.pkl", "wb") as f:
    #     pickle.dump(mp, f)
    # with open("scripts/outputs/loopnest.txt", "w") as f:
    #     f.write(format_loopnest(mp) + "\n")
    # # Tile loads per memory level / tensor. Each tile window is one span during which a
    # # single tile is resident, so the count = number of times a tile was brought in.
    # # Notes: a new window starts whenever ANY loop above the storage node advances (even
    # # loops irrelevant to the tensor); spatial copies share a window; windows for the same
    # # (level, tensor) are merged across Einsums -- pass einsums=[...] to split them.
    # trace = trace_accesses(mp, workload=spec.workload)
    # print(f"\nTile loads ({trace.n_timesteps} timesteps"
    #     f"{', TRUNCATED' if trace.truncated else ''}):")
    # for level in trace.memory_levels:
    #     for tensor in trace.tile_windows[level]:
    #         n_tiles = len(trace.tile_lifetime(level, tensor))
    #         print(f"\t{level:>12} {tensor:>8}: {n_tiles} tile loads")

if __name__ == "__main__":
    main()