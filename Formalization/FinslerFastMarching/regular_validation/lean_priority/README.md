# Exact-rational Lean priority runner

This tests only the verified signed-axis **polyhedral** class, not the
spatially varying Randers solver. From the project root:

    lake env lean --run RegularImprove/ExecuteBench.lean 1 2
    lake exe finsler_bench 1 2 3 4 6 8 10 12 16

The first command is a small replay without building a native executable;
the second may build Mathlib's C objects the first time. The captured CSV
came from a native Lean executable linked with `leanc`, using `-O2` on
project modules and `-O0` on dependency C files. The timings are one
shared cloud CPU run, not an optimization comparison between compiler
settings. `priority_us` is the measured runtime in microseconds.

At n≤3 the benchmark checks every label, including halo labels, exactly
against the exhaustive scan. Larger n skip that scan; its candidate
count is the proved count, not a runtime or a second computed answer.
The priority solver also reports exact rational error against the proved
continuum formulas for both families. At n=16 there were 4,096 active
nodes and 109,312 checks, versus 469,876,736 for the scan. The priority
runs took 2.92 s for the cube and 3.24 s for the layer. These counts
are not bit-complexity or floating-point performance certificates.

## Rational certificate for one Randers face

    lake env lean --run regular_validation/lean_priority/FaceReplay.lean

This separate test checks four Randers face certificates, including the
10× local calibration. For the 10× example it returned the interval
[5.646112217942179, 5.646112907895747] (decimal rendering of rational
bounds). An independent SciPy solve gave 5.646112680604634. The proof
of the interval uses exact rational checking; it does not trust the
floating-point candidate search. This is not a certificate for every
face in the full floating-point grid benchmark.
