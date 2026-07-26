# CPU/GPU crossover benchmark

This directory contains the non-gating benchmark used to locate the workload size at which WGPU
adapter startup and transfers stop dominating a fit. It does not encode or imply a GPU speedup.

Run it from the project environment:

```console
uv run python benchmarks/benchmark_crossover.py --output crossover.csv
```

The output records adapter metadata, generated dimensions, CPU and GPU wall times, objectives, and
the maximum relative prediction difference. Benchmark results depend on the exact adapter, driver,
CPU, thread count, and thermal state. Record those alongside any published result.
