# Performance Guide

Practical tips to get the best out of AOCL-DLP.

## Threading
- Set threads appropriately: [dlp_thread_set_num_threads](https://amd-aocl.github.io/aocl-dlp/api/library/#fn-dlp-thread-set-num-threads)
- Tune thread ways per workload

## Memory and Layout
- Prefer row-major where applicable
- Align buffers to cache line boundaries
- Reorder weights for repeated GEMMs

## Quantized Paths
- Use AVX512_VNNI-capable systems for best int8 throughput

## Measure and Iterate
- Benchmark with representative shapes
- Validate accuracy and performance after changes

