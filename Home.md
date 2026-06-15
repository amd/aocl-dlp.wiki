# AOCL-DLP Documentation Hub

AOCL-DLP (AMD Optimizing CPU Libraries - Deep Learning Primitives) is a high-performance library providing optimized deep learning primitives for AMD processors. It implements GEMM operations for machine learning applications, supporting multiple data types, fused pre/post-operations, and batch processing -- all tuned to leverage AMD hardware capabilities including AVX2, AVX512, AVX512_VNNI, AVX512_BF16, and AVX512_FP16 instruction sets.

> **New here?** Start with the **[Quick Start Guide](Quick-Start)** to build, install, and run your first GEMM in 5 minutes.

---

## Getting Started

- **[Quick Start](Quick-Start)** -- Install, build your first program, and run it
- **[Integration Guide](Integration-Guide)** -- CMake packages, manual linking, static vs dynamic, troubleshooting
- **[Examples & Tutorials](Examples-and-Tutorials)** -- Annotated code examples for every feature

## User Guides

- **[Library Overview](Library-Overview)** -- Architecture, components, data types, hardware abstraction
- **[GEMM Guide](GEMM-Guide)** -- Data type combinations, memory layouts, matrix reordering, choosing the right variant
- **[Batch GEMM Guide](Batch-GEMM-Guide)** -- Grouped batch interface, availability matrix, reordered B and post-ops in batch mode
- **[Post-Operations Guide](Post-Ops-Guide)** -- Fused post-ops (BIAS, activations, SCALE, MATRIX_ADD/MUL) via `dlp_metadata_t`
- **[Eltwise Operations Guide](Eltwise-Guide)** -- Standalone element-wise operations (separate from GEMM post-ops)
- **[Quantization Guide](Quantization-Guide)** -- Symmetric quantization, mixed-precision workflows, scale/zero-point setup
- **[API Lifecycle](API-Lifecycle)** -- End-to-end flow: data prep, post-ops setup, compute, threading

## Performance & Configuration

- **[Performance Guide](Performance-Guide)** -- Threading, NUMA, memory layout, architecture-specific tips
- **[Environment Variables](Environment)** -- Complete reference for `DLP_NUM_THREADS`, `AOCL_DLP_ENABLE_INSTRUCTIONS`, OpenMP tuning

## Testing & Benchmarking

- **[DLP Testing](DLP-Testing)** -- Google Test framework, YAML configs, running and writing tests
- **[DLP Benchmarking](DLP-Benching)** -- Google Benchmark framework, YAML configs, performance analysis

## Developer Guides

- **[JIT Code Generation](Jit)** -- Just-In-Time compilation system, Xbyak assembler, kernel debugging

## Reference

- **[FAQ](FAQ)** -- Common questions about threading, linking, data types, and performance
- **[API Reference (Sphinx)](https://amd.github.io/aocl-dlp/api/)** -- Full generated API documentation

## Project Links

- [README](https://github.com/amd/aocl-dlp/blob/dev/README.md) -- Feature summary and data type table
- [BUILD.md](https://github.com/amd/aocl-dlp/blob/dev/BUILD.md) -- Build configuration and CMake options
- [INSTALL.md](https://github.com/amd/aocl-dlp/blob/dev/INSTALL.md) -- Installation steps
- [Contributing](https://github.com/amd/aocl-dlp/blob/dev/CONTRIBUTING.md) -- How to contribute
- [License](https://github.com/amd/aocl-dlp/blob/dev/LICENSE) -- BSD 3-Clause
