# User Guide

This guide helps you install, build, and quickly ramp up with AOCL-DLP.

## Installation
- See project Install: [API Reference](https://github.com/AMD-AOCL/aocl-dlp/blob/amd-main/INSTALL.md)

## Build
- See project Build: [API Reference](https://github.com/AMD-AOCL/aocl-dlp/blob/amd-main/BUILD.md)

## Quick Start (C)
Minimal example calling float32 GEMM:

```c
#include "aocl_dlp.h"

/* C = A * B */
aocl_gemm_f32f32f32of32(
    'R', 'N', 'N',
    m, n, k,
    1.0f,
    a, lda, 'N',
    b, ldb, 'N',
    0.0f,
    c, ldc,
    NULL
);
```

API reference: [aocl_gemm_f32f32f32of32](https://amd-aocl.github.io/aocl-dlp/api/gemm/#fn-aocl-gemm-f32f32f32of32)

## Common Tasks
- Configure threads: [dlp_thread_set_num_threads](https://amd-aocl.github.io/aocl-dlp/api/library/#fn-dlp-thread-set-num-threads)
- Use post-ops metadata: [dlp_metadata_t](https://amd-aocl.github.io/aocl-dlp/api/post_ops/index.html#_CPPv414dlp_metadata_t)
- Reorder weights for repeated GEMM: [aocl_reorder_f32f32f32of32](https://amd-aocl.github.io/aocl-dlp/api/gemm/#fn-aocl-reorder-f32f32f32of32)

