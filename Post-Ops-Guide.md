# Post-Operations Guide

Configure and chain post-operations using `dlp_metadata_t`.

## Metadata Structure
- Reference: [dlp_metadata_t](https://amd-aocl.github.io/aocl-dlp/api/post_ops/index.html#_CPPv414dlp_metadata_t)

## Common Patterns
- Bias + ReLU: configure bias fields, set `eltwise_type` to ReLU
- Scaling + GELU: set scale fields, choose GELU tanh/erf

## Tips
- Align bias and residual buffers for best performance
- Ensure data types match GEMM output when possible

