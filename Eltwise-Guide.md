# Eltwise Guide

Element-wise operations and type conversions.

## API
- Overview: [Eltwise API Reference](https://amd-aocl.github.io/aocl-dlp/api/eltwise/)
- bf16→f32: [aocl_gemm_eltwise_ops_bf16of32](https://amd-aocl.github.io/aocl-dlp/api/eltwise/#fn-aocl-gemm-eltwise-ops-bf16of32)

## Usage
- Use eltwise ops for standalone activation/normalization or conversions (e.g., f32↔bf16) when not tied to a GEMM call.

