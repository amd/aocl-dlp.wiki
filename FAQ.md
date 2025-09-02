# FAQ

## How do I choose a GEMM variant?
Use precision and performance needs as a guide. See [GEMM Guide](GEMM-Guide.md).

## How do I fuse activation with GEMM?
Configure `dlp_metadata_t` and pass it to GEMM. See [Post-Ops Guide](Post-Ops-Guide.md).

## How do I set thread count?
Use `dlp_thread_set_num_threads`. Link: [dlp_thread_set_num_threads](https://amd-aocl.github.io/aocl-dlp/api/library/#fn-dlp-thread-set-num-threads)

## Where is the full API reference?
Sphinx: [Complete API Documentation](https://amd-aocl.github.io/aocl-dlp/)

