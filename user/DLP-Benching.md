# Benchmarking AOCL-DLP

This document provides comprehensive instructions for building and benchmarking the AOCL-DLP library. It explains how to configure, compile, and run benchmarks to evaluate library performance using the Google Benchmark framework.

Index:
- [Chapter 1: Building Benchmarks](#chapter-1-building-benchmarks)
- [Chapter 2: Google Benchmark Framework](#chapter-2-google-benchmark-framework)
- [Chapter 3: YAML Configuration for Benchmarks](#chapter-3-yaml-configuration-for-benchmarks)
  - [Chapter 3.1: Benchmark YAML Structure](#chapter-31-benchmark-yaml-structure)
  - [Chapter 3.2: Available Benchmark Configurations](#chapter-32-available-benchmark-configurations)
- [Appendix: Advanced Benchmarking Topics](#appendix-advanced-benchmarking-topics)

# Chapter 1: Building Benchmarks

To build the benchmarks:

1. Clone the AOCL-DLP repository:

    ```bash
    git clone <repository-url>
    cd aocl-dlp
    ```

2. Create a build directory:

    ```bash
    mkdir build
    cd build
    ```

3. Configure the build with benchmarks enabled:

    ```bash
    cmake -DBUILD_BENCHMARKS=ON ..
    ```

4. Build the benchmarks:

    ```bash
    make -j$(nproc)
    ```

This will build the Google Benchmark drivers (`bench_gemm`, and `bench_batch_gemm` for batched GEMM).

# Chapter 2: Google Benchmark Framework

AOCL-DLP uses the Google Benchmark library as the primary performance testing framework. Google Benchmark is automatically downloaded and built during the AOCL-DLP build process when benchmarks are enabled.

## Running Google Benchmark Tests

The modern approach uses YAML configuration files with the Google Benchmark framework:

```bash
# Run with default configuration (uses gemm_bench_f32_basic_config.yaml)
./bench/bench_gemm

# Run with specific configuration file
./bench/bench_gemm -f bench/configs/gemm_bench_f32_basic_config.yaml
./bench/bench_gemm --file bench/configs/gemm_bench_f32_basic_config.yaml
```

## Command Line Options

### DLP-Specific Options

| Option | Description | Example |
|--------|-------------|---------|
| `-f, --file <path>` | Specify YAML configuration file | `-f bench/configs/gemm_bench_f32_basic_config.yaml` |
| `-n <count>` | Run a fixed number of benchmark iterations (overrides Google Benchmark's default `MinTime(3.0)` time-based loop). Must be a positive integer; invalid values fall back to the default. | `-n 1000` |
| `-h, --help` | Show help message | `--help` |
| `--verbose` | Enable verbose output | `--verbose` |

### Google Benchmark Options

| Option | Description | Example |
|--------|-------------|---------|
| `--benchmark_filter` | Filter benchmarks by name pattern | `--benchmark_filter=".*small.*"` |
| `--benchmark_format` | Output format (console, json, csv) | `--benchmark_format=json` |
| `--benchmark_repetitions` | Number of repetitions | `--benchmark_repetitions=5` |
| `--benchmark_min_time` | Minimum time per benchmark | `--benchmark_min_time=1.0` |
| `--benchmark_out` | Output file for results | `--benchmark_out=results.json` |

## Understanding Benchmark Output

Google Benchmark provides detailed performance metrics with system information and descriptive test names:

```
Using YAML configuration file: bench/configs/gemm_bench_f32_basic_config.yaml
=== UAL GEMM Benchmark ===
Benchmarking DLP UAL implementation for GEMM
Format: C = A * B (no post-operations)
Metrics: GFLOPS
Test set 0: Using 3 out of 3 total combinations
Test set 1: Using 3 out of 3 total combinations
Test set 2: Using 3 out of 3 total combinations
Loaded 9 test configurations from bench/configs/gemm_bench_f32_basic_config.yaml
Total test configurations initialized: 9
Running Benchmarks
2025-09-04T16:13:18+05:30
Running ./build/bench/bench_gemm
Run on (32 X 3400 MHz CPU s)
CPU Caches:
  L1 Data 32 KiB (x32)
  L1 Instruction 32 KiB (x32)
  L2 Unified 512 KiB (x32)
  L3 Unified 65536 KiB (x1)
Load Average: 0.20, 0.15, 0.12
-------------------------------------------------------------------------------------------------------------------------------
Benchmark                                                                                     Time             CPU   Iterations
-------------------------------------------------------------------------------------------------------------------------------
f32f32f32of32,M:10,N:10,K:10,stor:r,trA:n,trB:t,mtagA:p,mtagB:p/min_time:3.000            0.000 s         0.000 s        282367 FLOPS:=124.048M/s
f32f32f32of32,M:64,N:64,K:64,stor:r,trA:n,trB:t,mtagA:p,mtagB:n/min_time:3.000            0.000 s         0.000 s        394607 FLOPS:=45.5742G/s
f32f32f32of32,M:160,N:160,K:160,stor:r,trA:n,trB:t,mtagA:n,mtagB:n/min_time:3.000         0.000 s         0.000 s        100000 FLOPS:=255.889G/s
f32f32f32of32,M:256,N:256,K:256,stor:r,trA:n,trB:t,mtagA:p,mtagB:p/min_time:3.000         0.000 s         0.000 s         59519 FLOPS:=469.147G/s
f32f32f32of32,M:512,N:512,K:512,stor:r,trA:n,trB:t,mtagA:p,mtagB:n/min_time:3.000         0.000 s         0.000 s         13106 FLOPS:=805.226G/s
```

**Output Components:**

**System Information:**
- **CPU Details**: Number of cores, frequency, cache hierarchy
- **Load Average**: Current system load during benchmarking
- **Configuration Info**: YAML file path and test set statistics

**Benchmark Names Format:**
`<datatypes>,M:<m>,N:<n>,K:<k>,stor:<layout>,trA:<transA>,trB:<transB>,mtagA:<tagA>,mtagB:<tagB>`

**Performance Metrics:**
- **Time**: Wall clock time per operation
- **CPU**: CPU time per operation  
- **Iterations**: Number of benchmark iterations executed
- **FLOPS**: Floating-point operations per second (M/s = millions, G/s = billions)

## Best Practices for Google Benchmark

1. **Stable Environment**: Ensure consistent CPU frequency and minimal system load
2. **Multiple Runs**: Use `--benchmark_repetitions` for statistical significance
3. **Appropriate Configurations**: Choose config files matching your use case
4. **Filtering**: Use `--benchmark_filter` to run specific test subsets
5. **Output Format**: Use JSON/CSV output for automated performance analysis

# Chapter 3: YAML Configuration for Benchmarks

Google Benchmark uses the same YAML parser as the testing framework, providing consistent configuration syntax for both testing and benchmarking workflows.

## Chapter 3.1: Benchmark YAML Structure

Benchmark YAML files follow the same structure as test configurations. For complete YAML parameter documentation and syntax details, see [Chapter 3 of DLP-Testing.md](DLP-Testing.md#chapter-3-introduction-to-yaml-configuration).

### Basic Structure

```yaml
gemm_tests:
  - name: "benchmark_case_name"
    a_type: "f32"
    b_type: "f32"
    c_type: "f32"
    acc_type: "f32"
    storage_format: "row-major"
    transA: false
    transB: true
    m: [1024, 2048, 4096]
    n: [1024, 2048, 4096]
    k: [1024, 2048, 4096]
    alpha: [1.0, 0.0, -1.0]
    beta: [1.0, 0.0, -1.0]
    lda: 4096
    ldb: 4096
    ldc: 4096
    mtagA: "none"
    mtagB: "reorder"
    product_type: "simple"
```

### Benchmark-Specific Considerations

**Matrix Sizes**: Benchmarks typically use larger matrices than unit tests:
- **Small**: 64-512 for development and debugging
- **Medium**: 512-2048 for general performance evaluation
- **Large**: 2048+ for production-level performance assessment
- **LLM**: Real-world Large Language Model dimensions

**Product Type**:
- `simple`: Sequential parameter iteration (recommended for benchmarks)
- `cartesian`: All parameter combinations (use sparingly for comprehensive analysis)

**Performance Optimization Tags**:
- `mtagA`: Matrix A optimization ("none", "pack")
- `mtagB`: Matrix B optimization ("none", "pack", "reorder")

## Chapter 3.2: Available Benchmark Configurations

The `bench/configs/` directory contains predefined benchmark configurations optimized for different use cases:

### Configuration Files Overview

| File | Description | Use Case | Matrix Sizes |
|------|-------------|----------|--------------|
| `gemm_bench_f32_basic_config.yaml` | F32 precision benchmarking | General performance evaluation | Small to large (1-16000) |
| `gemm_bench_bf16_basic_config.yaml` | BF16 precision benchmarking | Mixed-precision performance | Medium (160-512) |
| `gemm_bench_int8_basic_config.yaml` | Quantized operations | Low-precision performance | Medium (160-512) |
| `gemm_bench_bf16s8_postops_config.yaml` | bf16×s8 GEMM with fused post-ops | A-quantization + activation (GELU/RELU) and chained post-op performance | LLM FFN (M 1-128, N/K 4096-11008) |
| `gemm_bench_s8_sym_quant.yaml` | s8×s8 symmetric quantization | Symmetric INT8 perf with GroupScale pre-op + RELU, f32/bf16 output | Small (M 1-32, N/K 32-64) |
| `gemm_bench_u8s8s32os32_config.yaml` | u8×s8→s32 VNNI (JIT) kernels | Integer VNNI kernel selection & throughput, incl. fringe/stride cases | Small to large (1-4096) |
| `gemm_bench_woq_config.yaml` | Weight-only quantization (4-bit weights) | bf16 activations × s4/u4 weights (symmetric & asymmetric) performance | Small (M 1-32, N/K 32-64) |
| `gemm_bench_f32_exhaustive_config.yaml` | Comprehensive parameter sweep | Thorough performance analysis | Mixed sizes (1-1000) |
| `gemm_bench_llm_config.yaml` | Large Language Model dimensions | Real-world AI workloads | LLM-specific dimensions |
| `batch_gemm_bench_config.yaml` | F32 batched (grouped) GEMM | Batched GEMM performance via the `bench_batch_gemm` driver | Medium (M 32-384, N/K 1024) |

### Detailed Configuration Descriptions

**F32 Basic Configuration**
```bash
./bench/bench_gemm -f bench/configs/gemm_bench_f32_basic_config.yaml
```
- **Purpose**: Standard floating-point performance evaluation
- **Coverage**: Small (1x1x1) to large (16000x16000x16000) matrices
- **Features**: Multiple test cases with different matrix sizes and configurations

**BF16 Basic Configuration**
```bash
./bench/bench_gemm -f bench/configs/gemm_bench_bf16_basic_config.yaml
```
- **Purpose**: Brain floating-point (BF16) precision evaluation
- **Coverage**: Medium-sized matrices (160-512 dimensions)
- **Output Types**: Both F32 and BF16 output precision

**INT8 Basic Configuration**
```bash
./bench/bench_gemm -f bench/configs/gemm_bench_int8_basic_config.yaml
```
- **Purpose**: Quantized integer performance evaluation
- **Coverage**: Multiple quantized data type combinations
- **Variants**: u8s8s32, s8s8s32 with various output types (s32, s8, u8, f32, bf16)

**BF16×S8 Post-Operations Configuration**
```bash
./bench/bench_gemm -f bench/configs/gemm_bench_bf16s8_postops_config.yaml
```
- **Purpose**: Mixed bf16/s8 GEMM with fused post-operation performance
- **Coverage**: A_Quant baseline, A_Quant + GELU-TANH, A_Quant + RELU, and chained A_Quant + GELU-TANH + Scale
- **Data Types**: A=bf16, B=s8, output f32, accumulator s32
- **Dimensions**: M 1-128, N/K 4096 and 11008 (LLM FFN shapes)

**S8 Symmetric Quantization Configuration**
```bash
./bench/bench_gemm -f bench/configs/gemm_bench_s8_sym_quant.yaml
```
- **Purpose**: Symmetric INT8 quantization performance
- **Coverage**: GroupScale pre-operation (group sizes 0-64) + RELU post-operation
- **Data Types**: A=s8, B=s8, accumulator s32, output f32 and bf16
- **Dimensions**: Small matrices (M 1-32, N/K 32-64) to exercise fringe kernels

**U8S8S32 VNNI (JIT) Configuration**
```bash
./bench/bench_gemm -f bench/configs/gemm_bench_u8s8s32os32_config.yaml
```
- **Purpose**: u8×s8→s32 VNNI JIT kernel selection and throughput
- **Coverage**: Small/medium/large matrices, VNNI remainder edge cases, prime dimensions, and transpose/stride variations
- **Data Types**: A=u8, B=s8, output s32, accumulator s32
- **Dimensions**: 1-4096 (MR=6 / NR=64 / VNNI-group-4 aligned values and remainders)

**Weight-Only Quantization (WOQ) Configuration**
```bash
./bench/bench_gemm -f bench/configs/gemm_bench_woq_config.yaml
```
- **Purpose**: Weight-only quantization (4-bit weights) performance
- **Coverage**: Symmetric WOQ (s4, scale only) and asymmetric WOQ (u4, scale + zero-point), with RELU post-op and reordered B
- **Data Types**: A=bf16, B=s4/u4, output f32, accumulator f32
- **Dimensions**: Small matrices (M 1-32, N/K 32-64)

**F32 Exhaustive Configuration**
```bash
./bench/bench_gemm -f bench/configs/gemm_bench_f32_exhaustive_config.yaml
```
- **Purpose**: Comprehensive parameter combination testing
- **Coverage**: Cartesian product of transpose flags and matrix sizes
- **Warning**: Generates many benchmark combinations; use for thorough analysis

**LLM Configuration**
```bash
./bench/bench_gemm -f bench/configs/gemm_bench_llm_config.yaml
```
- **Purpose**: Real-world Large Language Model workload simulation
- **Coverage**: Actual dimensions from popular LLM architectures
- **Data Types**: F32, BF16, and quantized variants
- **Batch Sizes**: 1-8192 to simulate different inference scenarios

**Batch GEMM Configuration**
```bash
./bench/bench_batch_gemm -f bench/configs/batch_gemm_bench_config.yaml
```
- **Purpose**: Batched (grouped) GEMM performance using the `bench_batch_gemm` driver
- **Coverage**: BERT-Large sequence-length shapes (128/256/384) plus a small-batch 32×32×32 case, group size 16
- **Data Types**: F32 (A/B/C/accumulator)
- **Dimensions**: M 32-384, N=K=1024 (plus 32×32×32)
- See the [Batch GEMM Guide](Batch-GEMM-Guide) for details on the batched API.

### Configuration Selection Guidelines

**For Development**:
- Use `gemm_bench_f32_basic_config.yaml` for general development
- Use smaller matrix sizes or filtered benchmarks for quick iteration

**For Performance Optimization**:
- Use data-type specific configs (bf16, int8) for precision-targeted optimization
- Use `gemm_bench_llm_config.yaml` for AI/ML workload optimization

**For Comprehensive Analysis**:
- Use `gemm_bench_f32_exhaustive_config.yaml` for complete parameter sweep
- Compare results across different precision configurations

**For Production Validation**:
- Use `gemm_bench_llm_config.yaml` for real-world performance validation
- Run with multiple repetitions for statistical significance

# Appendix: Advanced Benchmarking Topics

## Performance Analysis Techniques

### Statistical Significance
- Use `--benchmark_repetitions=N` (N ≥ 5) for reliable measurements
- Analyze variance across repetitions to ensure measurement stability
- Consider warm-up iterations for consistent cache behavior

### Environment Optimization

#### CPU Configuration
```bash
# Set CPU frequency scaling for consistent performance
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor

# Disable turbo boost for consistent results (Intel systems)
echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo

# For AMD systems, disable boost
echo 0 | sudo tee /sys/devices/system/cpu/cpufreq/boost
```

#### NUMA-Optimized Benchmarking
For optimal benchmark results on multi-socket systems:

```bash
# Recommended approach: Bind to second socket with active wait policy
OMP_WAIT_POLICY=active \
OMP_NUM_THREADS=128 \
OMP_PLACES=cores \
OMP_PROC_BIND=close \
numactl --cpunodebind=1 --interleave=1 \
./bench/bench_gemm -f bench/configs/gemm_bench_f32_basic_config.yaml

# Alternative: Bind to specific core range  
OMP_WAIT_POLICY=active \
OMP_NUM_THREADS=64 \
OMP_PLACES=cores \
OMP_PROC_BIND=close \
numactl -C 64-127 --interleave=1 \
./bench/bench_gemm -f your_config.yaml

# Single-socket optimization
OMP_WAIT_POLICY=active \
OMP_PROC_BIND=close \
OMP_PLACES=cores \
numactl --cpunodebind=0 --membind=0 \
./bench/bench_gemm -f your_config.yaml
```

#### Essential Environment Variables
```bash
# Always set for optimal benchmark performance
export OMP_WAIT_POLICY=active
export OMP_PROC_BIND=close  
export OMP_PLACES=cores

# Set appropriate thread count (adjust for your system)
export OMP_NUM_THREADS=128

# Force optimal instruction set if needed
export AOCL_DLP_ENABLE_INSTRUCTIONS=avx512
```

### Memory and Cache Considerations
- **Cache Effects**: Use matrix sizes that exceed L3 cache for realistic performance
- **Memory Bandwidth**: Monitor memory utilization during large matrix benchmarks
- **NUMA Awareness**: **Critical for multi-socket systems** - always use numactl for consistent results
  - Use `lstopo` to understand your system's NUMA topology
  - Monitor with `numastat` during benchmarks to verify proper placement
- **Memory Interleaving**: Use `--interleave` for better bandwidth utilization on large matrices

## Automated Performance Regression Testing

### JSON Output Processing
```bash
# Generate JSON output for automated analysis
./bench/bench_gemm -f bench/configs/gemm_bench_f32_basic_config.yaml \
    --benchmark_format=json \
    --benchmark_out=results.json
```

### Continuous Integration Integration
- Store baseline performance results
- Compare current results against baselines
- Set performance regression thresholds
- Automate performance alerts for significant regressions

## Custom Configuration Development

### Creating Benchmark-Specific YAML
1. Start with an existing configuration from `bench/configs/`
2. Modify matrix dimensions for your specific use case
3. Adjust data types and precision requirements
4. Set appropriate `product_type` (simple vs cartesian)
5. Test with small parameter sets before full benchmarking

### Performance-Oriented Configuration Tips
- Use `product_type: "simple"` for faster benchmark execution
- Focus on realistic matrix dimensions for your application domain
- Include multiple precision types (f32, bf16, int8) for comprehensive analysis
- Consider memory hierarchy effects when selecting matrix sizes

## Troubleshooting Common Issues

### Performance Inconsistency
- **Check OpenMP configuration**: Always use `OMP_WAIT_POLICY=active` for benchmarks
- **Verify NUMA binding**: Use `numactl --cpunodebind=1` for second socket binding
- **Check thread affinity**: Set `OMP_PROC_BIND=close` and `OMP_PLACES=cores`
- Check system load and background processes
- Verify CPU frequency scaling settings
- Ensure consistent thermal conditions  
- Use multiple benchmark repetitions
- **Monitor NUMA placement**: Use `numastat` to verify memory allocation

### Configuration Errors
- Validate YAML syntax using online YAML validators
- Reference working configurations from `bench/configs/`
- Check parameter value ranges and data type compatibility
- Use smaller test cases for debugging configuration issues

### Build and Runtime Issues
- Ensure benchmarks are built with optimizations enabled
- Check library dependencies and linkage
- Verify system compatibility for specific data types (BF16, quantized)
- Monitor system resources during large benchmark runs
