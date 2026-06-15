This document provides instructions on how to run tests and benchmarks for AOCL-DLP.

Index:
- [Chapter 1: Building Tests](#chapter-1-building-tests)
- [Chapter 2: Running Tests](#chapter-2-running-tests)
- [Chapter 3: Introduction to YAML Configuration](#chapter-3-introduction-to-yaml-configuration)
  - [Chapter 3.1: Introduction to GEMM YAML](#chapter-31-introduction-to-gemm-yaml)
  - [Chapter 3.2: Introduction to Post-Operations YAML](#chapter-32-introduction-to-post-operations-yaml)
- [Chapter 4: Validating YAML Configurations](#chapter-4-validating-yaml-configurations)
- [Appendix: Internal Test Infrastructure](#appendix-internal-test-infrastructure)


# Chapter 1: Building Tests

To build the tests:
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
3. Configure the build with tests enabled:
    ```bash
    cmake -DBUILD_TESTING=ON -DDLP_TESTING_CTEST_DISABLED=OFF ..
    ```
    **Note**: CTest is disabled by default in AOCL-DLP. The `-DDLP_TESTING_CTEST_DISABLED=OFF` flag is required to enable test execution.
4. Build the tests:
    ```bash
    make -j$(nproc)
    ```

# Chapter 2: Running Tests

To run the tests, execute the following command from the build directory:

```bash
ctest --output-on-failure
```

This will run all the tests and display output for any failures. For performance benchmarking, see [DLP-Benching.md](DLP-Benching).

## Command Line Options

### Running Individual Test Binaries

You can also run test binaries directly for more control over test execution:

```bash
# Run with default configuration (uses gemm_test_config.yaml)
./build/tests/classic/test_gemm

# Run with specific configuration file  
./build/tests/classic/test_gemm -f tests/classic/configs/gemm_test_config.yaml
./build/tests/classic/test_gemm --file /path/to/config.yaml --verbose
```

### DLP-Specific Options

| Option | Description | Example |
|--------|-------------|---------|
| `-f, --file <path>` | Specify YAML configuration file | `-f tests/classic/configs/gemm_test_config.yaml` |
| `-h, --help` | Show help message | `--help` |
| `--verbose` | Enable verbose output | `--verbose` |

### Google Test Options

#### Test Selection
| Option | Description | Example |
|--------|-------------|---------|
| `--gtest_list_tests` | List all tests without running them | `--gtest_list_tests` |
| `--gtest_filter` | Run tests matching pattern | `--gtest_filter="*yaml_0*"` |
| `--gtest_also_run_disabled_tests` | Run disabled tests | `--gtest_also_run_disabled_tests` |

#### Test Execution
| Option | Description | Example |
|--------|-------------|---------|
| `--gtest_repeat` | Run tests repeatedly | `--gtest_repeat=5` |
| `--gtest_shuffle` | Randomize test order | `--gtest_shuffle` |
| `--gtest_random_seed` | Set random seed for shuffling | `--gtest_random_seed=12345` |

#### Test Output
| Option | Description | Example |
|--------|-------------|---------|
| `--gtest_color` | Enable/disable colored output | `--gtest_color=yes` |
| `--gtest_brief` | Only print test failures | `--gtest_brief=1` |
| `--gtest_print_time` | Print elapsed time per test | `--gtest_print_time=0` |
| `--gtest_output` | Generate JSON/XML report | `--gtest_output=xml:results.xml` |

#### Assertion Behavior
| Option | Description | Example |
|--------|-------------|---------|
| `--gtest_break_on_failure` | Break into debugger on failure | `--gtest_break_on_failure` |
| `--gtest_throw_on_failure` | Throw exceptions on failure | `--gtest_throw_on_failure` |
| `--gtest_catch_exceptions` | Handle exceptions | `--gtest_catch_exceptions=0` |

## Running Specific Tests

### Using CTest (Recommended)
You can run a specific test by using the `-R` option with `ctest`:

```bash
ctest -R "yaml_0" --output-on-failure # yaml_0 (f32_small) is the first test in the example YAML above
```

### Using Direct Test Binary Execution
```bash
# Run specific test cases by pattern
./build/tests/classic/test_gemm --gtest_filter="*GemmTest*small*"

# Run tests with verbose output and custom config
./build/tests/classic/test_gemm -f custom_config.yaml --verbose --gtest_color=yes

# Generate XML test report
./build/tests/classic/test_gemm --gtest_output=xml:test_results.xml
```

# Chapter 3: Introduction to YAML Configuration
AOCL-DLP tests can be configured using YAML files. These files allow you to specify various parameters for the tests, such as matrix sizes, data types, and operation types.

## Example YAML Configuration
Here is an example of a simple YAML configuration file for a GEMM test:
```yaml
gemm_tests:
  # Basic test cases
  # 0
  - name: "f32_small"
    a_type: ["f32"]
    b_type: ["f32"]
    c_type: ["f32"]
    acc_type: ["f32"]
    storage_format: ["row-major"]
    transA: [false, true]
    transB: [false, true]
    m:
      lb: 10
      ub: 20
      step: 5
    n:
      lb: 10
      ub: 10
      step: -1
    k:
      lb: 10
      ub: 10
      step: -1
    alpha: [2.5, 0, -2.5]
    beta: [2.5, 0, -2.5]
    lda: [10, 20, 30]
    ldb:
      lb: 10
      ub: 10
      step: -1
    ldc: 10
    mtagA: ["none","pack"]
    mtagB: ["reorder","pack","none"]   # Matrix B reordering can improve performance
    tolerances:
      relative: 100.0   # rel_tol = epsilon(dtype) * k * relative
      absolute: 50.0    # abs_tol = epsilon(dtype) * k * absolute
  # 1
  - name: "f32_small_with_postops"
    a_type: ["f32"]
    b_type: ["f32"]
    c_type: ["f32"]
    acc_type: ["f32"]
    storage_format: ["row-major"]
    transA: [false, true]
    transB: [false, true]
    m:
      lb: 10
      ub: 20
      step: 5
    n:
      lb: 10
      ub: 10
      step: -1
    k:
      lb: 10
      ub: 10
      step: -1
    alpha: [2.5, 0, -2.5]
    beta: [2.5, 0, -2.5]
    lda: [10, 20, 30]
    ldb:
      lb: 10
      ub: 10
      step: -1
    ldc: 10
    mtagA: ["none","pack"]
    mtagB: ["reorder","pack","none"]   # Matrix B reordering can improve performance
    tolerances:
      relative: 100.0   # rel_tol = epsilon(dtype) * k * relative
      absolute: 50.0    # abs_tol = epsilon(dtype) * k * absolute
    post_operations:
      cartesian: true
      operations:
        - type: "Elementwise-PRELU"
          params:
            alpha_type: "s32"
```

## Chapter 3.1: Introduction to GEMM YAML

GEMM (General Matrix Multiply) tests can be configured using YAML files. The above example demonstrates how to set up various parameters for GEMM tests, including data types, matrix dimensions, and post-operations.
### YAML Parameters Explained
- `name`: A unique identifier for the test case.
- `a_type`, `b_type`, `c_type`, `acc_type`: Data types for matrices A, B, C, and the accumulator.
- `storage_format`: Specifies the storage format (e.g., row-major).
- `transA`, `transB`: Boolean flags indicating whether to transpose matrices A and B.
- `m`, `n`, `k`: Dimensions of the matrices. These can be specified with lower bound (`lb`), upper bound (`ub`),
    and step size (`step`).
- `alpha`, `beta`: Scalars used in the GEMM operation.
- `lda`, `ldb`, `ldc`: Leading dimensions for matrices A, B,
    and C.
- `mtagA`, `mtagB`: Matrix tags for optimization (e.g.,
    packing, reordering).
- `tolerances`: Accuracy tolerance multipliers, `relative` and `absolute`. The effective tolerance is scaled by the data-type epsilon and `k`: `rel_tol = epsilon(dtype) * k * relative` and `abs_tol = epsilon(dtype) * k * absolute`. Either key may be omitted to use the default.
- `post_operations`: Specifies any post-operations to be applied after the GEMM operation, such as element-wise operations.
Post-Operations are explained in detail in the next section [Chapter 3.2: Introduction to Post-Operations YAML](#chapter-32-introduction-to-post-operations-yaml).

Table with valid values for some of the YAML parameters:
| Parameter        | Valid Values                                      | Note                         |
|------------------|---------------------------------------------------|------------------------------|
| `a_type`, `b_type`, `c_type`, `acc_type` | "f32", "bf16", "fp16", "s8", "u8"       | Data types for matrices      |
| `storage_format` | "row-major", "column-major"                      | Specifies the storage format |
| `transA`, `transB` | true, false                                      | Transpose flags               |
| `mtagA`, `mtagB` | "none", "pack", "reorder"                      | Matrix tags for optimization, reorder is not supported for `mtagA`  |
| `lda`, `ldb`, `ldc` | Integer values greater than or equal to the respective matrix dimension | Leading dimensions            |
| `m`, `n`, `k` | Integer values with `lb`, `ub`, and `step`  or by directly specifying the value   | Matrix dimensions            
| `alpha`, `beta` | Double value, internally cast to `acc_type`                             | Scalars for GEMM operation    |

**Note**: Tolerances are read from the YAML as `relative` and `absolute` multipliers (see the parameter description above). The accuracy validator can also check and auto-correct these values -- see [Chapter 4: Validating YAML Configurations](#chapter-4-validating-yaml-configurations).

Specifying single value to `m`, `n`, `k`:
```yaml
m: 10
n: 10
k: 10
```

or

```yaml
m:
    lb: 10
    ub: 10
    step: -1
n: 
    lb: 10
    ub: 10
    step: -1
k: 
    lb: 10
    ub: 10
    step: -1
```

Specifying range to `m`, `n`, `k`:
```yaml
m:
    lb: 10
    ub: 20
    step: 5
n:
    lb: 10
    ub: 12
    step: 2
k:
    lb: 10
    ub: 11
    step: 1
```

Specifying list of values to `m`, `n`, `k`:
```yaml
m: [10, 15, 20]
n: [10, 12]
k: [10, 11]
```

**Note**: Above applies to any other parameters which can take a range of values like `lda`, `ldb`, `ldc`, `alpha`, `beta` etc.

## Chapter 3.2: Introduction to Post-Operations YAML
Post-operations allow you to apply additional operations to the result of the GEMM operation. These operations are applied sequentially after the GEMM computation and can include element-wise operations, bias additions, scaling, and matrix operations. Post-operations are essential for implementing fused operations commonly found in deep learning workloads.

### Post-Operations Structure
```yaml
post_operations:
  cartesian: true/false  # Optional, default: false
  operations:
    - type: "operation_type"
      params:
        param1: value1
        param2: value2  # Single parameter value only
    - type: "another_operation"
      params:
        param1: value1
```

### Cartesian Product Behavior
- `cartesian: true`: Tests all possible combinations of operation parameters
- `cartesian: false`: Uses operations in sequence with parameter iteration

### Supported Post-Operation Types

#### Elementwise Operations

**1. Elementwise-RELU**
Applies ReLU activation function: `max(0, x)`
```yaml
- type: "Elementwise-RELU"
  # No parameters required
```

**2. Elementwise-PRELU**
Applies Parametric ReLU: `x > 0 ? x : alpha * x`
```yaml
- type: "Elementwise-PRELU"
  params:
    alpha: "0.1"           # Alpha values (default: 0.1)
    alpha_type: "f32"     # Data type for alpha (default: f32)
```

**3. Elementwise-GELU-TANH**
Applies GELU activation using tanh approximation
```yaml
- type: "Elementwise-GELU-TANH"
  # No parameters required
```

**4. Elementwise-GELU-ERF**
Applies GELU activation using error function
```yaml
- type: "Elementwise-GELU-ERF"
  # No parameters required
```

**5. Elementwise-SWISH**
Applies Swish activation: `x * sigmoid(alpha * x)`
```yaml
- type: "Elementwise-SWISH"
  params:
    alpha_type: "f32"     # Optional, uses default alpha=1.0
```

**6. Elementwise-TANH**
Applies hyperbolic tangent activation
```yaml
- type: "Elementwise-TANH"
  # No parameters required
```

**7. Elementwise-SIGMOID**
Applies sigmoid activation: `1 / (1 + exp(-x))`
```yaml
- type: "Elementwise-SIGMOID"
  # No parameters required
```

**8. Elementwise-CLIP**
Clips values to specified range: `min(max(x, alpha), beta)`
```yaml
- type: "Elementwise-CLIP"
  params:
    alpha: "-1.0"        # Lower bound (default: -1.0)
    beta: "6.0"            # Upper bound (default: 6.0)
    alpha_type: "f32"            # Data type for lower bound (default: f32)
    beta_type: "f32"              # Data type for upper bound (default: f32)
```

**9. Elementwise-MISH**
Applies Mish activation: `x * tanh(softplus(x))`
```yaml
- type: "Elementwise-MISH"
  # No parameters required
```

#### Bias Operations

**10. Bias**
Adds bias to the result matrix
```yaml
- type: "Bias"
  params:
    bias_type: "f32"      # Required: Data type for bias
    bias_dim: "n"            # Required: "n" for vector, "1" for scalar
```
- `bias_dim: "n"`: Creates bias vector of size N (output columns) filled with 1.0
- `bias_dim: "1"`: Creates single bias value of 1.0
- **Note**: Both `bias_type` and `bias_dim` are required parameters

#### Scaling Operations

**11. Scale**
Applies scaling with optional zero-point
```yaml
- type: "Scale"
  params:
    scale_factor: "2.5"         # Scale factor (default: 2.5)
    scale_factor_type: "f32"   # Data type for scale (default: f32)
    is_power_of_2: "false"     # Whether scale is power of 2 (default: false)
    zero_point_len: "n"           # Optional: "n" for vector, "1" for scalar
    zero_point_type: "s8"        # Optional: Data type for zero-point (default: s8)
```
- If `is_power_of_2: true` and no `scale_factor` specified, defaults to 2.0
- Zero-point is optional; when specified:
  - `zero_point_len: "n"`: Creates vector of size N filled with 0
  - `zero_point_len: "1"`: Creates single zero-point value of 0

#### Matrix Operations

**12. Matrix-Add**
Adds a matrix to the result: `C = C + scale_factor * matrix`
```yaml
- type: "Matrix-Add"
  params:
    scale_factor: "0.8"         # Scale factor for matrix (default: 0.8)
    scale_factor_type: "f32"   # Data type for scale (default: f32)
```
- Creates matrix with dimensions M×N (same as GEMM result) filled with 0.5

**13. Matrix-Mul**
Multiplies result by a matrix: `C = C * scale_factor * matrix`
```yaml
- type: "Matrix-Mul"
  params:
    scale_factor: "1.2"         # Scale factor for matrix (default: 1.2)
    scale_factor_type: "f32"   # Data type for scale (default: f32)
```
- Creates matrix with dimensions M×N (same as GEMM result) filled with 1.0

### Supported Data Types
All post-operation parameters support the following data types:
- **Floating-point**: `f32`, `bf16`
- **Signed integers**: `s8`/`int8`, `s16`/`int16`, `s32`/`int32`, `s4`
- **Unsigned integers**: `u8`/`uint8`, `u16`/`uint16`, `u32`/`uint32`, `u4`

### Complete Example with Multiple Post-Operations
```yaml
gemm_tests:
  - name: "comprehensive_postops_example"
    a_type: ["f32"]
    b_type: ["f32"]
    c_type: ["f32"]
    acc_type: ["f32"]
    storage_format: ["row-major"]
    transA: [false]
    transB: [false]
    m: 16
    n: 16
    k: 16
    alpha: 1.0
    beta: 0.0
    post_operations:
      cartesian: true
      operations:
        # Apply bias first
        - type: "Bias"
          params:
            bias_type: "f32"
            bias_dim: "n"
        # Then apply scaling
        - type: "Scale"
          params:
            scale_factor: "2.0"
            scale_factor_type: "f32"
            is_power_of_2: "false"
        # Finally apply activation
        - type: "Elementwise-RELU"
        # Alternative activation
        - type: "Elementwise-PRELU"
          params:
            alpha: "0.1"
            alpha_type: "f32"
```

### Advanced Configuration Examples

**Quantization Workflow with Zero-Point:**
```yaml
post_operations:
  cartesian: false
  operations:
    - type: "Scale"
      params:
        scale_factor: "127.0"
        scale_factor_type: "f32"
        zero_point_len: "1"
        zero_point_type: "s8"
    - type: "Elementwise-CLIP"
      params:
        alpha: "-128.0"
        beta: "127.0"
        alpha_type: "f32"
        beta_type: "f32"
```

**Activation Function Comparison:**
```yaml
post_operations:
  cartesian: true
  operations:
    - type: "Elementwise-RELU"
    - type: "Elementwise-GELU-TANH"
    - type: "Elementwise-GELU-ERF"
    - type: "Elementwise-SWISH"
      params:
        alpha_type: "f32"
```

### Best Practices
1. **Single Parameter Values**: Post-operation parameters currently support only single values (not arrays)
2. **Cartesian Product**: Enable for comprehensive parameter combinations testing across different operations
3. **Data Type Consistency**: Ensure post-op data types are compatible with your GEMM configuration
4. **Operation Order**: Post-operations are applied in the order specified in the YAML
5. **Performance Testing**: Use different combinations to find optimal configurations for your workload

### Common Use Cases
- **Deep Learning**: Bias + Activation (ReLU, GELU, Swish)
- **Quantization**: Scale with zero-point + Clipping
- **Model Fusion**: Matrix operations for residual connections
- **Optimization**: Testing different activation functions and parameters

# Chapter 4: Validating YAML Configurations

AOCL-DLP ships two helper scripts under `scripts/tools/validators/` that validate (and, for tolerances, repair) the YAML configs used by the tests and benchmarks. Both require PyYAML (`pip install pyyaml`).

## Config Validator

`scripts/tools/validators/validate_yaml_configs.py` checks test configs against the field names, enum values (data types, `mtagA`/`mtagB`, `storage_format`, `product_type`), and post-/pre-operation types accepted by the C++ YAML parser, reporting unknown fields or values with "did you mean" hints. It accepts one or more YAML files or directories (directories are scanned recursively for `*.yaml`/`*.yml`) and exits non-zero if any file fails.

```bash
# Validate a single file or a whole directory of configs
python ./scripts/tools/validators/validate_yaml_configs.py tests/classic/configs/

# Treat warnings (e.g. unknown top-level nodes) as errors
python ./scripts/tools/validators/validate_yaml_configs.py --strict tests/classic/configs/gemm_test_config.yaml
```

## Post-Op Tolerance Validator

`scripts/tools/validators/validate_postop_tolerances.py` uses an error-propagation model to compute the correct `relative`/`absolute` tolerances for a GEMM post-operation chain and compares them against the values in a YAML config. With `--update`, it auto-corrects the tolerances by rewriting them in the YAML file in place.

```bash
# Validate tolerances in a config
python ./scripts/tools/validators/validate_postop_tolerances.py tests/classic/configs/gemm_test_config_postops_basic.yaml

# Auto-correct (rewrite) tolerances in place
python ./scripts/tools/validators/validate_postop_tolerances.py --update tests/classic/configs/gemm_test_config_postops_basic.yaml

# Compute tolerances for a specific post-op chain
python ./scripts/tools/validators/validate_postop_tolerances.py --calculate GELU_ERF,SCALE --dtype bf16 --k 32
```

See `scripts/tools/README_tolerance_validator.md` for the full option list and details of the error-propagation model.

# Appendix: Internal Test Infrastructure

This appendix describes the internal test infrastructure components that are primarily used for development and validation of the testing framework itself.

## Internal Test Types

The AOCL-DLP testing framework includes several internal test files that serve as sanity checks and validation for the testing infrastructure:

### test_comprehensive_postops.cc
- **Purpose**: Comprehensive validation of post-operations functionality
- **Usage**: Internal validation of the post-operations framework
- **Target Audience**: Framework developers

### test_yaml_gemm.cc  
- **Purpose**: Validation of YAML parsing for GEMM configurations
- **Usage**: Ensures YAML parser correctly handles GEMM parameter parsing
- **Target Audience**: Framework developers

### test_postops_yaml.cc
- **Purpose**: Validation of YAML parsing for post-operations configurations  
- **Usage**: Ensures YAML parser correctly handles post-operations parameter parsing
- **Target Audience**: Framework developers

## When to Use Internal Tests

These internal tests are primarily useful for:

1. **Framework Development**: When modifying the testing framework itself
2. **Debugging**: When troubleshooting issues with test configuration parsing
3. **Validation**: Ensuring the testing infrastructure works correctly after changes

## Running Internal Tests

Internal tests can be run using the same ctest commands as regular tests:

```bash
# Run specific internal test
ctest -R "test_comprehensive_postops" --output-on-failure

# Run all internal tests
ctest -R "test_.*" --output-on-failure
```

**Note**: These tests are not typically needed for regular GEMM testing workflows. Use the main GEMM tests documented in the previous chapters for standard testing purposes.
