# Machine learning and numerical methods in C++, CUDA, and Rust
![work in progress](https://raw.githubusercontent.com/minorllama/ml-notebooks/refs/heads/main/assets/wip.svg)

A collection of independent examples covering GPU programming, neural networks, optimization, linear algebra, and partial differential equations. Some CUDA exercises are inspired by the [Oxford CUDA course](https://people.maths.ox.ac.uk/gilesm/cuda/). Each directory has its own build and dependencies; this is not a single workspace with one top-level build.

## Getting started

Run commands from the indicated project directory. CPU Rust examples need a Rust toolchain and Cargo; the GPU examples additionally need an NVIDIA GPU, compatible driver and CUDA toolkit. Some projects fetch dependencies when first built. CUDA architecture flags in the Makefiles are defaults and may need to be adjusted for your GPU.

For example, the optimization demo and CPU-only checks for the CUDA streams examples can be run independently:

```sh
cd optimization
cargo run
```

```sh
cd cuda-cpp/streams
make check-cpu
```

The latter checks host-side logic; it does not execute or validate CUDA kernels.

## CUDA examples

| Project | Description | Build and run |
| --- | --- | --- |
| [CUDA C++ Monte Carlo](cuda-cpp/monte-carlo/) | Monte Carlo examples using cuRAND, including buffered and device-side random number generation and a polynomial mode. | See its [README](cuda-cpp/monte-carlo/README.md) for `nvcc`, cuRAND, architecture flags, and arguments. |
| [Tensor cores and cuBLAS](cuda-cpp/tensor-cublas/) | Compares cuBLAS matrix multiplication in FP32, TF32 and FP16 modes with a WMMA tensor-core kernel; reports timing and error against a reference. | `make ARCH=sm_89`, then `./tensor_cublas_example --help`. The program requires compute capability 8.0 or newer; select the architecture for your GPU. |
| [Streams and concurrency](cuda-cpp/streams/) | Demonstrates streams, multithreaded work, pipelining and Laplace iterations, with legacy and per-thread default-stream builds. | `make ARCH=sm_86` builds the eight variants; for example, run `./pipeline_legacy --help`. An OpenMP-capable host compiler is required. |
| [CUDA Rust Monte Carlo](cuda-rust/monte-carlo/) | A Rust CUDA Monte Carlo example using NVIDIA's `cuda-oxide` and the pinned `cuda-rust` dependencies. | See its [README](cuda-rust/monte-carlo/README.md) and [toolchain file](cuda-rust/monte-carlo/rust-toolchain.toml); it uses `cargo oxide run` and requires the CUDA Rust tooling. |

GPU runs require suitable CUDA libraries and hardware. The C++ Monte Carlo guide specifies a toolkit version and a GPU architecture flag; adapt the latter to the target device.

## Machine learning

### Transformer in Rust

[ml/annotated-transformer-rust](ml/annotated-transformer-rust/) implements an encoder–decoder Transformer from [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) using `tch-rs` and LibTorch. It includes model, training, data and translation code, plus a synthetic copy task and tests. The [project README](ml/annotated-transformer-rust/README.md) describes the PyTorch/LibTorch environment and the copy-task command. Check that the installed PyTorch and `tch` versions match before building; the local README contains inconsistent version references and this checkout has no Cargo lockfile.

### Two-class classifier with Burn

[ml/two_class_nn-rust_burn](ml/two_class_nn-rust_burn/) trains a small two-layer classifier using Burn. [generate.py](ml/two_class_nn/data/generate.py) creates the synthetic dataset and initial weights in a binary file; Python's standard library is sufficient for the generator.

```sh
python ml/two_class_nn/data/generate.py
cd ml/two_class_nn-rust_burn
cargo run -- ../two_class_nn/data/model.bin
```

The file path is required by the current implementation even though the usage text mentions a bundled default. Run `cargo run -- --help` for options. CUDA support is optional and must be enabled with `--features cuda`; see the [project README](ml/two_class_nn-rust_burn/README.md). The `ml/two_class_nn` directory in this checkout contains the generator, not a C++ classifier.

### TensorFlow C++ inference

[ml/inference-tensorflow-c++](ml/inference-tensorflow-c++/) trains a synthetic sensor-calibration regression model in Python, exports a SavedModel, and loads it for inference through the TensorFlow C API from C++. [the_learning_problem.md](ml/inference-tensorflow-c%2B%2B/the_learning_problem.md) describes the data, build, inference and comparison with Python. It requires a compatible Python TensorFlow installation, the TensorFlow C library and headers, and a C++ compiler. The model and library must be prepared locally before running the predictor or verification script.

## Optimization

[optimization](optimization/) implements BFGS, L-BFGS and nonlinear Polak–Ribière+ conjugate gradient for smooth unconstrained problems with a supplied objective and gradient. The executable minimizes a coupled quadratic with all three methods. The [theory and API discussion](optimization/optimization.md) explains search directions and line searches.

```sh
cd optimization
cargo run
cargo test
```

## Numerical recipes

- [recipes/linear_algebra](recipes/linear_algebra/) is a safe Rust library with dense, structured and sparse linear algebra, including LU, QR, Cholesky, tridiagonal and banded solvers, and BiCG. Run `cargo test` in that directory to execute its tests.
- [recipes/pdes](recipes/pdes/) provides CPU finite-difference solvers for problems including Burgers, Vlasov, Black–Scholes and Poisson equations. It exposes a Rust API, a [C header](recipes/pdes/include/pde_recipes.h), and [Python ctypes bindings](recipes/pdes/python/bindings.py). The [verification script](recipes/pdes/python/verify.py) compares results with SciPy references.

To build the PDE shared library and run the Python verification from the repository root:

```sh
cd recipes/pdes
cargo build --release
python -m pip install -r python/requirements.txt
python python/verify.py
```

The Python bindings look for the release library under `target/release` by default; `PDE_RECIPES_LIB` can override its location. These implementations are educational numerical examples: verify accuracy, stability and suitability for the intended problem before relying on their results.
