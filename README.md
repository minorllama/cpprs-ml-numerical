# Machine Learning & numerical methods using C++/CUDA/Rust

Implementation of various numerical algorithms and some neural nets in `rust`, `c++` (using `cuda`, `cuda-oxide`, and `burn` for `rust`). 

* The `cuda-rust/*` directories contain select examples, some from [Oxford CUDA course](https://people.maths.ox.ac.uk/gilesm/cuda/), implemented using NVIDIA's [cuda-oxide](https://github.com/NVIDIA/cuda-rust/tree/main/cuda-oxide). 

* The `cuda-cpp/*` directories contain some examples from [Oxford CUDA course](https://people.maths.ox.ac.uk/gilesm/cuda/) in CUDA: 

    - [cuda-cpp/monte-carlo](https://github.com/minorllama/numerical_algorithms/tree/main/cuda-cpp/monte-carlo) is an an example of using `cuRAND`.

    - [cuda-cpp/tensor-cublas](https://github.com/minorllama/numerical_algorithms/tree/main/cuda-cpp/tensor-cublas) shows using tensor cores and `cuBLAS`.

* For an example of inference with tensorflow in C++, see: [tensorflow C++ inference](https://github.com/minorllama/numerical_algorithms/blob/main/ml/inference-tensorflow-c%2B%2B/the_learning_problem.md).

* The path `ml/two_class_nn` contains implementation of a basic neural net classifier for a two class problem in `rust` and `cpp`, meant as getting-started reference examples for machine learning in C++ and rust.

* [Annotated-Transformer-Rust](https://github.com/minorllama/cpprs-ml-numerical/tree/main/ml/annotated-transformer-rust) is a port of the [Harvard NLP’s The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) (for a refactored python version, [Refactored Annotated Transformer](https://github.com/minorllama/mlearn/tree/main/annotated-transformer))

* Rust implementations for Conjugate gradient, BFGS, L-BFGS methods are included in [optimization](https://github.com/minorllama/cpprs-ml-numerical/blob/main/optimization): for a walk through the theory, see the [optimization readme](https://github.com/minorllama/cpprs-ml-numerical/blob/main/optimization/optimization.md).

* The `recipes` directory contains various numerical recipes, some from [Numerical recipes in C](https://numerical.recipes/book.html).    
