# Requirements Specification: Gate Learner Project (Python)

**Role:** Architect Engineer → Senior Software Engineer

**Status:** Approved
**Target Registry:** PyPI / Internal
**MSRV:** Python 3.12+

## Architect Directives

- **Primary Objective:** Build a Python-based CLI application to train a multilayer perceptron (MLP) from scratch to learn $N$-input logic gates (OR and XOR), record training results to JSON, and visualise them into static image files (PNG).
- **Crate Type:** Python Package with a CLI entry point.
- **Concurrency Model:** Single-threaded for the core training process, but data structures must be picklable for future multi-process hyperparameter tuning.
- **Memory Safety:** Pure Python standard library for core math. Minimal and efficient memory allocation using pre-allocated lists mutated in-place during training.
- **Portability:** Standard Python environment (requires `matplotlib` only for plotting).
- **Documentation Contract:** Fully comply with the "Python Documentation Standard" with doctest coverage on key public functions.

## Functional Requirements (FR)

| ID | Requirement | Owner | Description |
| --- | --- | --- | --- |
| FR-01 | **N-Input MLP Engine** | Senior SE | Implement a multilayer perceptron (MLP) from scratch with a dynamic number of inputs $N$, supporting one or more hidden layers to solve non-linear problems (XOR). |
| FR-02 | **Dataset Generator** | Senior SE | Automatic generator for OR and XOR logic gate truth tables with $N$-inputs (producing $2^N$ input combinations and their target outputs). |
| FR-03 | **Training & Backpropagation** | Senior SE | Training algorithm using the Adam Optimizer with Sigmoid/ReLU activation and Binary Cross Entropy (BCE) loss, written manually without external ML libraries. |
| FR-04 | **Early Stopping Mechanism** | Senior SE | Automatically halt training if the average BCE loss falls below `0.01` ("Already Smart") or if the average loss change is less than `1e-6` over 50 consecutive epochs ("Stuck/Stalled"). |
| FR-05 | **JSON Serialisation** | Senior SE | Save trained model weights and biases, as well as training history (loss and accuracy per epoch), to `.json` files. |
| FR-06 | **Static Plot Generation** | Senior SE | Generate static image files (`.png`) visualising the loss reduction and accuracy improvement curves during training using `matplotlib`. |
| FR-07 | **CLI Interface** | Senior SE | Command-line interface to select the gate type (OR/XOR), number of inputs ($N$), number of epochs, learning rate, batch size, L2 regularisation coefficient, hidden layer sizes, activation type, random seed, and output storage paths. |

## Non-Functional Requirements (NFR)

| ID | Category | Constraint | Validation Method |
| --- | --- | --- | --- |
| NFR-01 | Performance | Training 2-input OR/XOR gates to convergence (Loss < 0.01) must complete in < 1.5 seconds in pure Python. | Benchmark testing using `pyperf`. |
| NFR-02 | Safety | Clean, type-hinted Python code with strict static analysis. | Static analysis via `ruff` verification. |
| NFR-03 | Documentation | Full compliance with strict documentation lints and all doctests must pass. | Execution of `pytest --doctest-modules`. |
| NFR-04 | Robustness | Graceful error handling for I/O failures (e.g., failed to write JSON or PNG files) without causing unexpected crashes. | Integration testing with file write permission failure scenarios. |
