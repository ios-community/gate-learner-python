# Architecture & Design Specification: Gate Learner (Python)

**Role:** Architect Directive → Senior Engineer Blueprint

**Revision:** 0.2.0 | **Toolchain:** Python 3.12+

## Architect Directives

- **Decoupling Rule:** The neural network mathematical logic (`core`) must be completely decoupled from I/O logic (`storage`), visualisation (`plot`), and the user interface (`cli`). Interaction between modules is bridged by pure data transfer objects (DTOs) or standard Python types without circular dependencies.
- **Memory Ownership Constraint:** Avoid repetitive memory allocations inside the training loop. Matrix/vector structures for activations, deltas, and gradients are allocated once at initialisation (`ensure_buffers`) and mutated in-place where possible.
- **Thread Model Requirement:** The training process runs synchronously on the main thread. However, the model structure (`MultilayerPerceptron`) must be picklable (serialisable) so that it can be run within a process pool in the future (e.g., for parallel hyperparameter grid search using `multiprocessing`).
- **Feature Gating:** Provide an optional `visualise` capability (using the `matplotlib` dependency) so that the core engine can still run without graphical dependencies in minimal server environments.

## Senior Engineer Specification

### 1. System Architecture

```text
+-----------------------------------------------------------------------+
|                              CLI Module                               |
|       (Accepts arguments: Gate Type, N-Input, Epochs, LR, Batch, L2)  |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------+-----------------------------------+
|                           Dataset Generator                           |
|             (Generates input combinations & targets for OR/XOR)       |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------+-----------------------------------+
|                           Core ML Engine                              |
|   +---------------------------------------------------------------+   |
|   |                     MultilayerPerceptron                      |   |
|   |  - Forward Pass (Sigmoid / ReLU Activation)                   |   |
|   |  - Gradient Accumulation (BCE Loss)                           |   |
|   +-------------------------------+-------------------------------+   |
|                                   |                                   |
|                                   v                                   |
|   +---------------------------------------------------------------+   |
|   |                        AdamOptimizer                          |   |
|   |  - Parameter Update (L2 Regularisation & Bias Correction)     |   |
|   +-------------------------------+-------------------------------+   |
+-----------------------------------+-----------------------------------+
                                    |
                                    +-----------------------+
                                    |                       |
                                    v                       v
+-----------------------------------+---+               +---+--------------------+
|            Storage Module             |               |  Plot Module (Feature) |
|  - Model Serialisation to JSON        |               |  - Render Loss Curve   |
|  - History Serialisation to JSON      |               |  - Render Accuracy     |
+---------------------------------------+               +------------------------+
```

### 2. Module Structure & Responsibilities

| Module | Path | Responsibility | Architect Constraint |
| --- | --- | --- | --- |
| `__init__` | `src/gate_learner/__init__.py` | Package root, public re-exports. | Clean namespace. |
| `core` | `src/gate_learner/core.py` | Implementation of `Layer`, `MultilayerPerceptron`, activation functions, and `AdamOptimizer`. | Free of external dependencies, efficient in-place memory mutation. |
| `dataset` | `src/gate_learner/dataset.py` | Dynamic generation of OR and XOR truth tables for $N$-inputs. | Produces clean data lists with safety bounds ($N < 20$). |
| `storage` | `src/gate_learner/storage.py` | Saving and loading model weights and training history to/from JSON files. | Uses standard `json` safely without raising unhandled exceptions. |
| `plot` | `src/gate_learner/plot.py` | Generating PNG plots to visualise loss and accuracy per epoch. | Gated under optional `matplotlib` import check. |
| `error` | `src/gate_learner/error.py` | Definition of custom exceptions for centralised error handling. | Inherits from a base `GateLearnerError`. |

### 3. Concurrency & Memory Model

- **Read/Write Path:** During training, weight mutation is performed directly on the internal `Layer` structure. No new lists are allocated within the forward and backward passes to guarantee maximum performance in pure Python.
- **Ownership:** The training function consumes the configuration and returns the updated `MultilayerPerceptron` and `TrainingHistory` to the caller.
