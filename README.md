<div align="center">

# 🧠 AIMLDL

### *MorphNet*

**Rebuilding the AI stack from first principles — matrices in C++23, neural networks in pure Python, a transformer in NumPy, and hand-written CUDA kernels under the matrix engine.**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![NumPy](https://img.shields.io/badge/NumPy-from_scratch-013243?style=flat&logo=numpy&logoColor=white)](https://numpy.org)
[![C++23](https://img.shields.io/badge/C%2B%2B-23-00599C?style=flat&logo=cplusplus&logoColor=white)](https://en.cppreference.com/w/cpp/23)
[![CUDA 13.5](https://img.shields.io/badge/CUDA-13.5-76B900?style=flat&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![pybind11](https://img.shields.io/badge/pybind11-3.1-4B8BBE?style=flat)](https://pybind11.readthedocs.io)
[![CMake 4.3](https://img.shields.io/badge/CMake-4.3-064F8C?style=flat&logo=cmake&logoColor=white)](https://cmake.org)
[![Frameworks](https://img.shields.io/badge/Frameworks-none_by_design-black?style=flat)](https://github.com/RCZ88/MorphNet)
[![Complexity: Advanced](https://img.shields.io/badge/Complexity-Advanced-red?style=flat)](https://github.com/RCZ88/MorphNet)
[![Version](https://img.shields.io/badge/version-v0.4.0-blue?style=flat)](https://github.com/RCZ88/MorphNet)
[![Status: WIP](https://img.shields.io/badge/Status-WIP_·_learning_lab-orange?style=flat)](https://github.com/RCZ88/MorphNet)

</div>

---

## 🎯 Why this exists

Most people learn AI by importing it. This repository is the opposite: **every operation is written by hand**, in order, starting from a single `float` in a `std::vector` and ending at a transformer producing logits over a 300-token vocabulary.

The long-term goal isn't a demo. It's **infrastructure** — the backbone layer: tensor math, autograd, kernels, an inference engine, and the serving path around it. Using PyTorch teaches you the API. Rebuilding it teaches you the machine.

Three rules hold across the whole repo:

1. **No training wheels.** No PyTorch, no TensorFlow, no JAX, no autograd library. `numpy` is the only numerical dependency, and the C++ engine doesn't even use that.
2. **Shapes are the source of truth.** Every operation prints its input and output shapes. If the shapes line up, the math is probably right.
3. **Understand it before you optimize it.** The Python versions are deliberately slow and explicit. The C++/CUDA versions come after, and are measured against them.

---

## 📍 Status at a glance

| Track | State | What it demonstrates |
|-------|-------|----------------------|
| **C++23 matrix engine (CPU)** | 🟡 Ops work; one target fails to link | A tensor's real layout: contiguous storage, strides, transpose, matmul, RAII, move semantics |
| **Compile-time op policies** | 🟢 Compiles | `Operations::Add/Subtract/OuterProd` functors + `OperationTypes` concept driving `operation_kernel<OT>` |
| **CUDA kernels** | 🟡 First pass compiles, GPU path segfaults | Thread/block/grid mapping, shared-memory row cache, `__syncthreads`, `atomicAdd`, host↔device transfers |
| **Python ↔ C++ bridge** | 🟡 Module builds, parts of the API broken | pybind11 `backend` module exposing `Matrix` as `CZM` to Python |
| **Transformer forward pass** | 🟢 Runs end-to-end | Tokenizer → embeddings → 5 pre-LN blocks → tied unembedding → decode |
| **MLP v1 — pure Python** | 🟡 Implemented, loader WIP | Neurons, layers, forward pass and backprop with zero libraries |
| **MLP v2 — NumPy** | 🟡 Implemented, loader WIP | Batched tensors, dropout, LR schedules, L1/L2, Adam, config-driven training |
| **Transformer training** | 🔴 Not started | Needs autograd through attention — the next milestone |
| **Kernel performance work** | 🔴 Planned | Tiling, warp softmax, fused LayerNorm, FlashAttention-style blocking |

> ⚠️ **Everything here is educational.** The weights in `params.json` are hand-written placeholders — the model will produce gibberish on purpose. Correctness is verified by shape contracts and by reproducing known formulas, not by output quality.

---

## ✨ What's inside

| Feature | Description |
|---------|-------------|
| **🧮 Matrix engine from scratch** | C++23 `Matrix` class over a flat `std::vector<float>` with row/column strides, transpose, and multiply/add returning `std::expected` instead of throwing |
| **🎛️ Compile-time operation policies** | `Add`, `Subtract`, and `OuterProd` are stateless functor structs constrained by an `OperationTypes` concept; the same `operation_kernel<OT>` serves CPU and GPU |
| **🚀 CUDA kernels** | Hand-written matmul, elementwise (`+`, `−`, `×`), and sum kernels with explicit block/grid geometry, a shared-memory row cache, `__syncthreads`, and `atomicAdd` accumulation |
| **🐍 Python ↔ C++ bridge** | A pybind11 module (`backend`) that exposes the C++ `Matrix` to Python as `CZM`, with operator overloads mapped to Python's `+ − * %` |
| **🩺 GPU launch introspection** | `MatrixGpuDebug` flags dump block/grid volume, per-axis dimensions, and total iteration count before a kernel runs |
| **🔤 Hand-rolled tokenizer** | Longest-match subword tokenizer over a 300-token toy vocabulary; no `tiktoken`, no `sentencepiece` |
| **🎯 Scaled dot-product attention** | `Q = XW_Q`, `K = XW_K`, `V = XW_V`, scores, `1/√d_k` scaling, and an output projection — written out line by line |
| **🧱 Pre-LN transformer block** | LayerNorm → attention → residual → LayerNorm → GELU FFN → residual, stacked 5 deep |
| **📐 Sinusoidal positional encoding** | Generated from the `sin`/`cos` formula at runtime, not loaded from a table |
| **∫ GELU via numerical integration** | The Gaussian CDF is computed with the trapezoid rule over 10,000 points — no `scipy.special.erf` |
| **🔗 Tied unembedding** | `W_vocab = Eᵀ`, so the output projection reuses the token embedding table |
| **📊 Shape-trace logging** | Every matmul prints `(5, 10) @ (10, 3) = (5, 3)`, turning the forward pass into a readable proof |
| **🧠 MLP with manual backprop** | V1 derives gradients by hand; V2 vectorizes them across batches with NumPy |
| **⚙️ Training utilities** | Inverted dropout, step/exponential/cosine LR schedules, linear warmup, L1/L2 regularization, He init |
| **🗂️ JSON-defined models** | Architecture, weights, and datasets live in versioned JSON — inspectable, diffable, no pickles |
| **📝 Concept notebook** | Excalidraw diagrams recording the C++ memory-model and linear-algebra lessons as they were learned |

Three tracks are runnable today: the **transformer forward pass**, the **C++ CPU matrix ops**, and the **CUDA-backed `JENSEN` demo**. The CUDA *library* path through the Python bridge currently crashes (see [Known rough edges](#known-rough-edges)), and the MLP tracks are complete implementations whose JSON loaders are still being wired up.

---

## 🏗️ Architecture

```mermaid
graph TD
    subgraph ART["Data & manifests"]
        V["vocab.json<br/>300 tokens"]
        E["embeddings.json<br/>300 × 10"]
        PA["params.json<br/>weights + shape contract"]
        N1["NN/V1<br/>net.json · train.json"]
        N2["NN/V2<br/>net.json · train.json"]
    end

    subgraph PY["Python — from scratch"]
        TOK["Longest-match<br/>tokenizer"]
        FWD["Transformer forward pass<br/>attention · LayerNorm · GELU · residuals"]
        MLP1["V1 · pure-Python MLP<br/>manual chain rule"]
        MLP2["V2 · NumPy MLP<br/>dropout · schedulers · L1/L2"]
    end

    subgraph CPP["C++23 + CUDA — chineseSpy"]
        MAT["Matrix engine<br/>strides · RAII · std::expected"]
        OPS["Operation policies<br/>Add · Subtract · OuterProd"]
        KER["CUDA kernels<br/>multiply · operation · sum"]
        BRI["pybind11 bridge<br/>backend · CZM"]
        NOTE["Excalidraw<br/>concept notes"]
    end

    subgraph NEXT["Next up"]
        TILE["Tiled matmul<br/>softmax · layernorm · attention"]
    end

    V --> TOK --> FWD
    E --> FWD
    PA --> FWD
    N1 --> MLP1
    N2 --> MLP2
    MLP1 -->|"redesign"| MLP2
    MLP2 -.->|"training loop"| FWD
    NOTE -.-> MAT
    OPS --> MAT
    MAT --> KER
    KER --> BRI
    BRI -.->|"replace NumPy ops"| MLP2
    KER -.->|"optimize"| TILE
    TILE -.->|"accelerate"| FWD
```

---

## 🔬 The stack, layer by layer

### 1. The math core — `chineseSpy/`

This is where a tensor stops being an abstraction. `Matrix` owns a single contiguous `std::vector<float>` and carries a row stride and a column stride — the same idea PyTorch calls *strides*. Once you've hand-written a transpose and a triple-loop matmul, `torch.matmul` stops being magic.

```cpp
Matrix(int rows, int cols)
    : rows(rows), cols(cols),
      data(rows * cols, 0.0f),
      rowStrides(cols), colStrides(1) {}
```

Two design choices worth studying:

- **Errors are values, not exceptions.** `multiply()` and `add()` return `std::expected<Matrix, std::string>`, so an invalid shape is a compile-time-visible branch rather than a `throw` buried three frames down.
- **Ownership is explicit.** Copy constructor, move constructor, and destructor are all written by hand — the destructor logs every object so you can *see* scope and lifetime in the terminal output.

The default-constructed `Matrix` at the start of `main.cpp` (0×0, next to the heap-allocated ones) is intentional: it's a memory-model exercise, not dead code.

**Templates split across `.hpp` / `.tpp` / `.cpp`.** The class is fully templated on scalar type (`Numeric` concept) and on the operation itself (`OperationTypes` concept). Template bodies live in `Matrix.tpp`, which the header includes at its very bottom — the standard way to keep a templated class header-only without dumping 200 lines into the declaration. `Matrix.cpp` then provides the non-template core (`multiply`, `transform`, `insert`, stream operators) and the explicit instantiations that let other translation units link.

**Operations are values, not strings.** Instead of an enum switch inside the hot loop, each op is a stateless functor:

```cpp
namespace Operations {
    struct Add {
        template <typename T> MORPH_HOST_DEVICE
        float operator()(T a, T b) const { return a + b; }
    };
    template <typename T> concept OperationTypes =
        std::same_as<T, OuterProd> || std::same_as<T, Add> || std::same_as<T, Subtract>;
}
```

That gives three things at once: the compiler inlines the operation away, a wrong operation is a compile error instead of a runtime branch, and the *same* callable can be handed to a CUDA kernel — `__global__ operation_gpu(..., const OT ot, ...)` — because `MORPH_HOST_DEVICE` expands to `__host__ __device__` only under `nvcc`:

```cpp
#ifdef __CUDACC__
    #define MORPH_HOST_DEVICE __host__ __device__
#else
    #define MORPH_HOST_DEVICE
#endif
```

**Execution method is a policy, chosen per matrix.** Every `Matrix` carries a `ProcessingMethod` (`SEQUENTIAL` or `PARALLEL`), defaulting to `PARALLEL`. The operator implementations branch on it: `SEQUENTIAL` runs the triple loop on the CPU, `PARALLEL` calls `operation_kernel(...)` and launches the GPU. Same expression, two backends:

```cpp
Matrix Matrix::operator+(const Matrix &other) const {
    constexpr Add add;
    switch (this->operationMethod) {
        case SEQUENTIAL: { /* CPU loop, returns std::expected */ }
        case PARALLEL:   { return operation_kernel(*this, other, add); }
    }
}
```

One naming trap worth internalizing early: **`operator*` is the elementwise (Hadamard) product, and `operator%` is the matrix product.** `a * b` multiplies element-wise; `a % b` runs the `(m×k)·(k×n)` triple loop. The math is right, the punctuation is inherited history — see [Known rough edges](#known-rough-edges).

### 2. The neural network — `NN/V1` → `NN/V2`

**V1** is deliberately naive: a `Neuron` holds its own weights and activation, and the training loop walks layers backwards computing derivatives by hand.

**V2** keeps the same structure but rebuilds it around NumPy and modern Python 3.12+ features:

```python
type Vector[T: np.generic] = np.ndarray[tuple[int], np.dtype[T]]
type Matrix[T: np.generic] = np.ndarray[tuple[int, int], np.dtype[T]]
type Tensor3[T: np.generic] = np.ndarray[tuple[int, int, int], np.dtype[T]]
```

The typed tensor aliases, dataclasses with a `__getitem__` mixin, `match`-based config dispatch, and `Enum`-driven schedulers are all part of the exercise — learning to write infrastructure-grade Python, not just scripts.

V2 also introduces the pieces that make training real: **inverted dropout**, **mini-batching with shuffling**, **learning-rate schedules**, and **L1/L2 regularization**:

```python
class CosineDecay(Scheduler):
    def get_lr(self, step):
        return lw_ca(self.start, self.max_, self.final,
                     self.warmup_rounds, self.epoch_amount, step)
```

**Adam** landed as the next optimizer, keeping the same object-per-concern shape: momentum and velocity are state that travels with the optimizer, not with the network.

```math
m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t
```
```math
v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2
```
```math
w_t = w_{t-1} - \mathrm{lr}\,\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}
```

```python
class Adam:
    def __init__(self, lr, d_1, d_2, epsi, w_0_shape, b_0_shape):
        self.mt_w = np.zeros(shape=w_0_shape)
        self.vt_w = np.zeros(shape=w_0_shape)
        self.mt_b = np.zeros(shape=b_0_shape)
        self.vt_b = np.zeros(shape=b_0_shape)
```

The first-pass implementation is honest about being a first pass: the two bias-correction denominators are `(1-β)` rather than `(1-β^t)`, and the weight- and bias-shaped state arrays are not yet used separately. Tracked in [Known rough edges](#known-rough-edges).

### 3. The transformer — `NNTOLLM.py`

A single file, read top to bottom, that turns text into tokens and tokens into logits. Nothing is hidden in a library call.

**Tokenization.** Greedy longest-match, descending from 7 characters:

```
"play player playing"
  → ["play", " ", "player", " ", "playing"]
  → token IDs → rows of the embedding table
```

**Attention.** For a sequence of `n` tokens with model width `d_model = 10` and key width `d_k = 3`:

```math
Q = X W_Q,\quad K = X W_K,\quad V = X W_V
```
```latex
A = \frac{QK^\top}{\sqrt{d_k}},\qquad \text{out} = A V W_O
```

> The textbook applies `softmax` to `A` before multiplying by `V`. The current code stops at scaling — applying softmax is on the fix list, and that gap is itself a useful lesson in why the softmax exists.

**The block.** Pre-normalization, residuals, and a GELU feed-forward network:

```math
X' = X + \mathrm{Attn}(\mathrm{LN}(X))
```
```math
X'' = X' + W_2\,\mathrm{GELU}(W_1\,\mathrm{LN}(X') + b_1) + b_2
```

`GELU(x) = x · Φ(x)` is computed by numerically integrating the standard normal PDF — slow, but it makes the definition of `Φ` concrete instead of magic.

**Output.** The final hidden state is projected back into vocabulary space using the *transposed embedding matrix* (`W_vocab = Eᵀ`), scaled by temperature, softmaxed, and argmaxed:

```math
\mathrm{logits} = X_{\text{final}} E^\top \in \mathbb{R}^{n \times 300}
```

Because the model is untrained, the decode step returns real token IDs with no linguistic meaning. That's expected.

**What the run actually looks like.** The shape trace is the documentation:

```text
'X = combineXs(rt)' SHAPE: (5, 10)
'K = X @ W_K' SHAPE: (5, 10) @ (10, 3) = (5, 3)
'Q = X @ W_Q' SHAPE: (5, 10) @ (10, 3) = (5, 3)
'S = Q @ K_T' SHAPE: (5, 3) @ (3, 5) = (5, 5)
'A = S.copy() / math.sqrt(d_k)' SHAPE: (5, 5) / scalar = (5, 5)
'O_head = A @ V' SHAPE: (5, 5) @ (10, 3) = (5, 3)
'O_projection = attn_out @ W_O' SHAPE: (5, 3) @ (3, 10) = (5, 10)
'X_projection = X + O_projection' SHAPE: (5, 10) + (5, 10) = (5, 10)
'X_l = X_projection + FFN' SHAPE: (5, 10) + (5, 10) = (5, 10)
'logits = X @ W_vocab' SHAPE: (5, 10) @ (10, 300) = (5, 300)
```

### 4. The data contracts — `vocab.json`, `embeddings.json`, `params.json`

The JSON files aren't just weights; they're a **specification**. `params.json` declares every intermediate shape the model must produce:

```json
"expected_intermediate_shapes": {
  "X": [3, 10],
  "Q": [3, 3],
  "scores": [3, 3],
  "attention": [3, 3],
  "attention_output": [3, 10],
  "ff_output": [3, 10],
  "logits": [3, 300]
}
```

alongside a `validation_checks` list and an explicit note about which earlier 12-token toy model it supersedes. This is the habit that makes the C++ and CUDA rewrites verifiable: **the contract is written down before the kernel exists.**

| Artifact | Shape | Purpose |
|----------|-------|---------|
| `vocab.json` | 300 tokens | Token ↔ ID map, special tokens `PAD=0`, `UNK=1`, `BOS=2`, `EOS=3` |
| `embeddings.json` | `300 × 10` | Token embedding table `E` (placeholder values) |
| `params.json` | — | Architecture, weights, normalization params, shape manifest |

---

### 5. The GPU path — `chineseSpy/helloAlice.cu`

Everything above eventually has to stop running in a single CPU thread. This file is the first pass at that: the same operators, expressed as CUDA kernels, with the launch geometry written out by hand instead of hidden in a library.

A kernel launch is two numbers. `blockDim` is how many threads share a block (and therefore share memory); `gridDim` is how many blocks. Everything else is index arithmetic. The hard ceiling is one warp's width:

```cpp
inline constexpr unsigned int MAX_THREAD = 32;
```

#### 5.1 The matmul kernel

For `A` of shape `(m, k)` and `B` of shape `(k, n)`, the result is `(m, n)` with the usual inner product:

```math
C[i][j] \;=\; \sum_{p=0}^{k-1} A[i][p]\,B[p][j]
```

The geometry gives every output row its own block, and every output column its own thread along `x`:

```math
\text{blockDim} = \big(\min(n, 32),\; 1,\; \min(k, 32)\big)
```
```math
\text{gridDim} = \Big(\big\lceil n/32 \big\rceil,\; m,\; \big\lceil k/32 \big\rceil\Big)
```

Because `blockDim.y == 1`, `gridDim.y` is exactly `m` — one block per row, so `blockIdx.y` *is* the row index. Threads recover their coordinates from the block and thread IDs:

```math
\text{col} = \text{blockIdx.x}\cdot\text{blockDim.x} + \text{threadIdx.x}
```
```math
\text{row} = \text{blockIdx.y}\cdot\text{blockDim.y} + \text{threadIdx.y}
```

Each block then stages one row of `A` into shared memory, so the row is fetched once per block instead of once per thread:

```cpp
extern __shared__ float cache[];
cache[threadIdx.x] = mat_a[row * k + threadIdx.x];
__syncthreads();                       // no thread reads until all have written
```

`__syncthreads()` is the part that makes this correct rather than fast-looking: without it, a thread can race ahead and read a cache slot another thread hasn't filled. The per-thread reduction over `p` accumulates with an atomic add, because several threads in the block contribute to the same `C[row][col]`:

```math
C[\text{row}][\text{col}] \;\mathrel{+}=\; \text{cache}[p] \cdot B[p][\text{col}]
```

The kernel's debug output is deliberately loud — every block prints its cache fill and coordinates — because the point right now is to *see* the mapping, not to be fast. `MatrixGpuDebug` selects what gets dumped before launch:

```cpp
enum MatrixGpuDebug { VOLUME, XYZ, X, Y, Z, TOTAL_ITER, COMPLETE };
```

#### 5.2 The elementwise kernel

For same-shape operands there is no reduction, so the geometry collapses to a flat sweep — one thread per output element, with `y` covering rows and `x` covering columns:

```math
\text{blockDim} = \big(\min(n, 32),\; \min(m, 32),\; \min(k, 32)\big)
```
```math
\text{gridDim} = \Big(\big\lceil n/32 \big\rceil,\; \big\lceil m/32 \big\rceil,\; \big\lceil k/32 \big\rceil\Big)
```

`OT` is one of the functors from §1, passed by value and inlined:

```math
C[i][j] \;=\; A[i][j] \;\oplus\; B[i][j], \qquad \oplus \in \{+,\,-,\,\times\}
```
```cpp
template<Operations::OperationTypes OT>
__global__ void operation_gpu(const float *mat_a, const float *mat_b,
                              unsigned int m, unsigned int n, const OT ot, float *result) {
    const unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < m && col < n) {
        const unsigned index = row * n + col;
        result[index] = ot(mat_a[index], mat_b[index]);
    }
}
```

The bounds check is the grid-rounding correction: `⌈n/32⌉·32` threads are launched, but only the first `n` columns are real.

#### 5.3 The sum / dot kernel

Reducing a matrix to a scalar uses `atomicAdd`, since any number of threads may land on the same accumulator:

```math
s \;=\; \sum_{r=0}^{m-1}\sum_{c=0}^{n-1} M[r][c]
```

#### 5.4 Host side: one struct owns the whole launch

The host code is wrapped in a `Matrices` struct — a transfer object that holds exactly what a launch needs: the two device buffers, the result buffer, the element count, and the resolved `blockDim` / `gridDim`.

```cpp
typedef struct Matrices {
    float *a = nullptr, *b = nullptr, *cpu_res = nullptr, *result = nullptr;
    size_t size_c;
    dim3 blockDim, gridDim;
} MatrixKernel;
```

Its constructor is the entire host-side setup, in order:

1. `cudaMalloc` the result, `a`, and `b` on the device.
2. `cudaMemcpy(..., cudaMemcpyHostToDevice)` the contents of both `Matrix` objects.
3. Resolve launch geometry from the shapes via `get_block_dim()` / `get_grid_dim()`.
4. Print debug geometry if asked.

The launch itself happens in the wrapper: `kernel<<<gridDim, blockDim, sharedBytes>>>(...)`, then `cudaDeviceSynchronize()`, then `cudaMemcpy(..., cudaMemcpyDeviceToHost)` — the classic allocate → upload → launch → sync → download cycle, with the ergonomics not yet added.

> This file also contains a `main()` for the `JENSEN` demo target, which is why it cannot simply be added to the `AIMLDL` target: two `main()` definitions, one link error.

---

### 6. The Python bridge — `chineseSpy/bridge.cpp`

The last piece of the C++ story is getting it *out* of C++. `pybind11` compiles the matrix engine into a Python extension module named `backend`, so Python can hold a real C++ object instead of a NumPy array pretending to be one.

```cpp
PYBIND11_MODULE(backend, m) {
    m.doc() = "MorphNet C++ computational backend";

    py::class_<Matrix>(m, "CZM")
        .def(py::init<int, int>())
        .def(py::self + py::self)
        .def(float() + py::self)
        .def(py::self * py::self)
        .def(py::self % py::self)
        .def_property_readonly("rows", &Matrix::getRows)
        .def_property_readonly("cols", &Matrix::getCols);
}
```

`py::self` is pybind11's "this operand is the bound type" placeholder. It lets one line declare an operator overload, and the C++ operator does the dispatch — including the `SEQUENTIAL` / `PARALLEL` choice from §1. The Python operator table therefore mirrors C++ exactly, punctuation included:

| Python expression | C++ call | Meaning |
|-------------------|----------|---------|
| `a + b` | `Matrix::operator+(Matrix)` | elementwise add (CPU loop or GPU kernel) |
| `a - b` | `Matrix::operator-(Matrix)` | elementwise subtract |
| `a * b` | `Matrix::operator*(Matrix)` | **elementwise** product |
| `a % b` | `Matrix::operator%(Matrix)` | **matrix** product, `(m×k)·(k×n)` |
| `2.0 * a`, `a * 2.0` | `operator*(T, Matrix)` / `operator*(T)` | scalar scaling |
| `a.transform()` | `Matrix::transform()` | transpose |
| `backend.CZM.dot_static(a, b)` | `Matrix::dot<float>(a, b)` | GPU dot product |
| `a.shape()` | `Matrix::shapeString()` | `"(2x3)"` |

One wrinkle the bridge exposes immediately: the class is named `CZM` in Python while it's `Matrix` in C++, and the bound property `element#` contains a `#`, so it exists but can only be reached through `getattr(m, "element#")` — not `m.element#`. Both are visible in the module's `dir()`.

---

## 🚀 Quick start

### Prerequisites

| Tool | Version used | Notes |
|------|--------------|-------|
| Python | 3.14 (3.12+ required) | V2 uses PEP 695 `type` statements |
| NumPy | latest | Only Python dependency for the transformer |
| C++ compiler | GCC 16 (C++23) | Needs `std::expected` and concepts |
| CUDA toolkit | 13.5 (`nvcc`) | Required for the `JENSEN` and `backend` targets |
| pybind11 | 3.1 | Discovered by `find_package(pybind11 CONFIG)` |
| CMake | 4.3+ | Required by `CMakeLists.txt` |

### 1. Clone and create an environment

```bash
git clone https://github.com/RCZ88/MorphNet.git
cd MorphNet

python3 -m venv .venv
source .venv/bin/activate
pip install numpy
```

> ℹ️ `NNTOLLM.py` currently has an unused `from transformers import GPT2LMHeadModel` at the top. Either comment it out or `pip install transformers` — nothing from the library is used yet.

### 2. Run the transformer

**Run from the repository root** — all model artifacts are loaded by relative path.

```bash
python NNTOLLM.py
```

```text
Input Something: play player playing
```

You'll get a tokenization dump, a few dozen shape lines, and a short string of decoded token IDs.

### 3. Build the C++ and CUDA targets

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
```

Four targets are defined. Their current state is not uniform, so read the table before assuming a failed command means you broke something:

| Target | What it is | State |
|--------|------------|-------|
| `INTRO` | C++ language fundamentals sandbox | 🟢 Builds and runs |
| `JENSEN` | CUDA demo executable (`helloAlice.cu` + `Matrix.cpp`) | 🟢 Builds and runs |
| `backend` | pybind11 extension module over `Matrix` | 🟢 Builds and imports |
| `AIMLDL` | Matrix / memory-model exercise (`main.cpp`) | 🔴 **Fails to link** |

`AIMLDL` fails because `Matrix::operator+` in the `PARALLEL` branch calls `operation_kernel<Add>`, whose explicit template instantiation lives in `helloAlice.cu` — and that file isn't part of the `AIMLDL` target. Adding it isn't a one-line fix, because `helloAlice.cu` also defines `main()` for `JENSEN`. The clean fix is to move the kernels and their instantiations into a `kernels.cu` with no `main()`. Tracked in [Known rough edges](#known-rough-edges).

```bash
./build/INTRO      # language fundamentals
./build/JENSEN     # CUDA demo: builds two matrices, prints them
```

The build cache targets compute 75 while this machine's GPU reports compute 8.9, so the driver JIT-compiles the embedded PTX at launch. Pin the architecture for native SASS:

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=89
```

### 3b. Use the C++ engine from Python

`backend` is a normal Python extension module; point `sys.path` at the build directory:

```python
import sys; sys.path.insert(0, "build")
import backend

m = backend.CZM(2, 3)
print(m.shape(), m.rows, m.cols)   # (2x3) 2 3
```

The CPU paths (`%` matmul, `*` elementwise product, `-`) work, and `transform()` returns the right *shape* — but non-square transposes still write to the wrong offsets. The GPU path through `+` currently segfaults — see [Known rough edges](#known-rough-edges).

### 4. The MLP tracks

The MLP modules (`NN/V1`, `NN/V2`) are **reference implementations**, not runnable trainers yet: V1's loader still expects the older list-shaped `net.json`, and V2 imports a NumPy example module that needs `cffi` and doesn't expose the RNG it expects. Both are small, contained fixes — tracked in [Known rough edges](#known-rough-edges).

---

## 📁 Project structure

```text
AIMLDL/
├── chineseSpy/                  # C++23 + CUDA math core & language sandbox
│   ├── Matrix.hpp               # Matrix declaration, Numeric/OperationTypes concepts,
│   │                            #   ProcessingMethod & KernelSetup enums, debug flags
│   ├── Matrix.tpp               # Template bodies + scalar/elementwise operators
│   ├── Matrix.cpp               # Storage, strides, transpose, triple-loop matmul, insert
│   ├── helloAlice.cu            # CUDA kernels, launch geometry, device buffers, JENSEN main
│   ├── bridge.cpp               # pybind11 module `backend`, class `CZM`
│   ├── bridge.h                 # Interop header stub
│   ├── main.cpp                 # RAII, heap vs stack, move semantics exercise
│   ├── intro.cpp                # C++ fundamentals scratchpad
│   └── Excalidraw/              # Hand-drawn concept notes (cppLEMON.excalidraw.md)
│
├── NN/
│   ├── V1/                      # Pure-Python MLP — no NumPy
│   │   ├── NN_lib.py            # Neuron & Layer primitives
│   │   ├── S1.py                # Forward/backward, sigmoid, He/Xavier init
│   │   ├── net.json             # Topology + neuron state
│   │   └── train.json           # Toy dataset
│   └── V2/                      # NumPy MLP redesign
│       ├── S2.py                # Typed tensors, dropout, schedulers, L1/L2, clipping, Adam
│       ├── net.json
│       └── train.json
│
├── NNTOLLM.py                   # Full transformer forward pass, shape-by-shape
├── params.json                  # Weight + shape contract for the transformer
├── embeddings.json              # 300 × 10 token embeddings
├── vocab.json                   # 300-token longest-match vocabulary
├── main.py                      # PyCharm scaffold (unused)
└── CMakeLists.txt               # Targets: AIMLDL, INTRO, JENSEN, backend
```

---

## 🛠️ Tech stack

| Layer | Technology | Why |
|-------|-----------|-----|
| **Math / memory** | C++23, `std::expected`, `std::vector` | Manual control over layout, lifetime, and error paths |
| **Generic dispatch** | C++20/23 concepts, functor policies, `.tpp` templates | Operation chosen at compile time, inlined, no vtable or string switch |
| **GPU** | CUDA 13.5, `dim3` launch geometry, shared memory, `atomicAdd` | The execution model written out instead of assumed |
| **Interop** | pybind11 3.1 | Expose the real C++ object to Python, not a copy |
| **Numerics** | NumPy (only) | Vectorized ops without hiding the math |
| **Transformer** | Hand-written NumPy forward pass | Every tensor, every reshape, in one file |
| **MLP v1** | Pure Python | Gradients derived and applied by hand |
| **Config** | JSON manifests | Diffable, inspectable, no serialization magic |
| **Build** | CMake 4.3, GCC 16, nvcc 13.5 | C++23 features with strict standard enforcement |
| **Notebook** | Excalidraw | Concepts recorded visually as they're learned |
| **Next** | Kernel optimization | Tiling, warp reductions, fused softmax / LayerNorm |

---

## 🧠 CS topics covered

| Concept | Where it lives |
|---------|----------------|
| **Linear algebra from scratch** | `Matrix` matmul, transpose, and stride arithmetic |
| **Memory layout & cache behavior** | Contiguous `std::vector<float>` with row/column strides |
| **RAII, copy/move semantics** | Hand-written constructors and destructors in `Matrix.cpp` |
| **Error-as-value design** | `std::expected<Matrix, std::string>` throughout the engine |
| **Scaled dot-product attention** | `softmax(QKᵀ/√d_k)V` with learned projections |
| **Transformer architecture** | Pre-LN blocks, residual streams, stacked depth |
| **Layer normalization** | Per-token mean/variance with affine `γ`, `β` |
| **GELU & the Gaussian CDF** | Numerically integrated normal PDF, no `erf` |
| **Sinusoidal positional encoding** | `sin`/`cos` at geometrically spaced frequencies |
| **Weight tying** | Output projection `W_vocab = Eᵀ` |
| **Softmax & temperature decoding** | Greedy argmax over temperature-scaled logits |
| **Longest-match tokenization** | 7-character greedy subword segmentation |
| **Backpropagation** | Manual chain rule and sigmoid derivative in V1 |
| **Weight initialization** | Glorot/Xavier bounds, fan-in scaling |
| **LR scheduling** | Step, exponential, cosine annealing with warmup |
| **Regularization** | Inverted dropout, L1, L2 |
| **Mini-batch SGD** | Shuffled batches, gradient accumulation over `m` samples |
| **Optimizer state** | Adam momentum/velocity buffers living with the optimizer |
| **Compile-time polymorphism** | Functor policies constrained by `OperationTypes`, no virtual dispatch |
| **CPU/GPU policy dispatch** | `ProcessingMethod` picking a triple loop or a kernel launch per matrix |
| **CUDA execution model** | `blockIdx`/`threadIdx` → row/col, `blockDim`/`gridDim` derived from shapes |
| **Shared memory & barriers** | Per-block row cache with `__syncthreads()` before reads |
| **Atomics** | `atomicAdd` for cross-thread accumulation in matmul and reductions |
| **Native extensions** | pybind11 module build, `py::self` operator binding, `PYBIND11_MODULE` |
| **Numerical methods** | Trapezoidal integration for the normal CDF |

---

## 📦 Version history

Versions are repo milestones, not releases — each one marks a layer of the stack becoming real.

| Version | Stage | What shipped | State |
|---------|-------|--------------|-------|
| **v0.1.0** | Phase 0 | `Matrix`: contiguous storage, row/column strides, transpose, triple-loop matmul, `std::expected` error paths, hand-written RAII | CPU ops run |
| **v0.2.0** | Phase 1 | Longest-match tokenizer, 300×10 embeddings, 5 pre-LN blocks, integrated GELU, tied unembedding, temperature decode | Runs end-to-end |
| **v0.3.0** | Phase 2 | MLP V1 (pure Python) → V2 (NumPy): typed tensors, batching, inverted dropout, LR schedules, L1/L2, gradient clipping | Loaders WIP |
| **v0.4.0** | Phase 5 *(pulled forward)* | CUDA matmul / elementwise / sum kernels, block-grid geometry, shared-memory row cache, `Matrices` transfer object, `MatrixGpuDebug`, pybind11 `backend` module, Adam in V2 | Kernels compile; GPU path crashes |
| **v0.5.0** *(next)* | Phase 3 + 5 | Kernel correctness pass (no `free()` on device memory, fixed reduction indexing), autograd through attention | — |

---

## 🗺️ Roadmap

The destination is a complete, self-hosted AI stack — not a model, the machinery underneath it.

- ✅ **Phase 0 — Math core.** Matrix storage, strides, transpose, matmul, error handling in C++23. *(CPU ops run; `AIMLDL` no longer links after the GPU split.)*
- ✅ **Phase 1 — Forward pass.** Tokenizer → embeddings → attention → FFN → logits, in NumPy. *(Runs end-to-end; attention softmax and the final projection are pending — see rough edges.)*
- 🟡 **Phase 2 — Networks from scratch.** MLP forward/backward without frameworks; vectorized redesign in V2; Adam and clipping added. *(Code written, loaders not yet runnable.)*
- ⬜ **Phase 3 — Autograd.** Reverse-mode differentiation through attention, LayerNorm, GELU, and softmax. Train the transformer for real.
- ⬜ **Phase 4 — Tokenizer & data pipeline.** Byte-pair encoding, dataset streaming, reproducible batching.
- 🟡 **Phase 5 — CUDA kernels.** *(Pulled forward.)* First-pass matmul, elementwise, and sum kernels landed with full launch-geometry plumbing and a pybind11 bridge. Remaining: fix device-memory ownership and reduction indexing, then tile the matmul, add warp-level softmax, fused LayerNorm, and FlashAttention-style blocked attention. Benchmark against NumPy at every step.
- ⬜ **Phase 6 — Inference engine.** KV cache, quantization (int8/fp16), continuous batching, sampling strategies.
- ⬜ **Phase 7 — Serving infrastructure.** C ABI, request scheduler, metrics, tracing, and a benchmark harness.
- ⬜ **Phase 8 — Scale-out.** Multi-GPU tensor parallelism and a reproducible training run.

---

## 🧭 Suggested reading order

If you're learning alongside this repo, read the files in this order — each one adds exactly one new idea:

1. **`chineseSpy/Matrix.hpp` → `Matrix.tpp` → `Matrix.cpp`** — what a tensor physically is, and how a template keeps the operator generic.
2. **`NN/V1/NN_lib.py` → `S1.py`** — what a neuron is, and what a gradient is.
3. **`NN/V2/S2.py`** — how the same thing looks when it's vectorized and configurable.
4. **`params.json`** — the shape contract that ties everything together.
5. **`NNTOLLM.py`** — the same primitives, composed into a transformer.
6. **`helloAlice.cu`** — the same operations re-derived as threads and blocks.
7. **`bridge.cpp`** — how C++ hands an object to Python.
8. **`chineseSpy/Excalidraw/`** — the reasoning behind the C++ decisions, drawn out.

---

## ⚠️ Known rough edges

<a id="known-rough-edges"></a>

This is a lab notebook, not a release. Current state, honestly:

| Area | What to know |
|------|--------------|
| **Transformer decode** | Logits are projected from the *embedding* matrix `X` rather than the block output `X_final` — the 5-block stack is currently computed but unused in the final projection |
| **Attention** | Scores are scaled by `1/√d_k` but **softmax is not applied** before multiplying by `V`; the `softmax()` helper is also broken (indexes an empty list) and unused |
| **Positional encoding** | The frequency term is indexed by dimension `j` instead of position `i`, so it doesn't vary across tokens |
| **Activation mismatch** | `params.json` declares `"activation": "relu"`, but the block implements `GELU` |
| **V1 initialization** | `he_init()` uses `√(6/fan_in)` — that's the Glorot/Xavier bound; true He init is `√(2/fan_in)` |
| **V1 weight update** | The update rule uses `(a_prev − δ)` rather than `a_prev · δ`; it's a first-pass derivation, not a correct gradient step |
| **V1 loader** | `loadDatas()` iterates the top-level `net.json` object as if it were the layer list; the file is now `{shape, layers, ...}` |
| **V2 imports** | `rng` is imported from `numpy.random._examples.cffi.extending`, which requires `cffi` and doesn't define an RNG — should be `np.random.default_rng()` |
| **V2 scheduler** | `lw_ca()` branches backwards — warmup triggers when `t > warmup` |
| **V2 data loader** | `inputs` / `evals` tensors are populated before allocation; `run()` isn't wired up yet |
| **C++ matrix copies** | The copy constructor doesn't copy `data`, so copies come back zero-filled |
| **C++ transpose** | `transform()` writes using the *source* strides and never swaps them, so non-square transposes mis-index |
| **`AIMLDL` doesn't link** | `operator+`'s `PARALLEL` branch calls `operation_kernel<Add>`, whose explicit instantiation lives in `helloAlice.cu` — not part of the `AIMLDL` target. That file also defines `main()` for `JENSEN`, so it can't simply be added. |
| **GPU memory ownership** | `Matrices`' destructor calls `free()` on pointers returned by `cudaMalloc` (it needs `cudaFree`). This corrupts the allocator and is the prime suspect for the segfault when `+` runs through `backend`. |
| **GPU buffer size** | `size_c = ceil(rows × cols)` — `ceil` on an integer product is a no-op, a sign the result allocation was guessed rather than derived |
| **Kernel `case` labels** | `case STD_OPER \|\| DOT:` folds to `case 1`, so `DOT` never matches and falls to `default`; the duplicate `throw` after the switch is unreachable |
| **`sum_kernel` indexing** | Uses `r * cols * c` instead of `r * cols + c`, and `atomicAdd`s through a *host* scalar's address — the reduction cannot work as written |
| **`multiply_gpu` race** | Every thread in a block writes `result[row * n + col] = 0` before accumulating, so the zeroing can erase another thread's partial sum |
| **Shared-cache width** | The row cache is written by `threadIdx.x` but read via `threadIdx.z`, and sized by `min(n, 32)` rather than `min(k, 32)`; the two only agree when `n == k` |
| **CUDA arch mismatch** | The build targets compute 75 while this machine's GPU reports 8.9, so the driver JITs PTX at launch; set `CMAKE_CUDA_ARCHITECTURES=89` for native SASS |
| **Bridge `set_value`** | Computes `y * cols * x` instead of `x * cols + y`, so values land on the wrong element |
| **Bridge `of()`** | Exposes `float nums[]` as a single scalar, so passing a Python list raises `TypeError` |
| **Bridge `element#`** | The property name contains `#`, so it is reachable only through `getattr(m, "element#")` |
| **Operator naming** | `*` is the Hadamard product and `%` is matmul — correct math, confusing punctuation |
| **Adam bias correction** | Divides by `(1-β)` instead of `(1-β^t)`, momentum uses `(1-β2)`, and the bias-shaped state buffers are allocated but never used |
| **Build hygiene** | `Matrix.tpp` is listed as a CMake *source* of `backend`, and `Matrix.hpp` includes the libstdc++-internal `<bits/exception_ptr.h>` |
| **Weights** | All transformer matrices are hand-authored placeholders. Output is meaningless by construction. |

Fixing these spans Phase 5 (kernel correctness) and Phase 3 (autograd), and each one is a lesson in why the reference implementations look the way they do.

---

## 🤝 Contributing

This is a personal learning repository, so it isn't accepting feature PRs — but issues pointing out a wrong derivation, a broken shape, or a better way to explain something are genuinely welcome. If you're building something similar, fork it and make it yours.

## 📄 License

No license file yet. Until one is added, treat the code as **all rights reserved**. If this becomes something you want others to build on, MIT or Apache-2.0 are the usual choices for this kind of project.

## 🙏 Acknowledgments

- The transformer architecture: Vaswani et al., *Attention Is All You Need* (2017)
- LayerNorm: Ba, Kiros & Hinton (2016); GELU: Hendrycks & Gimpel (2016)
- `std::expected` for making shape errors part of the type signature
- Excalidraw for the notes that survived the learning process

---

<div align="center">

**Built from scratch, on purpose.**

[Repository](https://github.com/RCZ88/MorphNet) · [Report an Issue](https://github.com/RCZ88/MorphNet/issues)

<sub>If the shapes line up, the math is probably right.</sub>

</div>
