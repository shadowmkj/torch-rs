# torch-rs 🦀🔥

> _"How bad could it be to build a Neural Network library from scratch?"_

**torch-rs** is an educational, high-performance machine learning library written from scratch in
Rust. It explores tensor computation, strided memory layouts, automatic differentiation (autograd),
and multi-hardware backends (CPU, Apple Silicon Metal, and NVIDIA CUDA) from first principles.

---

## ⚡ Features Implemented So Far

- **Compile-Time Rank Verification**: Built with modern Rust const generics (`Tensor<const D:
  usize>`), ensuring rank mismatches are caught by the compiler before code ever runs.
- **Strided Layout Engine & Zero-Copy Views**: Zero-copy `transpose` / `t`, `slice`, `reshape`, and
  `broadcast_to` using stride arithmetic over shared memory (`Arc<Storage>`), alongside
  `is_contiguous`, `is_compact`, `compaction`, and strided row-major `iter`.
- **Tensor Initializers & Distributions**: `from_vec`, `from_slice`, `from_iter`, `zeros`, `ones`,
  plus uniform (`rand`, `uniform`) and Gaussian (`randn`, `normal`) PRNG factories (with seeded
  variants).
- **Broadcasted Arithmetic & Operators**: Element-wise `add`, `sub`, `mul`, `div`, `neg`, and scalar
  operations with full Rust operator overloading (`+`, `-`, `*`, `/`, `-`).
- **N-Dimensional Matrix Multiplication & Activations**: Generalized `matmul` (supporting 1D
  dot/matrix-vector products, 2D matrices, and batched ND broadcasting) and `relu` activation.
- **Stack-Allocated Metadata & Diagnostics**: Shapes and strides stored as fixed-size stack arrays
  `[usize; D]`, PyTorch-style `Display` formatting, and structured `TensorError` diagnostics via
  `thiserror`.

> Forward tensor computation and `relu` are working — reductions, autograd, and layers are next!

---

## 🚀 Quick Start

Add `torch-rs` to your `Cargo.toml`:

```toml
[dependencies]
torch-rs = { path = "." }
```

### Creating Tensors, Matmul & Activations

```rust
use torch_rs::tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a 2D input tensor and weights
    let x = Tensor::from_vec(vec![1.0, -2.0, 3.0, 4.0], [2, 2])?;
    let w = Tensor::from_vec(vec![0.5, 1.0, -1.0, 2.0], [2, 2])?;
    let bias = Tensor::from_vec(vec![0.1, -0.1], [1, 2])?;

    // Matrix multiply with transposed weights, broadcast-add bias, and apply ReLU
    let linear: Tensor<2> = x.matmul(&w.t()?)?;
    let out = (&linear + &bias).relu()?;

    // Multi-dimensional coordinate to flat storage indexing
    let flat_idx = x.linear_index([1, 1])?;
    assert_eq!(flat_idx, 3);
    assert_eq!(out.shape(), &[2, 2]);

    Ok(())
}
```

---

## 🛠️ Development & Testing

Run all unit tests:

```bash
cargo test
```

Generate and view documentation:

```bash
cargo doc --no-deps --open
```

Run the example runner:

```bash
cargo run --example base
```

---

## 🗺️ Project Roadmap

> [!NOTE]
> The roadmap could change — I haven't made a rigid plan yet, so I'm figuring things out as I go!

- [x] **Phase 1: Foundations**
  - [x] Memory layout & strided indexing mathematics
  - [x] Const-generic rank architecture (`Tensor<const D: usize>`)
  - [x] Structured domain errors (`TensorError`)
  - [x] Core constructors & initializers (`from_vec`, `from_slice`, `from_iter`, `zeros`, `ones`,
        PRNG distributions)
- [x] **Phase 2: Zero-Copy Views, Broadcasting & Layout**
  - [x] Zero-copy transformations (`transpose`, `t`, `slice`, `reshape`)
  - [x] Broadcasting engine with zero-stride synthesis (`broadcast_shape`, `broadcast_to`)
  - [x] Physical memory compaction (`is_contiguous`, `is_compact`, `compaction`) & row-major
        iterator
- [ ] **Phase 3: CPU Kernels & Operations** _(In Progress)_
  - [x] Element-wise arithmetic & operator overloading (`add`, `sub`, `mul`, `div`, `neg`, scalar
        ops)
  - [x] N-dimensional matrix multiplication (`matmul`)
  - [x] ReLU activation (`relu`)
  - [ ] Additional activations & math functions (`sigmoid`, `tanh`, `exp`, `ln`, `powf`, `abs`)
  - [ ] Reduction operations (`sum`, `mean`, `max`)
  - [ ] Parallel acceleration via `rayon`
  - [ ] Zero-sized dimension support
- [ ] **Phase 4: Automatic Differentiation**
  - [ ] Dynamic computation graph (DAG) builder
  - [ ] Reverse-mode automatic differentiation (`loss.backward()`)
  - [ ] Vector-Jacobian products (VJPs) for arithmetic, matmul, activations, and reductions
- [ ] **Phase 5: Neural Network Modules, Optimizers & Backends**
  - [ ] High-level layer abstractions (`nn::Module`, `nn::Linear`)
  - [ ] Loss functions (MSE, CrossEntropy) & optimizers (`SGD`, `Adam`)
  - [ ] GPU storage & compute backends (Metal, CUDA, wgpu)

---

## 📜 License

Licensed under the MIT License.
