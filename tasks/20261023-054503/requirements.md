# Phase 3: Element-Wise Unary & Binary Arithmetic Requirements

## 1. Functional Scope

### 1.1 Binary Arithmetic Operations
Implement the four core element-wise arithmetic operations between tensors:
- Addition: `add(lhs, rhs)` -> $A + B$
- Subtraction: `sub(lhs, rhs)` -> $A - B$
- Multiplication: `mul(lhs, rhs)` -> $A \odot B$ (Hadamard element-wise product)
- Division: `div(lhs, rhs)` -> $A / B$

### 1.2 Broadcasting Support
- Operations must support operands of differing shapes and ranks using `Tensor::broadcast_shape` and `Tensor::broadcast_to`.
- Output rank: `OUT = max(D1, D2)`.
- If shapes are incompatible according to broadcasting rules, return `TensorError::ShapeMismatch`.
- If device mismatch exists between operands, return `TensorError::DeviceMismatch`.

### 1.3 Scalar Arithmetic
- Support operations between tensors and scalar `f32` primitives:
  - `add_scalar(&self, val: f32) -> Result<Tensor<D>, TensorError>`
  - `sub_scalar(&self, val: f32) -> Result<Tensor<D>, TensorError>`
  - `mul_scalar(&self, val: f32) -> Result<Tensor<D>, TensorError>`
  - `div_scalar(&self, val: f32) -> Result<Tensor<D>, TensorError>`

### 1.4 Operator Overloading (`std::ops`)
- Implement `std::ops::{Add, Sub, Mul, Div}` for:
  - `&Tensor<D> op &Tensor<D>`
  - `Tensor<D> op &Tensor<D>`
  - `&Tensor<D> op Tensor<D>`
  - `Tensor<D> op Tensor<D>`
  - `&Tensor<D> op f32` and `f32 op &Tensor<D>`
  - `Tensor<D> op f32` and `f32 op Tensor<D>`

---

## 2. Performance & Execution Paths

### 2.1 Fast-Path for Contiguous Buffers
- When both operands are compact/contiguous without zero-strides (`is_compact() == true` and shapes match exactly):
  - Bypass coordinate-based indexing and iterate directly across flat slices: `slice_a.iter().zip(slice_b).map(...)`.
  - For large buffers (`numel >= 8192`), utilize multi-threaded parallelism via `rayon` parallel iterators (`par_iter`).

### 2.2 Strided & Broadcasted Fallback
- When operands involve zero-strides (broadcasted) or non-contiguous layouts (transposed/sliced):
  - Utilize the scalar row-major iterator (`iter()`) to zip elements in synchronized logical order.

---

## 3. Invariants & Guarantees
- Non-mutating: Inputs remain unmodified; operations return a newly allocated, compact `Tensor<OUT>`.
- Device safety: Both tensors must reside on the same `Device`.
- Output layout: The resulting tensor must have canonical strides, `offset = 0`, and own its `Storage`.

---

## 4. Test Verification Requirements
- Identity tests: adding zero, multiplying by one.
- Same-shape operations across 1D, 2D, and 3D tensors.
- Broadcasted operations (e.g. `[2, 3] + [3]`, `[3, 1] * [1, 4]`).
- Non-contiguous views (e.g. adding transposed tensors and sliced tensors).
- Operator overloading tests (`a + b`, `a * 2.0`, `3.0 - b`).
- Error handling tests for shape mismatches.
- Zero-copy verification ensuring input storage buffers are untouched.
