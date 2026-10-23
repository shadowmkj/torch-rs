# Element-wise Unary & Binary Arithmetic

- STATUS: OPEN
- PRIORITY: 100
- TAGS: core,tensor,arithmetic

Implement foundational CPU compute kernels for element-wise arithmetic and
standard Rust operator overloading.

This task introduces core binary operations (`add`, `sub`, `mul`, `div`)
executing over contiguous, arbitrary-strided, and zero-stride broadcasted
tensors. Operations must support automatic broadcasting alignment between
operands, fast linear paths for contiguous buffers, parallelized execution via
`rayon` for large workloads, and ergonomic standard library operator overloading
(`+`, `-`, `*`, `/`) over both borrowed (`&Tensor`) and owned (`Tensor`) handles
without unnecessary data copies.

## Checklist

- [ ] Implement CPU kernels for:
  - Addition, Subtraction, Multiplication, Division (`add`, `sub`, `mul`,
    `div`).
  - Invocations over both contiguous, strided, and zero-stride broadcasted
    buffers.
  - Parallel acceleration using `rayon` chunk iterators for large buffers.
- [ ] Implement operator overloading traits (`std::ops::{Add, Sub, Mul, Div}`)
      for `&Tensor` and `Tensor` to allow natural arithmetic expressions
      (`a + b`, `&a
  - &b`).
