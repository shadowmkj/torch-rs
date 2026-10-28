# Parallel Acceleration for Arithmetic Operations via `rayon`

- STATUS: OPEN
- PRIORITY: 100
- TAGS: core,tensor,arithmetic,performance

Implement multi-threaded CPU acceleration for element-wise tensor arithmetic (`add`, `sub`, `mul`,
`div`, `neg`, and scalar operations) using `rayon` chunk iterators and parallel slices.

As tensor dimensions scale to hundreds of thousands or millions of elements (typical in deep
learning activations and weight matrices), single-threaded iterator passes become memory-bandwidth
and CPU-throughput bottlenecks. This task introduces adaptive parallelization that leverages
multi-core host architectures while avoiding thread synchronization overhead on small workloads.

## Technical Requirements & Design

### 1. Adaptive Parallel Thresholding

- Avoid thread-dispatch overhead for small buffers where sequential execution is faster.
- Introduce a tuned threshold (e.g. `PARALLEL_THRESHOLD = 32_768` or `65_536` elements).
- Tensors with `numel < PARALLEL_THRESHOLD` continue using the fast single-threaded sequential path.
- Tensors with `numel >= PARALLEL_THRESHOLD` dispatch workloads across `rayon` worker pools.

### 2. Dual Execution Strategies

- **Contiguous Direct-Memory Path**: When both operands are already contiguous (compact, row-major,
  identical shape):
  - Slice destination storage into disjoint mutable chunks using `par_chunks_mut`.
  - Process corresponding slices of operands directly using SIMD-friendly vector operations without
    per-element multi-dimensional coordinate calculation.
- **Broadcasted / Non-Contiguous Strided Path**: When operands involve arbitrary strides or
  zero-stride broadcasting:
  - Partition the output linear index range into contiguous sub-ranges across worker threads.
  - Each thread computes values for its slice of logical coordinates, converting to physical storage
    indices via linear indexing and writing directly into its assigned output sub-slice without
    cross-thread synchronization or locks.

### 3. Operations In Scope

- Core binary operations: `add`, `sub`, `mul`, `div`.
- Unary operations: `neg`.
- Scalar operations: `add_scalar`, `sub_scalar`, `mul_scalar`, `div_scalar`.

## Checklist

- [ ] Determine and establish an empirical `PARALLEL_THRESHOLD` constant based on CPU cache
      hierarchies (L1/L2/L3) and thread dispatch latencies.
- [ ] Implement contiguous fast-path multi-threading for compact tensors using
      `rayon::slice::ParallelSliceMut` (`par_chunks_mut`).
- [ ] Implement chunked parallel traversal for non-compact or broadcasted operands with zero write
      contention.
- [ ] Integrate parallel dispatch into binary arithmetic (`add`, `sub`, `mul`, `div`), unary
      (`neg`), and scalar operations.
- [ ] Add unit and benchmark tests verifying:
  - Numerical parity between single-threaded and multi-threaded execution paths.
  - Thread safety and absence of race conditions on shared storage.
  - Throughput scaling on large buffers (e.g. $10^6$ elements).
