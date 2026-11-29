//! Element-wise arithmetic operations and compute kernels.
//!
//! This module implements core binary operations (`add`, `sub`, `mul`, `div`)
//! supporting multi-dimensional broadcasting across arbitrary tensor shapes and ranks.
//!
//! ## Compactness & Memory Guarantees
//!
//! - **Arbitrary Input Layouts**: Arithmetic operations **do not require** either input operand
//!   to be compact or contiguous. Operands can be non-contiguous zero-copy views (e.g. transposed
//!   axes, sliced windows with non-zero offsets, or broadcasted tensors with zero-strides).
//!   Elements are gathered in synchronized logical row-major order via [`iter`](crate::tensor::Tensor::iter).
//! - **Guaranteed Compact Output**: Evaluating the operation computes fresh scalar values into
//!   a newly allocated, dense storage buffer. Therefore, the resulting [`Tensor`] is **always guaranteed
//!   to be 100% compact** with standard canonical row-major strides and `offset = 0`, free of memory
//!   gaps, stride holes, or broadcasted repetitions.

use crate::{
    storage::Storage,
    tensor::{Tensor, error::TensorError},
};
use std::ops::{Add, Div, Mul, Neg, Sub};

impl<const D: usize> Tensor<D> {
    /// Computes the element-wise addition of `self` and `rhs` with automatic broadcasting.
    ///
    /// # Errors
    ///
    /// - Returns [`TensorError::ShapeMismatch`] if shapes cannot be broadcast together.
    /// - Returns [`TensorError::RankMismatch`] if `OUT != max(D, R)`.
    /// - Returns [`TensorError::DeviceMismatch`] if tensors are on different devices.
    pub fn add<const R: usize, const OUT: usize>(
        &self,
        rhs: &Tensor<R>,
    ) -> Result<Tensor<OUT>, TensorError> {
        if self.device != rhs.device {
            return Err(TensorError::DeviceMismatch {
                lhs: format!("{:?}", self.device),
                rhs: format!("{:?}", rhs.device),
            });
        }

        let out_shape: [usize; OUT] = Self::broadcast_shape(&self.shape, &rhs.shape)?;

        let a = self.broadcast_to(out_shape)?;
        let b = rhs.broadcast_to(out_shape)?;

        // Compute element-wise addition across synchronized logical coordinates.
        // Even if `a` or `b` are non-compact (e.g. zero-strides from broadcasting, transposed,
        // or sliced with non-zero offsets), `iter()` automatically resolves logical coordinates
        // to the correct physical indices via `linear_index`.
        // Collecting into a fresh `Vec<f32>` naturally linearizes the result into a clean,
        // contiguous buffer with no memory gaps or stride holes.
        let data: Vec<f32> = a.iter().zip(b.iter()).map(|(x, y)| x + y).collect();

        Tensor::from_vec(data, out_shape)
    }

    /// Computes the element-wise subtraction of `self` and `rhs` with automatic broadcasting.
    ///
    /// # Errors
    ///
    /// - Returns [`TensorError::ShapeMismatch`] if shapes cannot be broadcast together.
    /// - Returns [`TensorError::RankMismatch`] if `OUT != max(D, R)`.
    /// - Returns [`TensorError::DeviceMismatch`] if tensors are on different devices.
    pub fn sub<const R: usize, const OUT: usize>(
        &self,
        rhs: &Tensor<R>,
    ) -> Result<Tensor<OUT>, TensorError> {
        if self.device != rhs.device {
            return Err(TensorError::DeviceMismatch {
                lhs: format!("{:?}", self.device),
                rhs: format!("{:?}", rhs.device),
            });
        }

        let out_shape: [usize; OUT] = Self::broadcast_shape(&self.shape, &rhs.shape)?;

        let a = self.broadcast_to(out_shape)?;
        let b = rhs.broadcast_to(out_shape)?;

        // Similar to add() see line 43
        let data: Vec<f32> = a.iter().zip(b.iter()).map(|(x, y)| x - y).collect();

        Tensor::from_vec(data, out_shape)
    }

    /// Computes the element-wise multiplication (Hadamard product) of `self` and `rhs` with
    /// automatic broadcasting.
    ///
    /// # Errors
    ///
    /// - Returns [`TensorError::ShapeMismatch`] if shapes cannot be broadcast together.
    /// - Returns [`TensorError::RankMismatch`] if `OUT != max(D, R)`.
    /// - Returns [`TensorError::DeviceMismatch`] if tensors are on different devices.
    pub fn mul<const R: usize, const OUT: usize>(
        &self,
        rhs: &Tensor<R>,
    ) -> Result<Tensor<OUT>, TensorError> {
        if self.device != rhs.device {
            return Err(TensorError::DeviceMismatch {
                lhs: format!("{:?}", self.device),
                rhs: format!("{:?}", rhs.device),
            });
        }

        let out_shape: [usize; OUT] = Self::broadcast_shape(&self.shape, &rhs.shape)?;

        let a = self.broadcast_to(out_shape)?;
        let b = rhs.broadcast_to(out_shape)?;

        let data: Vec<f32> = a.iter().zip(b.iter()).map(|(x, y)| x * y).collect();

        Tensor::from_vec(data, out_shape)
    }

    /// Computes the element-wise division of `self` by `rhs` with automatic broadcasting.
    ///
    /// # Errors
    ///
    /// - Returns [`TensorError::ShapeMismatch`] if shapes cannot be broadcast together.
    /// - Returns [`TensorError::RankMismatch`] if `OUT != max(D, R)`.
    /// - Returns [`TensorError::DeviceMismatch`] if tensors are on different devices.
    pub fn div<const R: usize, const OUT: usize>(
        &self,
        rhs: &Tensor<R>,
    ) -> Result<Tensor<OUT>, TensorError> {
        if self.device != rhs.device {
            return Err(TensorError::DeviceMismatch {
                lhs: format!("{:?}", self.device),
                rhs: format!("{:?}", rhs.device),
            });
        }

        let out_shape: [usize; OUT] = Self::broadcast_shape(&self.shape, &rhs.shape)?;

        let a = self.broadcast_to(out_shape)?;
        let b = rhs.broadcast_to(out_shape)?;

        let data: Vec<f32> = a.iter().zip(b.iter()).map(|(x, y)| x / y).collect();

        Tensor::from_vec(data, out_shape)
    }

    /// Computes the element-wise numerical negation of `self`, returning a new tensor with all signs reversed.
    ///
    /// Each element $y_i$ in the resulting tensor is $-x_i$. The output tensor preserves the exact shape
    /// of `self` and is guaranteed to be 100% compact with dense canonical row-major layout, even if
    /// `self` is a non-compact strided view (e.g. transposed or sliced).
    ///
    /// # Examples
    ///
    /// ```
    /// use torch_rs::tensor::Tensor;
    ///
    /// let t = Tensor::from_vec(vec![1.0, -2.5, 3.0, 4.0], [2, 2])?;
    /// let neg_t = t.neg()?;
    ///
    /// assert_eq!(neg_t.shape(), &[2, 2]);
    /// assert_eq!(neg_t.iter().collect::<Vec<f32>>(), vec![-1.0, 2.5, -3.0, -4.0]);
    /// # Ok::<(), torch_rs::tensor::error::TensorError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::ZeroSizedDimension`](crate::tensor::error::TensorError::ZeroSizedDimension)
    /// if creating the resulting tensor fails due to invalid dimensions.
    pub fn neg(&self) -> Result<Tensor<D>, TensorError> {
        let data: Vec<f32> = self.iter().map(|x| -x).collect();
        Tensor::from_vec(data, self.shape)
    }

    /// Adds a scalar value `val` to all elements of the tensor.
    pub fn add_scalar(&self, val: f32) -> Result<Tensor<D>, TensorError> {
        let data: Vec<f32> = self.iter().map(|x| x + val).collect();
        Tensor::from_vec(data, self.shape)
    }

    /// Subtracts a scalar value `val` from all elements of the tensor.
    pub fn sub_scalar(&self, val: f32) -> Result<Tensor<D>, TensorError> {
        let data: Vec<f32> = self.iter().map(|x| x - val).collect();
        Tensor::from_vec(data, self.shape)
    }

    /// Multiplies all elements of the tensor by a scalar value `val`.
    pub fn mul_scalar(&self, val: f32) -> Result<Tensor<D>, TensorError> {
        let data: Vec<f32> = self.iter().map(|x| x * val).collect();
        Tensor::from_vec(data, self.shape)
    }

    /// Divides all elements of the tensor by a scalar value `val`.
    pub fn div_scalar(&self, val: f32) -> Result<Tensor<D>, TensorError> {
        let data: Vec<f32> = self.iter().map(|x| x / val).collect();
        Tensor::from_vec(data, self.shape)
    }

    /// Computes N-dimensional matrix multiplication (`self @ rhs`) following PyTorch/NumPy rules.
    ///
    /// - **1D x 1D** (`[K] @ [K]`): Dot product returning a 0D scalar (`Tensor<0>`).
    /// - **2D x 2D** (`[M, K] @ [K, N]`): Standard matrix multiplication returning `[M, N]`.
    /// - **1D x ND** (`[K] @ [..., K, N]`): Prepends a unit row dimension, performs batched
    ///   matrix multiplication, and squeezes it away (`[..., N]`).
    /// - **ND x 1D** (`[..., M, K] @ [K]`): Appends a unit column dimension, performs batched
    ///   matrix multiplication, and squeezes it away (`[..., M]`).
    /// - **ND x MD** (`[..., M, K] @ [..., K, N]`): Broadcasts leading batch dimensions and
    ///   multiplies each `[M, K]` by `[K, N]` slice, returning `[..., M, N]`.
    ///
    /// Non-compact views (such as transposed, sliced, or broadcasted tensors) are compacted
    /// automatically before multiplication.
    ///
    /// # Errors
    ///
    /// - Returns [`TensorError::DeviceMismatch`] if tensors reside on different devices.
    /// - Returns [`TensorError::ShapeMismatch`] if either tensor is 0-dimensional, if the
    ///   contracting dimensions do not match, or if leading batch dimensions cannot broadcast.
    /// - Returns [`TensorError::RankMismatch`] if `OUT` does not match the expected output rank.
    ///
    /// # Examples
    ///
    /// ```
    /// use torch_rs::tensor::Tensor;
    ///
    /// let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])?;
    /// let b = Tensor::from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], [3, 2])?;
    /// let c: Tensor<2> = a.matmul(&b)?;
    ///
    /// assert_eq!(c.shape(), &[2, 2]);
    /// assert_eq!(c.iter().collect::<Vec<f32>>(), vec![58.0, 64.0, 139.0, 154.0]);
    /// # Ok::<(), torch_rs::tensor::error::TensorError>(())
    /// ```
    pub fn matmul<const R: usize, const OUT: usize>(
        &self,
        rhs: &Tensor<R>,
    ) -> Result<Tensor<OUT>, TensorError> {
        if self.device != rhs.device {
            return Err(TensorError::DeviceMismatch {
                lhs: format!("{:?}", self.device),
                rhs: format!("{:?}", rhs.device),
            });
        }

        if D == 0 || R == 0 {
            return Err(TensorError::ShapeMismatch {
                op: "matmul",
                lhs: self.shape.to_vec(),
                rhs: rhs.shape.to_vec(),
            });
        }

        let expected_out = match (D, R) {
            (1, 1) => 0,
            (1, r) => r - 1,
            (d, 1) => d - 1,
            (d, r) => d.max(r),
        };
        if OUT != expected_out {
            return Err(TensorError::RankMismatch {
                expected: expected_out,
                provided: OUT,
            });
        }

        let (m, k_lhs) = if D == 1 {
            (1, self.shape[0])
        } else {
            (self.shape[D - 2], self.shape[D - 1])
        };
        let (k_rhs, n) = if R == 1 {
            (rhs.shape[0], 1)
        } else {
            (rhs.shape[R - 2], rhs.shape[R - 1])
        };

        if k_lhs != k_rhs {
            return Err(TensorError::ShapeMismatch {
                op: "matmul",
                lhs: self.shape.to_vec(),
                rhs: rhs.shape.to_vec(),
            });
        }
        let k = k_lhs;

        let batch = compute_matmul_batch_layout(&self.shape, &rhs.shape, m * k, k * n)?;
        let batch_rank = batch.shape.len();

        let mut out_shape = [0usize; OUT];
        out_shape[..batch_rank].copy_from_slice(&batch.shape);
        match (D, R) {
            (1, 1) => {}
            (1, _) => out_shape[batch_rank] = n,
            (_, 1) => out_shape[batch_rank] = m,
            (_, _) => {
                out_shape[batch_rank] = m;
                out_shape[batch_rank + 1] = n;
            }
        }

        let a = self.compaction()?;
        let b = rhs.compaction()?;
        let Storage::Cpu(a_data) = &*a.storage;
        let Storage::Cpu(b_data) = &*b.storage;

        let total_batches: usize = batch.shape.iter().product();
        let out_mat_size = m * n;
        let mut out = vec![0.0_f32; total_batches * out_mat_size];
        let mut batch_coords = vec![0usize; batch_rank];

        for batch_idx in 0..total_batches {
            let a_offset: usize = batch_coords
                .iter()
                .zip(batch.lhs_strides.iter())
                .map(|(&c, &s)| c * s)
                .sum();
            let b_offset: usize = batch_coords
                .iter()
                .zip(batch.rhs_strides.iter())
                .map(|(&c, &s)| c * s)
                .sum();

            matmul_2d_kernel(
                &a_data[a_offset..a_offset + m * k],
                &b_data[b_offset..b_offset + k * n],
                &mut out[batch_idx * out_mat_size..(batch_idx + 1) * out_mat_size],
                m,
                k,
                n,
            );

            for dim in (0..batch_rank).rev() {
                batch_coords[dim] += 1;
                if batch_coords[dim] < batch.shape[dim] {
                    break;
                }
                batch_coords[dim] = 0;
            }
        }

        Tensor::from_vec(out, out_shape)
    }
}

struct MatmulBatchLayout {
    shape: Vec<usize>,
    lhs_strides: Vec<usize>,
    rhs_strides: Vec<usize>,
}

/// Computes right-aligned broadcast batch dimensions and element offsets per batch matrix.
fn compute_matmul_batch_layout(
    lhs_shape: &[usize],
    rhs_shape: &[usize],
    lhs_mat_size: usize,
    rhs_mat_size: usize,
) -> Result<MatmulBatchLayout, TensorError> {
    let lhs_batch = if lhs_shape.len() <= 1 {
        &[]
    } else {
        &lhs_shape[..lhs_shape.len() - 2]
    };
    let rhs_batch = if rhs_shape.len() <= 1 {
        &[]
    } else {
        &rhs_shape[..rhs_shape.len() - 2]
    };

    let batch_rank = lhs_batch.len().max(rhs_batch.len());
    let mut shape = vec![0usize; batch_rank];
    let mut lhs_strides = vec![0usize; batch_rank];
    let mut rhs_strides = vec![0usize; batch_rank];

    let mut a_stride = lhs_mat_size;
    let mut b_stride = rhs_mat_size;

    for offset_from_right in 0..batch_rank {
        let idx = batch_rank - 1 - offset_from_right;
        let has_lhs = offset_from_right < lhs_batch.len();
        let has_rhs = offset_from_right < rhs_batch.len();
        let dim_a = if has_lhs {
            lhs_batch[lhs_batch.len() - 1 - offset_from_right]
        } else {
            1
        };
        let dim_b = if has_rhs {
            rhs_batch[rhs_batch.len() - 1 - offset_from_right]
        } else {
            1
        };

        if dim_a == dim_b {
            shape[idx] = dim_a;
            lhs_strides[idx] = if has_lhs && dim_a > 1 { a_stride } else { 0 };
            rhs_strides[idx] = if has_rhs && dim_b > 1 { b_stride } else { 0 };
        } else if dim_a == 1 {
            shape[idx] = dim_b;
            lhs_strides[idx] = 0;
            rhs_strides[idx] = b_stride;
        } else if dim_b == 1 {
            shape[idx] = dim_a;
            lhs_strides[idx] = a_stride;
            rhs_strides[idx] = 0;
        } else {
            return Err(TensorError::ShapeMismatch {
                op: "matmul",
                lhs: lhs_shape.to_vec(),
                rhs: rhs_shape.to_vec(),
            });
        }

        if has_lhs {
            a_stride *= dim_a;
        }
        if has_rhs {
            b_stride *= dim_b;
        }
    }

    Ok(MatmulBatchLayout {
        shape,
        lhs_strides,
        rhs_strides,
    })
}

/// Multiplies dense row-major `[m, k]` and `[k, n]` slices into `out_mat` (`[m, n]`).
fn matmul_2d_kernel(
    a_mat: &[f32],
    b_mat: &[f32],
    out_mat: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    for i in 0..m {
        let a_row = &a_mat[i * k..(i + 1) * k];
        let out_row = &mut out_mat[i * n..(i + 1) * n];
        for (kk, &a_ik) in a_row.iter().enumerate() {
            let b_row = &b_mat[kk * n..(kk + 1) * n];
            for (out_ij, &b_kj) in out_row.iter_mut().zip(b_row.iter()) {
                *out_ij += a_ik * b_kj;
            }
        }
    }
}

// &Tensor<D> + &Tensor<D>
impl<const D: usize> Add<&Tensor<D>> for &Tensor<D> {
    type Output = Tensor<D>;

    fn add(self, rhs: &Tensor<D>) -> Self::Output {
        Tensor::add(self, rhs).expect("Tensor addition failed: shape or device mismatch")
    }
}

// Tensor<D> + &Tensor<D>
impl<const D: usize> Add<&Tensor<D>> for Tensor<D> {
    type Output = Tensor<D>;

    fn add(self, rhs: &Tensor<D>) -> Self::Output {
        Tensor::add(&self, rhs).expect("Tensor addition failed: shape or device mismatch")
    }
}

// &Tensor<D> + Tensor<D>
impl<const D: usize> Add<Tensor<D>> for &Tensor<D> {
    type Output = Tensor<D>;

    fn add(self, rhs: Tensor<D>) -> Self::Output {
        Tensor::add(self, &rhs).expect("Tensor addition failed: shape or device mismatch")
    }
}

// Tensor<D> + Tensor<D>
impl<const D: usize> Add<Tensor<D>> for Tensor<D> {
    type Output = Tensor<D>;

    fn add(self, rhs: Tensor<D>) -> Self::Output {
        Tensor::add(&self, &rhs).expect("Tensor addition failed: shape or device mismatch")
    }
}

// &Tensor<D> - &Tensor<D>
impl<const D: usize> Sub<&Tensor<D>> for &Tensor<D> {
    type Output = Tensor<D>;

    fn sub(self, rhs: &Tensor<D>) -> Self::Output {
        Tensor::sub(self, rhs).expect("Tensor subtraction failed: shape or device mismatch")
    }
}

// Tensor<D> - &Tensor<D>
impl<const D: usize> Sub<&Tensor<D>> for Tensor<D> {
    type Output = Tensor<D>;

    fn sub(self, rhs: &Tensor<D>) -> Self::Output {
        Tensor::sub(&self, rhs).expect("Tensor subtraction failed: shape or device mismatch")
    }
}

// &Tensor<D> - Tensor<D>
impl<const D: usize> Sub<Tensor<D>> for &Tensor<D> {
    type Output = Tensor<D>;

    fn sub(self, rhs: Tensor<D>) -> Self::Output {
        Tensor::sub(self, &rhs).expect("Tensor subtraction failed: shape or device mismatch")
    }
}

// Tensor<D> - Tensor<D>
impl<const D: usize> Sub<Tensor<D>> for Tensor<D> {
    type Output = Tensor<D>;

    fn sub(self, rhs: Tensor<D>) -> Self::Output {
        Tensor::sub(&self, &rhs).expect("Tensor subtraction failed: shape or device mismatch")
    }
}

// &Tensor<D> * &Tensor<D>
impl<const D: usize> Mul<&Tensor<D>> for &Tensor<D> {
    type Output = Tensor<D>;

    fn mul(self, rhs: &Tensor<D>) -> Self::Output {
        Tensor::mul(self, rhs).expect("Tensor multiplication failed: shape or device mismatch")
    }
}

// Tensor<D> * &Tensor<D>
impl<const D: usize> Mul<&Tensor<D>> for Tensor<D> {
    type Output = Tensor<D>;

    fn mul(self, rhs: &Tensor<D>) -> Self::Output {
        Tensor::mul(&self, rhs).expect("Tensor multiplication failed: shape or device mismatch")
    }
}

// &Tensor<D> * Tensor<D>
impl<const D: usize> Mul<Tensor<D>> for &Tensor<D> {
    type Output = Tensor<D>;

    fn mul(self, rhs: Tensor<D>) -> Self::Output {
        Tensor::mul(self, &rhs).expect("Tensor multiplication failed: shape or device mismatch")
    }
}

// Tensor<D> * Tensor<D>
impl<const D: usize> Mul<Tensor<D>> for Tensor<D> {
    type Output = Tensor<D>;

    fn mul(self, rhs: Tensor<D>) -> Self::Output {
        Tensor::mul(&self, &rhs).expect("Tensor multiplication failed: shape or device mismatch")
    }
}

// &Tensor<D> / &Tensor<D>
impl<const D: usize> Div<&Tensor<D>> for &Tensor<D> {
    type Output = Tensor<D>;

    fn div(self, rhs: &Tensor<D>) -> Self::Output {
        Tensor::div(self, rhs).expect("Tensor division failed: shape or device mismatch")
    }
}

// Tensor<D> / &Tensor<D>
impl<const D: usize> Div<&Tensor<D>> for Tensor<D> {
    type Output = Tensor<D>;

    fn div(self, rhs: &Tensor<D>) -> Self::Output {
        Tensor::div(&self, rhs).expect("Tensor division failed: shape or device mismatch")
    }
}

// &Tensor<D> / Tensor<D>
impl<const D: usize> Div<Tensor<D>> for &Tensor<D> {
    type Output = Tensor<D>;

    fn div(self, rhs: Tensor<D>) -> Self::Output {
        Tensor::div(self, &rhs).expect("Tensor division failed: shape or device mismatch")
    }
}

// Tensor<D> / Tensor<D>
impl<const D: usize> Div<Tensor<D>> for Tensor<D> {
    type Output = Tensor<D>;

    fn div(self, rhs: Tensor<D>) -> Self::Output {
        Tensor::div(&self, &rhs).expect("Tensor division failed: shape or device mismatch")
    }
}

// Tensor + f32 and &Tensor + f32
impl<const D: usize> Add<f32> for &Tensor<D> {
    type Output = Tensor<D>;

    fn add(self, rhs: f32) -> Self::Output {
        self.add_scalar(rhs)
            .expect("Failed to add scalar to Tensor")
    }
}

impl<const D: usize> Add<f32> for Tensor<D> {
    type Output = Tensor<D>;

    fn add(self, rhs: f32) -> Self::Output {
        self.add_scalar(rhs)
            .expect("Failed to add scalar to Tensor")
    }
}

impl<const D: usize> Add<&Tensor<D>> for f32 {
    type Output = Tensor<D>;

    fn add(self, rhs: &Tensor<D>) -> Self::Output {
        rhs.add_scalar(self)
            .expect("Failed to add scalar to Tensor")
    }
}

impl<const D: usize> Add<Tensor<D>> for f32 {
    type Output = Tensor<D>;

    fn add(self, rhs: Tensor<D>) -> Self::Output {
        rhs.add_scalar(self)
            .expect("Failed to add scalar to Tensor")
    }
}

// Tensor - f32 and &Tensor - f32
impl<const D: usize> Sub<f32> for &Tensor<D> {
    type Output = Tensor<D>;

    fn sub(self, rhs: f32) -> Self::Output {
        self.sub_scalar(rhs)
            .expect("Failed to subtract scalar from Tensor")
    }
}

impl<const D: usize> Sub<f32> for Tensor<D> {
    type Output = Tensor<D>;

    fn sub(self, rhs: f32) -> Self::Output {
        self.sub_scalar(rhs)
            .expect("Failed to subtract scalar from Tensor")
    }
}

impl<const D: usize> Sub<&Tensor<D>> for f32 {
    type Output = Tensor<D>;

    fn sub(self, rhs: &Tensor<D>) -> Self::Output {
        let data: Vec<f32> = rhs.iter().map(|x| self - x).collect();
        Tensor::from_vec(data, rhs.shape).expect("Failed to subtract Tensor from scalar")
    }
}

impl<const D: usize> Sub<Tensor<D>> for f32 {
    type Output = Tensor<D>;

    fn sub(self, rhs: Tensor<D>) -> Self::Output {
        self - &rhs
    }
}

// Tensor * f32 and &Tensor * f32
impl<const D: usize> Mul<f32> for &Tensor<D> {
    type Output = Tensor<D>;

    fn mul(self, rhs: f32) -> Self::Output {
        self.mul_scalar(rhs)
            .expect("Failed to multiply Tensor by scalar")
    }
}

impl<const D: usize> Mul<f32> for Tensor<D> {
    type Output = Tensor<D>;

    fn mul(self, rhs: f32) -> Self::Output {
        self.mul_scalar(rhs)
            .expect("Failed to multiply Tensor by scalar")
    }
}

impl<const D: usize> Mul<&Tensor<D>> for f32 {
    type Output = Tensor<D>;

    fn mul(self, rhs: &Tensor<D>) -> Self::Output {
        rhs.mul_scalar(self)
            .expect("Failed to multiply scalar by Tensor")
    }
}

impl<const D: usize> Mul<Tensor<D>> for f32 {
    type Output = Tensor<D>;

    fn mul(self, rhs: Tensor<D>) -> Self::Output {
        rhs.mul_scalar(self)
            .expect("Failed to multiply scalar by Tensor")
    }
}

// Tensor / f32 and &Tensor / f32
impl<const D: usize> Div<f32> for &Tensor<D> {
    type Output = Tensor<D>;

    fn div(self, rhs: f32) -> Self::Output {
        self.div_scalar(rhs)
            .expect("Failed to divide Tensor by scalar")
    }
}

impl<const D: usize> Div<f32> for Tensor<D> {
    type Output = Tensor<D>;

    fn div(self, rhs: f32) -> Self::Output {
        self.div_scalar(rhs)
            .expect("Failed to divide Tensor by scalar")
    }
}

impl<const D: usize> Div<&Tensor<D>> for f32 {
    type Output = Tensor<D>;

    fn div(self, rhs: &Tensor<D>) -> Self::Output {
        let data: Vec<f32> = rhs.iter().map(|x| self / x).collect();
        Tensor::from_vec(data, rhs.shape).expect("Failed to divide scalar by Tensor")
    }
}

impl<const D: usize> Div<Tensor<D>> for f32 {
    type Output = Tensor<D>;

    fn div(self, rhs: Tensor<D>) -> Self::Output {
        self / &rhs
    }
}

impl<const D: usize> Neg for Tensor<D> {
    type Output = Tensor<D>;

    fn neg(self) -> Self::Output {
        Tensor::neg(&self).expect("Failed to negate tensor")
    }
}

impl<const D: usize> Neg for &Tensor<D> {
    type Output = Tensor<D>;

    fn neg(self) -> Self::Output {
        Tensor::neg(self).expect("Failed to negate tensor")
    }
}

#[cfg(test)]
mod tests {
    use crate::tensor::{Tensor, error::TensorError};

    #[test]
    fn test_tensor_add_same_shape() -> Result<(), TensorError> {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])?;
        let b = Tensor::from_vec(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0], [2, 3])?;
        let sum = a.add(&b)?;

        assert_eq!(sum.shape(), &[2, 3]);
        let expected = vec![11.0, 22.0, 33.0, 44.0, 55.0, 66.0];
        assert_eq!(sum.iter().collect::<Vec<f32>>(), expected);
        Ok(())
    }

    #[test]
    fn test_tensor_add_broadcast() -> Result<(), TensorError> {
        // [2, 3] + [3] -> [2, 3]
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])?;
        let b = Tensor::from_vec(vec![10.0, 20.0, 30.0], [3])?;
        let sum: Tensor<2> = a.add(&b)?;

        assert_eq!(sum.shape(), &[2, 3]);
        let expected = vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0];
        assert_eq!(sum.iter().collect::<Vec<f32>>(), expected);

        // Commutative check: [3] + [2, 3] -> [2, 3]
        let sum_rev: Tensor<2> = b.add(&a)?;
        assert_eq!(sum_rev.iter().collect::<Vec<f32>>(), expected);

        Ok(())
    }

    #[test]
    fn test_tensor_add_shape_mismatch() -> Result<(), TensorError> {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], [2, 2])?;
        let b = Tensor::from_vec(vec![1.0, 2.0, 3.0], [3])?;
        let err = a.add::<1, 2>(&b);
        assert!(matches!(err, Err(TensorError::ShapeMismatch { .. })));
        Ok(())
    }

    #[test]
    fn test_tensor_sub() -> Result<(), TensorError> {
        let a = Tensor::from_vec(vec![10.0, 20.0, 30.0, 40.0], [2, 2])?;
        let b = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], [2, 2])?;
        let res = a.sub(&b)?;

        assert_eq!(res.shape(), &[2, 2]);
        assert_eq!(
            res.iter().collect::<Vec<f32>>(),
            vec![9.0, 18.0, 27.0, 36.0]
        );

        // Broadcasted sub: [2, 2] - [1, 2] -> [2, 2]
        let c = Tensor::from_vec(vec![1.0, 2.0], [1, 2])?;
        let res_bcast: Tensor<2> = a.sub(&c)?;
        assert_eq!(
            res_bcast.iter().collect::<Vec<f32>>(),
            vec![9.0, 18.0, 29.0, 38.0]
        );

        Ok(())
    }

    #[test]
    fn test_tensor_mul() -> Result<(), TensorError> {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], [2, 2])?;
        let b = Tensor::from_vec(vec![2.0, 3.0, 4.0, 5.0], [2, 2])?;
        let res = a.mul(&b)?;

        assert_eq!(res.shape(), &[2, 2]);
        assert_eq!(res.iter().collect::<Vec<f32>>(), vec![2.0, 6.0, 12.0, 20.0]);

        // Broadcasted mul: [2, 2] * [2, 1] -> [2, 2]
        let col = Tensor::from_vec(vec![10.0, 100.0], [2, 1])?;
        let res_bcast: Tensor<2> = a.mul(&col)?;
        assert_eq!(
            res_bcast.iter().collect::<Vec<f32>>(),
            vec![10.0, 20.0, 300.0, 400.0]
        );

        Ok(())
    }

    #[test]
    fn test_tensor_div() -> Result<(), TensorError> {
        let a = Tensor::from_vec(vec![10.0, 20.0, 30.0, 40.0], [2, 2])?;
        let b = Tensor::from_vec(vec![2.0, 4.0, 5.0, 8.0], [2, 2])?;
        let res = a.div(&b)?;

        assert_eq!(res.shape(), &[2, 2]);
        assert_eq!(res.iter().collect::<Vec<f32>>(), vec![5.0, 5.0, 6.0, 5.0]);

        // Broadcasted div: [2, 2] / [2] -> [2, 2]
        let row = Tensor::from_vec(vec![2.0, 10.0], [2])?;
        let res_bcast: Tensor<2> = a.div(&row)?;
        assert_eq!(
            res_bcast.iter().collect::<Vec<f32>>(),
            vec![5.0, 2.0, 15.0, 4.0]
        );

        Ok(())
    }

    #[test]
    fn test_std_ops_arithmetic() -> Result<(), TensorError> {
        let a = Tensor::from_vec(vec![10.0, 20.0, 30.0, 40.0], [2, 2])?;
        let b = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], [2, 2])?;

        // &Tensor + &Tensor, Tensor + &Tensor, &Tensor + Tensor, Tensor + Tensor
        let add_ref_ref = &a + &b;
        let add_val_ref = a.clone() + &b;
        let add_ref_val = &a + b.clone();
        let add_val_val = a.clone() + b.clone();
        let expected_add = vec![11.0, 22.0, 33.0, 44.0];
        assert_eq!(add_ref_ref.iter().collect::<Vec<f32>>(), expected_add);
        assert_eq!(add_val_ref.iter().collect::<Vec<f32>>(), expected_add);
        assert_eq!(add_ref_val.iter().collect::<Vec<f32>>(), expected_add);
        assert_eq!(add_val_val.iter().collect::<Vec<f32>>(), expected_add);

        // Sub
        let sub_ref_ref = &a - &b;
        let sub_val_ref = a.clone() - &b;
        let sub_ref_val = &a - b.clone();
        let sub_val_val = a.clone() - b.clone();
        let expected_sub = vec![9.0, 18.0, 27.0, 36.0];
        assert_eq!(sub_ref_ref.iter().collect::<Vec<f32>>(), expected_sub);
        assert_eq!(sub_val_ref.iter().collect::<Vec<f32>>(), expected_sub);
        assert_eq!(sub_ref_val.iter().collect::<Vec<f32>>(), expected_sub);
        assert_eq!(sub_val_val.iter().collect::<Vec<f32>>(), expected_sub);

        // Mul
        let mul_ref_ref = &a * &b;
        let mul_val_ref = a.clone() * &b;
        let mul_ref_val = &a * b.clone();
        let mul_val_val = a.clone() * b.clone();
        let expected_mul = vec![10.0, 40.0, 90.0, 160.0];
        assert_eq!(mul_ref_ref.iter().collect::<Vec<f32>>(), expected_mul);
        assert_eq!(mul_val_ref.iter().collect::<Vec<f32>>(), expected_mul);
        assert_eq!(mul_ref_val.iter().collect::<Vec<f32>>(), expected_mul);
        assert_eq!(mul_val_val.iter().collect::<Vec<f32>>(), expected_mul);

        // Div
        let div_ref_ref = &a / &b;
        let div_val_ref = a.clone() / &b;
        let div_ref_val = &a / b.clone();
        let div_val_val = a.clone() / b;
        let expected_div = vec![10.0, 10.0, 10.0, 10.0];
        assert_eq!(div_ref_ref.iter().collect::<Vec<f32>>(), expected_div);
        assert_eq!(div_val_ref.iter().collect::<Vec<f32>>(), expected_div);
        assert_eq!(div_ref_val.iter().collect::<Vec<f32>>(), expected_div);
        assert_eq!(div_val_val.iter().collect::<Vec<f32>>(), expected_div);

        Ok(())
    }

    #[test]
    fn test_std_ops_scalar() -> Result<(), TensorError> {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], [2, 2])?;

        // Add scalar
        let res = &a + 10.0;
        assert_eq!(
            res.iter().collect::<Vec<f32>>(),
            vec![11.0, 12.0, 13.0, 14.0]
        );
        let res = 10.0 + &a;
        assert_eq!(
            res.iter().collect::<Vec<f32>>(),
            vec![11.0, 12.0, 13.0, 14.0]
        );
        let res = a.clone() + 10.0;
        assert_eq!(
            res.iter().collect::<Vec<f32>>(),
            vec![11.0, 12.0, 13.0, 14.0]
        );
        let res = 10.0 + a.clone();
        assert_eq!(
            res.iter().collect::<Vec<f32>>(),
            vec![11.0, 12.0, 13.0, 14.0]
        );

        // Sub scalar
        let res = &a - 1.0;
        assert_eq!(res.iter().collect::<Vec<f32>>(), vec![0.0, 1.0, 2.0, 3.0]);
        let res = 10.0 - &a;
        assert_eq!(res.iter().collect::<Vec<f32>>(), vec![9.0, 8.0, 7.0, 6.0]);
        let res = a.clone() - 1.0;
        assert_eq!(res.iter().collect::<Vec<f32>>(), vec![0.0, 1.0, 2.0, 3.0]);
        let res = 10.0 - a.clone();
        assert_eq!(res.iter().collect::<Vec<f32>>(), vec![9.0, 8.0, 7.0, 6.0]);

        // Mul scalar
        let res = &a * 2.0;
        assert_eq!(res.iter().collect::<Vec<f32>>(), vec![2.0, 4.0, 6.0, 8.0]);
        let res = 2.0 * &a;
        assert_eq!(res.iter().collect::<Vec<f32>>(), vec![2.0, 4.0, 6.0, 8.0]);
        let res = a.clone() * 2.0;
        assert_eq!(res.iter().collect::<Vec<f32>>(), vec![2.0, 4.0, 6.0, 8.0]);
        let res = 2.0 * a.clone();
        assert_eq!(res.iter().collect::<Vec<f32>>(), vec![2.0, 4.0, 6.0, 8.0]);

        // Div scalar
        let res = &a / 2.0;
        assert_eq!(res.iter().collect::<Vec<f32>>(), vec![0.5, 1.0, 1.5, 2.0]);
        let res = 12.0 / &a;
        assert_eq!(res.iter().collect::<Vec<f32>>(), vec![12.0, 6.0, 4.0, 3.0]);
        let res = a.clone() / 2.0;
        assert_eq!(res.iter().collect::<Vec<f32>>(), vec![0.5, 1.0, 1.5, 2.0]);
        let res = 12.0 / a;
        assert_eq!(res.iter().collect::<Vec<f32>>(), vec![12.0, 6.0, 4.0, 3.0]);

        Ok(())
    }

    #[test]
    fn test_std_ops_same_rank_broadcasting() -> Result<(), TensorError> {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])?;
        let b = Tensor::from_vec(vec![10.0, 20.0, 30.0], [1, 3])?;

        let res = &a + &b;
        assert_eq!(res.shape(), &[2, 3]);
        assert_eq!(
            res.iter().collect::<Vec<f32>>(),
            vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]
        );
        Ok(())
    }

    #[test]
    #[should_panic(expected = "Tensor addition failed")]
    fn test_std_ops_shape_mismatch() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], [2, 2]).unwrap();
        let b = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]).unwrap();

        let _ = &a + &b;
    }

    #[test]
    fn test_div_by_zero() -> Result<(), TensorError> {
        let a = Tensor::from_vec(vec![1.0, -2.0, 0.0], [3])?;
        let b = Tensor::from_vec(vec![0.0, 0.0, 0.0], [3])?;

        let res = &a / &b;
        let data: Vec<f32> = res.iter().collect();
        assert_eq!(data[0], f32::INFINITY);
        assert_eq!(data[1], f32::NEG_INFINITY);
        assert!(data[2].is_nan());

        let res_scalar = &a / 0.0;
        let data_scalar: Vec<f32> = res_scalar.iter().collect();
        assert_eq!(data_scalar[0], f32::INFINITY);
        assert_eq!(data_scalar[1], f32::NEG_INFINITY);
        assert!(data_scalar[2].is_nan());

        Ok(())
    }

    #[test]
    fn test_arithmetic_produces_compact_output() -> Result<(), TensorError> {
        // Create non-compact transposed tensor
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])?;
        let a_t = a.transpose(0, 1)?;
        assert!(!a_t.is_compact());

        let b = Tensor::from_vec(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0], [3, 2])?;
        assert!(b.is_compact());

        let sum = &a_t + &b;
        assert!(sum.is_compact());
        assert_eq!(sum.shape(), &[3, 2]);
        // a_t elements row-major:
        // [1, 4]
        // [2, 5]
        // [3, 6]
        // + b:
        // [10, 20]
        // [30, 40]
        // [50, 60]
        assert_eq!(
            sum.iter().collect::<Vec<f32>>(),
            vec![11.0, 24.0, 32.0, 45.0, 53.0, 66.0]
        );

        Ok(())
    }

    #[test]
    fn test_tensor_neg() -> Result<(), TensorError> {
        let a = Tensor::from_vec(vec![1.0, -2.5, 0.0, 4.0], [2, 2])?;

        // Inherent method
        let neg_method = a.neg()?;
        assert_eq!(neg_method.shape(), &[2, 2]);
        assert_eq!(
            neg_method.iter().collect::<Vec<f32>>(),
            vec![-1.0, 2.5, 0.0, -4.0]
        );

        // Borrowed operator: -&a
        let neg_ref = -&a;
        assert_eq!(neg_ref.shape(), &[2, 2]);
        assert_eq!(
            neg_ref.iter().collect::<Vec<f32>>(),
            vec![-1.0, 2.5, 0.0, -4.0]
        );

        // Double negation: -(-&a)
        let double_neg = -(-&a);
        assert_eq!(
            double_neg.iter().collect::<Vec<f32>>(),
            vec![1.0, -2.5, 0.0, 4.0]
        );

        // Owned operator: -a
        let neg_val = -a;
        assert_eq!(
            neg_val.iter().collect::<Vec<f32>>(),
            vec![-1.0, 2.5, 0.0, -4.0]
        );

        // Non-compact transposed tensor
        let b = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])?;
        let b_t = b.transpose(0, 1)?;
        assert!(!b_t.is_compact());

        let neg_b_t = -&b_t;
        assert!(neg_b_t.is_compact());
        assert_eq!(neg_b_t.shape(), &[3, 2]);
        assert_eq!(
            neg_b_t.iter().collect::<Vec<f32>>(),
            vec![-1.0, -4.0, -2.0, -5.0, -3.0, -6.0]
        );

        Ok(())
    }

    #[test]
    fn test_tensor_matmul_rectangular_and_identity() -> Result<(), TensorError> {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])?;
        let b = Tensor::from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], [3, 2])?;

        // [2, 3] @ [3, 2] -> [2, 2]
        let ab: Tensor<2> = a.matmul(&b)?;
        assert!(ab.is_compact());
        assert_eq!(ab.shape(), &[2, 2]);
        assert_eq!(
            ab.iter().collect::<Vec<f32>>(),
            vec![58.0, 64.0, 139.0, 154.0]
        );

        // [3, 2] @ [2, 3] -> [3, 3]
        let ba: Tensor<2> = b.matmul(&a)?;
        assert!(ba.is_compact());
        assert_eq!(ba.shape(), &[3, 3]);
        assert_eq!(
            ba.iter().collect::<Vec<f32>>(),
            vec![39.0, 54.0, 69.0, 49.0, 68.0, 87.0, 59.0, 82.0, 105.0]
        );

        // Identity multiplication: I @ A == A
        let eye = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0], [2, 2])?;
        let eye_a: Tensor<2> = eye.matmul(&a)?;
        assert_eq!(eye_a.shape(), &[2, 3]);
        assert_eq!(
            eye_a.iter().collect::<Vec<f32>>(),
            a.iter().collect::<Vec<f32>>()
        );

        Ok(())
    }

    #[test]
    fn test_tensor_matmul_vectors_and_1x1() -> Result<(), TensorError> {
        // Dot product with 2D row/col vectors: [1, 3] @ [3, 1] -> [1, 1]
        let row = Tensor::from_vec(vec![2.0, -3.0, 4.0], [1, 3])?;
        let col = Tensor::from_vec(vec![5.0, 6.0, -1.0], [3, 1])?;
        let dot: Tensor<2> = row.matmul(&col)?;
        assert_eq!(dot.shape(), &[1, 1]);
        assert_eq!(dot.iter().collect::<Vec<f32>>(), vec![-12.0]);

        // Outer product: [3, 1] @ [1, 2] -> [3, 2]
        let lhs = Tensor::from_vec(vec![1.0, 2.0, 3.0], [3, 1])?;
        let rhs = Tensor::from_vec(vec![10.0, 20.0], [1, 2])?;
        let outer: Tensor<2> = lhs.matmul(&rhs)?;
        assert_eq!(outer.shape(), &[3, 2]);
        assert_eq!(
            outer.iter().collect::<Vec<f32>>(),
            vec![10.0, 20.0, 20.0, 40.0, 30.0, 60.0]
        );

        // 1x1 @ 1x1 -> 1x1
        let s1 = Tensor::from_vec(vec![3.5], [1, 1])?;
        let s2 = Tensor::from_vec(vec![-2.0], [1, 1])?;
        let s_out: Tensor<2> = s1.matmul(&s2)?;
        assert_eq!(s_out.shape(), &[1, 1]);
        assert_eq!(s_out.iter().collect::<Vec<f32>>(), vec![-7.0]);

        Ok(())
    }

    #[test]
    fn test_tensor_matmul_1d_combinations() -> Result<(), TensorError> {
        // 1D @ 1D -> 0D scalar dot product
        let v1 = Tensor::from_vec(vec![2.0, -3.0, 4.0], [3])?;
        let v2 = Tensor::from_vec(vec![5.0, 6.0, -1.0], [3])?;
        let dot: Tensor<0> = v1.matmul(&v2)?;
        assert_eq!(dot.shape(), &[]);
        assert_eq!(dot.get([])?, -12.0);

        // 2D @ 1D -> 1D: [2, 3] @ [3] -> [2]
        let mat = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])?;
        let vec_rhs = Tensor::from_vec(vec![1.0, 2.0, 3.0], [3])?;
        let mv: Tensor<1> = mat.matmul(&vec_rhs)?;
        assert_eq!(mv.shape(), &[2]);
        assert_eq!(mv.iter().collect::<Vec<f32>>(), vec![14.0, 32.0]);

        // 1D @ 2D -> 1D: [2] @ [2, 3] -> [3]
        let vec_lhs = Tensor::from_vec(vec![10.0, 20.0], [2])?;
        let vm: Tensor<1> = vec_lhs.matmul(&mat)?;
        assert_eq!(vm.shape(), &[3]);
        assert_eq!(vm.iter().collect::<Vec<f32>>(), vec![90.0, 120.0, 150.0]);

        // 3D @ 1D -> 2D: [2, 2, 3] @ [3] -> [2, 2]
        let batch_lhs = Tensor::from_vec((1..=12).map(|x| x as f32).collect(), [2, 2, 3])?;
        let bmv: Tensor<2> = batch_lhs.matmul(&vec_rhs)?;
        assert_eq!(bmv.shape(), &[2, 2]);
        assert_eq!(
            bmv.iter().collect::<Vec<f32>>(),
            vec![14.0, 32.0, 50.0, 68.0]
        );

        // 1D @ 3D -> 2D: [3] @ [2, 3, 2] -> [2, 2]
        let batch_rhs = Tensor::from_vec((1..=12).map(|x| x as f32).collect(), [2, 3, 2])?;
        let bvm: Tensor<2> = vec_rhs.matmul(&batch_rhs)?;
        assert_eq!(bvm.shape(), &[2, 2]);
        assert_eq!(
            bvm.iter().collect::<Vec<f32>>(),
            vec![22.0, 28.0, 58.0, 64.0]
        );

        Ok(())
    }

    #[test]
    fn test_tensor_matmul_batched_and_broadcasted() -> Result<(), TensorError> {
        // 3D @ 3D: [2, 2, 3] @ [2, 3, 2] -> [2, 2, 2]
        let a3 = Tensor::from_vec((1..=12).map(|x| x as f32).collect(), [2, 2, 3])?;
        let b3 = Tensor::from_vec(
            vec![
                1.0, 0.0, 0.0, 1.0, 1.0, 1.0, // batch 0
                2.0, 0.0, 0.0, 2.0, 0.0, 0.0, // batch 1
            ],
            [2, 3, 2],
        )?;
        let c3: Tensor<3> = a3.matmul(&b3)?;
        assert!(c3.is_compact());
        assert_eq!(c3.shape(), &[2, 2, 2]);
        assert_eq!(
            c3.iter().collect::<Vec<f32>>(),
            vec![4.0, 5.0, 10.0, 11.0, 14.0, 16.0, 20.0, 22.0]
        );

        // 3D @ 2D broadcast: [2, 2, 3] @ [3, 2] -> [2, 2, 2]
        let b2 = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], [3, 2])?;
        let c3_bcast: Tensor<3> = a3.matmul(&b2)?;
        assert_eq!(c3_bcast.shape(), &[2, 2, 2]);
        assert_eq!(
            c3_bcast.iter().collect::<Vec<f32>>(),
            vec![4.0, 5.0, 10.0, 11.0, 16.0, 17.0, 22.0, 23.0]
        );

        // 2D @ 3D broadcast: [2, 3] @ [2, 3, 2] -> [2, 2, 2]
        let a2 = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])?;
        let c23: Tensor<3> = a2.matmul(&b3)?;
        assert_eq!(c23.shape(), &[2, 2, 2]);
        assert_eq!(
            c23.iter().collect::<Vec<f32>>(),
            vec![4.0, 5.0, 10.0, 11.0, 2.0, 4.0, 8.0, 10.0]
        );

        // 4D @ 3D with batch broadcasting & non-compact transpose:
        // [2, 1, 2, 3] @ [3, 3, 2] -> [2, 3, 2, 2]
        let a4_base = Tensor::from_vec((1..=12).map(|x| x as f32).collect(), [2, 1, 3, 2])?;
        let a4 = a4_base.transpose(2, 3)?;
        assert!(!a4.is_compact());
        let b3_broad = Tensor::from_vec(
            vec![
                1.0, 0.0, 0.0, 1.0, 0.0, 0.0, // batch 0
                0.0, 1.0, 1.0, 0.0, 0.0, 0.0, // batch 1
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, // batch 2
            ],
            [3, 3, 2],
        )?;
        let c4: Tensor<4> = a4.matmul(&b3_broad)?;
        assert!(c4.is_compact());
        assert_eq!(c4.shape(), &[2, 3, 2, 2]);
        assert_eq!(
            c4.iter().collect::<Vec<f32>>(),
            vec![
                1.0, 3.0, 2.0, 4.0, 3.0, 1.0, 4.0, 2.0, 9.0, 9.0, 12.0, 12.0, // b0
                7.0, 9.0, 8.0, 10.0, 9.0, 7.0, 10.0, 8.0, 27.0, 27.0, 30.0, 30.0, // b1
            ]
        );

        Ok(())
    }

    #[test]
    fn test_tensor_matmul_non_compact_views() -> Result<(), TensorError> {
        // Transposed rhs: X @ W^T
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2])?;
        let w = Tensor::from_vec(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0], [4, 2])?;
        let w_t = w.t()?;
        assert!(!w_t.is_compact());

        let out: Tensor<2> = x.matmul(&w_t)?;
        assert!(out.is_compact());
        assert_eq!(out.shape(), &[3, 4]);
        assert_eq!(
            out.iter().collect::<Vec<f32>>(),
            vec![
                50.0, 110.0, 170.0, 230.0, 110.0, 250.0, 390.0, 530.0, 170.0, 390.0, 610.0, 830.0
            ]
        );

        // Transposed lhs: X^T @ X
        let x_t = x.t()?;
        assert!(!x_t.is_compact());
        let gram: Tensor<2> = x_t.matmul(&x)?;
        assert_eq!(gram.shape(), &[2, 2]);
        assert_eq!(
            gram.iter().collect::<Vec<f32>>(),
            vec![35.0, 44.0, 44.0, 56.0]
        );

        // Sliced view with non-zero offset & non-unit stride
        let full = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], [3, 3])?;
        let sliced = full.slice(0, 1, 3)?.slice(1, 1, 3)?;
        assert!(!sliced.is_compact());
        let eye = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0], [2, 2])?;
        let sliced_res: Tensor<2> = sliced.matmul(&eye)?;
        assert_eq!(
            sliced_res.iter().collect::<Vec<f32>>(),
            vec![5.0, 6.0, 8.0, 9.0]
        );

        // Broadcasted view (zero stride)
        let row = Tensor::from_vec(vec![1.0, 2.0], [1, 2])?;
        let bcast = row.broadcast_to([2, 2])?;
        assert!(!bcast.is_compact());
        let rhs = Tensor::from_vec(vec![3.0, 4.0, 5.0, 6.0], [2, 2])?;
        let bcast_res: Tensor<2> = bcast.matmul(&rhs)?;
        assert_eq!(
            bcast_res.iter().collect::<Vec<f32>>(),
            vec![13.0, 16.0, 13.0, 16.0]
        );

        Ok(())
    }

    #[test]
    fn test_tensor_matmul_linear_layer_forward() -> Result<(), TensorError> {
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], [2, 2])?;
        let w = Tensor::from_vec(vec![0.5, -1.0, 2.0, 0.5, -1.0, 3.0], [3, 2])?;
        let bias = Tensor::from_vec(vec![1.0, -2.0, 0.5], [1, 3])?;

        let xw: Tensor<2> = x.matmul(&w.t()?)?;
        let y = &xw + &bias;
        assert_eq!(y.shape(), &[2, 3]);
        assert_eq!(
            y.iter().collect::<Vec<f32>>(),
            vec![-0.5, 1.0, 5.5, -1.5, 6.0, 9.5]
        );

        Ok(())
    }

    #[test]
    fn test_tensor_matmul_errors() -> Result<(), TensorError> {
        // Contracting dimension mismatch
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])?;
        let b = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])?;
        let err = a.matmul::<2, 2>(&b);
        assert!(matches!(
            err,
            Err(TensorError::ShapeMismatch {
                op: "matmul",
                lhs,
                rhs,
            }) if lhs == vec![2, 3] && rhs == vec![2, 3]
        ));

        // Batch dimension mismatch: [2, 2, 3] @ [3, 3, 2]
        let batch_a = Tensor::zeros([2, 2, 3])?;
        let batch_b = Tensor::zeros([3, 3, 2])?;
        let err_batch = batch_a.matmul::<3, 3>(&batch_b);
        assert!(matches!(
            err_batch,
            Err(TensorError::ShapeMismatch {
                op: "matmul",
                lhs,
                rhs,
            }) if lhs == vec![2, 2, 3] && rhs == vec![3, 3, 2]
        ));

        // Wrong output rank OUT
        let err_rank = a.matmul::<2, 3>(&b.t()?);
        assert!(matches!(
            err_rank,
            Err(TensorError::RankMismatch {
                expected: 2,
                provided: 3,
            })
        ));

        let v = Tensor::from_vec(vec![1.0, 2.0, 3.0], [3])?;
        let err_vec_rank = v.matmul::<1, 1>(&v);
        assert!(matches!(
            err_vec_rank,
            Err(TensorError::RankMismatch {
                expected: 0,
                provided: 1,
            })
        ));

        // 0D scalar tensor is invalid for matmul
        let scalar = Tensor::from_vec(vec![2.0], [])?;
        let err_scalar = scalar.matmul::<2, 2>(&a);
        assert!(matches!(
            err_scalar,
            Err(TensorError::ShapeMismatch { op: "matmul", .. })
        ));

        Ok(())
    }
}
