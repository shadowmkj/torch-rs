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

use crate::tensor::{Tensor, error::TensorError};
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
}
