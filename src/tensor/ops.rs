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
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let sum = a.add(&b)?;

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
}
