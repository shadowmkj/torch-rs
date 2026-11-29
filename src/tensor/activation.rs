//! Element-wise activation functions for [`Tensor`].

use crate::tensor::{Tensor, error::TensorError};

impl<const D: usize> Tensor<D> {
    /// Applies the Rectified Linear Unit (ReLU) activation function element-wise.
    ///
    /// Computes `max(0, x)` for each element in `self`: values less than or equal
    /// to `0.0` become `0.0`, positive values are preserved, and `NaN` values propagate
    /// unchanged.
    ///
    /// The returned tensor preserves the exact shape of `self` and is guaranteed to have
    /// a dense, compact row-major layout even if `self` is a non-compact strided view.
    ///
    /// # Examples
    ///
    /// ```
    /// use torch_rs::tensor::Tensor;
    ///
    /// let t = Tensor::from_vec(vec![-2.0, 0.0, 1.5, -0.5], [2, 2])?;
    /// let out = t.relu()?;
    ///
    /// assert_eq!(out.shape(), &[2, 2]);
    /// assert_eq!(out.iter().collect::<Vec<f32>>(), vec![0.0, 0.0, 1.5, 0.0]);
    /// # Ok::<(), torch_rs::tensor::error::TensorError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`TensorError`] if constructing the output tensor fails (for example,
    /// [`TensorError::ZeroSizedDimension`] if `self` has an unsupported zero-sized axis).
    pub fn relu(&self) -> Result<Tensor<D>, TensorError> {
        let data: Vec<f32> = self
            .iter()
            .map(|v| if v <= 0.0 { 0.0 } else { v })
            .collect();
        Tensor::from_vec(data, self.shape)
    }
}

#[cfg(test)]
mod tests {
    use crate::tensor::{Tensor, error::TensorError};

    #[test]
    fn test_tensor_relu_basic() -> Result<(), TensorError> {
        let t = Tensor::from_vec(vec![-3.5, -0.0, 0.0, 1.25, -0.1, 42.0], [2, 3])?;
        let out = t.relu()?;

        assert!(out.is_compact());
        assert_eq!(out.shape(), &[2, 3]);
        assert_eq!(
            out.iter().collect::<Vec<f32>>(),
            vec![0.0, 0.0, 0.0, 1.25, 0.0, 42.0]
        );
        // Negative zero should be canonicalized to +0.0.
        assert!(!out.get([0, 1])?.is_sign_negative());

        Ok(())
    }

    #[test]
    fn test_tensor_relu_nan_and_infinities() -> Result<(), TensorError> {
        let t = Tensor::from_vec(
            vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, 2.0],
            [5],
        )?;
        let out = t.relu()?;
        let data: Vec<f32> = out.iter().collect();

        assert!(data[0].is_nan());
        assert_eq!(data[1], f32::INFINITY);
        assert_eq!(data[2], 0.0);
        assert_eq!(data[3], 0.0);
        assert_eq!(data[4], 2.0);

        Ok(())
    }

    #[test]
    fn test_tensor_relu_ranks_and_non_compact_views() -> Result<(), TensorError> {
        // 0D scalar tensors
        let scalar_neg = Tensor::from_vec(vec![-2.5], [])?.relu()?;
        assert_eq!(scalar_neg.shape(), &[]);
        assert_eq!(scalar_neg.get([])?, 0.0);

        let scalar_pos = Tensor::from_vec(vec![3.25], [])?.relu()?;
        assert_eq!(scalar_pos.get([])?, 3.25);

        // 3D tensor
        let t3 = Tensor::from_vec(vec![-1.0, 2.0, -3.0, 4.0, 5.0, -6.0, 0.0, -0.5], [2, 2, 2])?;
        let out3 = t3.relu()?;
        assert_eq!(out3.shape(), &[2, 2, 2]);
        assert_eq!(
            out3.iter().collect::<Vec<f32>>(),
            vec![0.0, 2.0, 0.0, 4.0, 5.0, 0.0, 0.0, 0.0]
        );

        // Non-compact transposed view: [[-1, 2, -3], [4, -5, 6]]^T -> [[-1, 4], [2, -5], [-3, 6]]
        let base = Tensor::from_vec(vec![-1.0, 2.0, -3.0, 4.0, -5.0, 6.0], [2, 3])?;
        let transposed = base.t()?;
        assert!(!transposed.is_compact());
        let out_t = transposed.relu()?;
        assert!(out_t.is_compact());
        assert_eq!(out_t.shape(), &[3, 2]);
        assert_eq!(
            out_t.iter().collect::<Vec<f32>>(),
            vec![0.0, 4.0, 2.0, 0.0, 0.0, 6.0]
        );

        // Sliced view with non-zero offset
        let sliced = base.slice(0, 1, 2)?;
        assert!(!sliced.is_compact());
        let out_slice = sliced.relu()?;
        assert!(out_slice.is_compact());
        assert_eq!(out_slice.shape(), &[1, 3]);
        assert_eq!(out_slice.iter().collect::<Vec<f32>>(), vec![4.0, 0.0, 6.0]);

        // Broadcasted view (zero stride)
        let row = Tensor::from_vec(vec![-1.0, 0.0, 2.5], [1, 3])?;
        let bcast = row.broadcast_to([2, 3])?;
        assert!(!bcast.is_compact());
        let out_bcast = bcast.relu()?;
        assert!(out_bcast.is_compact());
        assert_eq!(out_bcast.shape(), &[2, 3]);
        assert_eq!(
            out_bcast.iter().collect::<Vec<f32>>(),
            vec![0.0, 0.0, 2.5, 0.0, 0.0, 2.5]
        );

        Ok(())
    }
}
