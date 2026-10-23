# Broadcast method for Tensors

- STATUS: CLOSED
- PRIORITY: 100
- TAGS: core,tensor

Implement NumPy/PyTorch-compliant broadcasting for tensors (`broadcast_to`).

Broadcasting allows arithmetic operations between tensors of different shapes by conceptually
expanding singleton dimensions (`1`) or prepending missing leading dimensions without copying or
allocating new memory. This is achieved by creating a zero-copy view with synthesized strides where
expanded dimensions are assigned a stride of `0`, allowing coordinates along that axis to repeat the
same underlying memory element in $O(1)$ time.

## Checklist

- [x] Implement shape alignment and compatibility verification according to NumPy/PyTorch
      broadcasting conventions:
  - Right-align shape vectors.
  - Pad leading dimensions with size 1.
  - Validate that each dimension either matches or has a size of 1.
- [x] Implement stride synthesis for broadcasted shapes: setting the stride of any expanded
      dimension (size changed from 1 to $K$) to zero.
- [x] Implement `broadcast_to<const R: usize>(&self, target_shape: [usize; R]) -> Result<Tensor<R>,
      TensorError>`.
