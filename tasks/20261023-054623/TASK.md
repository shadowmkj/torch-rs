# Activations & Mathematical Functions

- STATUS: OPEN
- PRIORITY: 100
- TAGS: core,tensor,arithmetic

Implement standard element-wise activation functions and non-linear mathematical operations on the
CPU.

These operations form the fundamental non-linear building blocks required for neural network forward
passes and subsequent autograd reverse-mode differentiations. Each operation maps scalar values
element-by-element across tensor storage while preserving shape, utilizing SIMD/parallel iteration
where applicable, and returning a freshly allocated contiguous tensor.

## Checklist

- [ ] Implement CPU element-wise activations:
  - `relu`: Computes $\max(0, x)$.
  - `sigmoid`: Computes $\frac{1}{1 + e^{-x}}$.
  - `tanh`: Computes hyperbolic tangent.
  - `exp`, `ln`, `powf`, `neg`, `abs`.
