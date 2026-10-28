use torch_rs::tensor::Tensor;

fn main() -> anyhow::Result<()> {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [3, 2])?;
    let b = Tensor::from_vec(vec![10.0, 10.0, 10.0, 10.0, 10.0, 10.0], [3, 2])?;

    println!("a = {}", a);
    println!("b = {}", b);

    let chained_ops = (&a + &b) * 2.0 - 5.0;
    println!("chained with operators:\n{}", chained_ops);

    let chained_methods: Tensor<2> = a.add(&b)?.mul_scalar(2.0)?.sub_scalar(5.0)?;
    println!("chained with methods:\n{}", chained_methods);
    Ok(())
}
