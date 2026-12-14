//! # In f16, the gradient of `1 / x` is zero once `|x| > 255`.
//!
//! Affects every backend (Flex, wgpu, CUDA, with and without fusion), in f16;
//! f32 and bf16 have the range to hide it.
//!
//! ## Expected semantics
//!
//! `d(1/x)/dx = -1/x²`. For `y = w / x` summed, the gradient at `x = 300`,
//! `w = 1000` is `-1000 / 90000 = -0.0111`, comfortably inside f16's range
//! (its smallest normal is `6.1e-5`), and still representable at `x = 4000`
//! (`-6.25e-5`).
//!
//! ## The defect
//!
//! The gradient comes out exactly `0` for `|x| >= 300`, whatever the upstream
//! weight. Every way of writing `1 / x` goes through one of two backwards in
//! `burn-autodiff` (0.22.1, and unchanged on burn main):
//!
//! - `float_recip`: `-grad · powi(x, -2)`, and `powi(x, -2)` is `recip(x · x)`.
//! - `float_div`, for the denominator: `-grad · lhs / powi(rhs, 2)`.
//!
//! `x · x` overflows f16 (max `65504`, so `|x| > 255.9`) to `inf`, and
//! `1 / inf` and `lhs / inf` are `0`. `recip`, `ones / x`, `powi_scalar(-1)`
//! and `powf_scalar(-1)` all route there, and so do broadcast denominators
//! and gradient checkpointing.
//!
//! ## Fix
//!
//! Never square the input; scale by the upstream gradient first:
//!
//! - `recip`: `-(grad · y) · y`, with `y = 1 / x`.
//! - `div`, denominator: `-(grad / rhs) · (lhs / rhs)`.
//!
//! `PyTorch`'s `-grad · (y · y)` avoids the overflow, but `y²` is already
//! subnormal in f16 at `x = 300`, and about one subnormal step at `x = 4000`.
//! `grad · y` is the geometric mean of `grad` and the result, so it can't
//! overflow or underflow unless one of them does.
//!
//! With the fix patched into burn-autodiff 0.22.1, the reproduction passes on
//! Flex, on wgpu, and on CUDA with and without fusion. On wgpu with fusion, the
//! fused f16 backward still gets the first lane of each group of four wrong
//! (zero, or a subnormal `y²`) at these magnitudes, though the same lanes come
//! out right on their own, outside autodiff. That is a separate defect, not yet
//! isolated.
//!
//! ## Recovery
//!
//! None needed in bunsen: nothing here trains in f16 through a `1 / x`.

#[cfg(test)]
mod tests {
    use bunsen::{
        burner::dtypes::{
            DTypeUsage,
            dtype_usage,
        },
        support::testing::{
            cpu_device,
            performance_device,
        },
    };
    use burn::{
        prelude::*,
        tensor::{
            DType,
            TensorData,
        },
    };

    /// Past `sqrt(65504) = 255.9`, where `x²` overflows f16.
    const XS: [f32; 6] = [-4000.0, -1000.0, -300.0, 300.0, 1000.0, 4000.0];

    /// A large upstream weight, so a lost gradient can't pass as an underflow.
    const W: f32 = 1000.0;

    type Spelling = fn(Tensor<1>) -> Tensor<1>;

    const SPELLINGS: [(&str, Spelling); 2] = [
        // `float_recip`'s backward.
        ("recip", |x| x.recip()),
        // `float_div`'s denominator backward.
        ("ones / x", |x| x.ones_like() / x),
    ];

    fn devices() -> Vec<Device> {
        [cpu_device(), performance_device()]
            .into_iter()
            .filter(|d| dtype_usage(d, DType::F16).contains(DTypeUsage::Arithmetic))
            .collect()
    }

    /// The gradient of `sum(W · f(x))` at [`XS`], in f16, read as f32.
    fn gradient(
        device: &Device,
        f: Spelling,
    ) -> Vec<f32> {
        let device = device.clone().autodiff();
        let x = Tensor::<1>::from_data(
            TensorData::new(XS.to_vec(), [XS.len()]),
            (&device, DType::F16),
        )
        .require_grad();
        let grads = (f(x.clone()) * W).sum().backward();
        x.grad(&grads)
            .unwrap()
            .cast(DType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
    }

    /// The reproduction: the f16 gradient is `-W / x²`.
    #[test]
    #[ignore = "burn defect: the f16 gradient of 1/x is 0 for |x| > 255; see the module docs"]
    fn test_f16_recip_gradient_survives_large_x() {
        for device in devices() {
            for (name, f) in SPELLINGS {
                for (x, got) in XS.iter().zip(gradient(&device, f)) {
                    let want = -W / (x * x);
                    assert!(
                        (got - want).abs() <= 5e-3 * want.abs(),
                        "{name} on {device:?} at x = {x}: got {got:e}, want {want:e}"
                    );
                }
            }
        }
    }

    /// The behaviour pin: the f16 gradient is exactly zero today.
    #[test]
    fn test_pin_f16_recip_gradient_is_zero() {
        for device in devices() {
            for (name, f) in SPELLINGS {
                for (x, got) in XS.iter().zip(gradient(&device, f)) {
                    assert_eq!(
                        got, 0.0,
                        "{name} on {device:?} at x = {x} no longer has a zero gradient: the f16 \
                         1/x defect is fixed. Un-ignore `test_f16_recip_gradient_survives_large_x`."
                    );
                }
            }
        }
    }
}
