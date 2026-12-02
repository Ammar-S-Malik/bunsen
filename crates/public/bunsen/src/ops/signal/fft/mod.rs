//! # Real FFTs of any length
//!
//! [`rfft_rows`] and [`irfft_rows`] transform each row of a `[rows, len]`
//! tensor at any `n_fft`, not only powers of two. They follow the
//! `numpy.fft.rfft` / `numpy.fft.irfft` conventions: the forward transform is
//! unnormalized, `X[k] = Σ_n x[n]·e^(-2πikn/n_fft)` over the row zero-padded at
//! its end to `n_fft`; the inverse divides by `n_fft` and ignores the imaginary
//! parts of the DC and Nyquist bins.
//!
//! ## Kernels and the fallback
//!
//! Both are backend extensions (`FftOps`). A build with the opt-in
//! `cube-kernels` feature and an accelerator feature (`cuda`, `metal`,
//! `vulkan` or `wgpu`) carries mixed-radix `CubeCL` kernels for burn's cube
//! backends; every other device, or a build without `cube-kernels`, computes
//! the same transform as a DFT by matmul against tables built for the call.
//! [`has_fft_kernels`] says which path a device takes. The check is made at
//! run time because a dependent may enable a burn backend, or burn's fusion,
//! that bunsen was not built for, and an extension called on a backend without
//! an implementation panics.
//!
//! The kernels themselves take the lengths they run well
//! ([`fft_kernels_suit`]): those whose primes are small, or whose largest prime
//! repeats across enough of the row (a lone large prime, such as 1009, would
//! leave one unit of each cube working), and whose buffers fit the device's
//! shared memory. They do not run on CUDA, where they lose to the matmul at
//! every length (about 3× slower than through Vulkan on the same card). The
//! extension computes any other length, and any length on CUDA, by the matmul
//! too, against tables it builds for the call; [`fft_kernels_run`] says, for a
//! device and a length, whether the kernels run, so a caller that holds DFT
//! tables of its own keeps them where they do not. The kernels compute in
//! `f32` whatever their tensors' dtype.
//!
//! Both paths are differentiable: the backward of each transform is the other.

mod fallback;

#[cfg(feature = "cube-kernels")]
mod cube;
#[cfg(feature = "cube-kernels")]
mod extension;
#[cfg(feature = "cube-kernels")]
mod kernel;

use burn::{
    backend::Dispatch,
    prelude::*,
};
#[cfg(feature = "cube-kernels")]
pub use extension::FftOps;
pub(crate) use fallback::{
    irfft_tables,
    rfft_tables,
};

use crate::contracts::unpack_shape_contract;

/// The number of one-sided bins of an `n_fft`-point real transform:
/// `n_fft / 2 + 1`.
pub fn rfft_bins(n_fft: usize) -> usize {
    n_fft / 2 + 1
}

/// Whether bin `k` of an `n_fft`-point real transform is its own mirror: DC,
/// and Nyquist when `n_fft` is even. Every other bin stands for itself and its
/// mirror, so an inverse counts it twice.
fn is_edge_bin(
    k: usize,
    n_fft: usize,
) -> bool {
    k == 0 || 2 * k == n_fft
}

/// The largest radix whose stage beats the matmul however few butterflies
/// it has.
const MAX_CHEAP_RADIX: usize = 7;

/// The largest radix the kernels take at all.
const MAX_RADIX: usize = 23;

/// The fewest butterflies a stage of a radix above [`MAX_CHEAP_RADIX`] needs
/// to beat the matmul.
const MIN_GROUPS: usize = 32;

/// The largest prime factor of `n`, or 1 for `n <= 1`.
fn largest_prime_factor(mut n: usize) -> usize {
    let mut largest = 1;
    let mut p = 2;
    while p * p <= n {
        while n.is_multiple_of(p) {
            largest = p;
            n /= p;
        }
        p += 1;
    }
    match n > 1 {
        true => n,
        false => largest,
    }
}

/// Whether the FFT kernels run an `n_fft`-point transform faster than a DFT
/// by matmul against cached tables: its primes are at most 7, or at most 23
/// with at least 32 butterflies to the largest one's stage. Whisper's 400
/// (`2⁴·5²`) and ZONOS3's 736 and 2208 (`2⁵·23`, `2⁵·3·23`) are in; 92
/// (`4·23`) and any length with a prime of 29 or more are not.
/// Device-independent; [`fft_kernels_run`] adds the device.
///
/// A radix-`p` stage has `n_fft / p` butterflies of `p²` terms each, one
/// unit to a butterfly, so a large `p` costs each unit `p²` twiddles, and few
/// butterflies leave most of the cube idle.
pub fn fft_kernels_suit(n_fft: usize) -> bool {
    let radix = largest_prime_factor(n_fft);
    radix <= MAX_CHEAP_RADIX || (radix <= MAX_RADIX && n_fft / radix >= MIN_GROUPS)
}

/// Whether [`rfft_rows`] and [`irfft_rows`] run the FFT kernels for an
/// `n_fft`-point transform on `device`: a device that has them
/// ([`has_fft_kernels`]) and is not a CUDA one, a length they suit
/// ([`fft_kernels_suit`]), and shared buffers that fit the device. Elsewhere
/// they compute a DFT by matmul against tables built for each call, so a caller
/// that keeps DFT tables of its own uses them wherever this is false.
pub fn fft_kernels_run(
    device: &Device,
    n_fft: usize,
) -> bool {
    #[cfg(feature = "cube-kernels")]
    {
        has_fft_kernels(device) && cube::runs_kernel_on(device, n_fft)
    }
    #[cfg(not(feature = "cube-kernels"))]
    {
        let _ = (device, n_fft);
        false
    }
}

/// Whether this build runs the FFT kernels on `device`.
///
/// True for a device of one of burn's cube backends (CUDA, Metal, Vulkan,
/// `wgpu` and the rest), with or without autodiff, in a build with
/// `cube-kernels`. A cube device needs a cube backend in the build: one of
/// bunsen's accelerator features, or a burn backend a dependent enables.
/// Under burn's fusion the kernels also need bunsen's `fusion` feature, which
/// registers them with it. Elsewhere [`rfft_rows`] and [`irfft_rows`] compute
/// a DFT by matmul, as the kernels' own backend does on CUDA and at a length
/// they do not run well ([`fft_kernels_run`]).
pub fn has_fft_kernels(device: &Device) -> bool {
    #[cfg(feature = "cube-kernels")]
    {
        use burn::backend::Backend;
        extension_runs_on(
            &Dispatch::name(device.as_dispatch()),
            cfg!(feature = "fusion"),
        )
    }
    #[cfg(not(feature = "cube-kernels"))]
    {
        let _ = device;
        false
    }
}

/// Whether [`FftOps`] has an implementation for the dispatch backend named
/// `name`, which spells its stack (`dispatch<autodiff<fusion<cubecl<..>>>>`):
/// a cube backend, under fusion only when bunsen's `fusion` feature
/// (`fusion_registered`) registered the extension with it.
#[cfg_attr(not(feature = "cube-kernels"), allow(dead_code))]
fn extension_runs_on(
    name: &str,
    fusion_registered: bool,
) -> bool {
    name.contains("cubecl<") && (fusion_registered || !name.contains("fusion<"))
}

/// The one-sided spectrum of each row of a `[rows, len]` real signal,
/// zero-padded at its end to `n_fft`.
///
/// # Returns
///
/// The real and imaginary `[rows, n_fft/2 + 1]` parts.
///
/// # Panics
///
/// If `n_fft` is zero or `len > n_fft`.
pub fn rfft_rows(
    signal: Tensor<2>,
    n_fft: usize,
) -> (Tensor<2>, Tensor<2>) {
    let [rows, len] = unpack_shape_contract!(["rows", "len"], &signal.dims());
    assert!(
        n_fft >= 1 && len <= n_fft,
        "rfft_rows: n_fft ({n_fft}) must be at least 1 and at least the row length ({len})"
    );
    let bins = rfft_bins(n_fft);
    let spectrum = match has_fft_kernels(&signal.device()) {
        #[cfg(feature = "cube-kernels")]
        true => Tensor::<3>::from_dispatch(<Dispatch as FftOps>::fft_rfft(
            signal.into_dispatch(),
            n_fft,
        )),
        _ => Tensor::<3>::from_dispatch(fallback::rfft::<Dispatch>(signal.into_dispatch(), n_fft)),
    };
    let real = spectrum.clone().narrow(0, 0, 1).reshape([rows, bins]);
    let imag = spectrum.narrow(0, 1, 1).reshape([rows, bins]);
    (real, imag)
}

/// The `[rows, n_fft]` real signal of each row of a one-sided spectrum: the
/// inverse of [`rfft_rows`] at the same `n_fft`.
///
/// `real` and `imag` are `[rows, n_fft/2 + 1]`. The imaginary parts of the DC
/// bin, and of the Nyquist bin when `n_fft` is even, are ignored.
///
/// # Panics
///
/// If `n_fft` is zero, or the spectra are not `[rows, n_fft/2 + 1]` alike.
pub fn irfft_rows(
    real: Tensor<2>,
    imag: Tensor<2>,
    n_fft: usize,
) -> Tensor<2> {
    assert!(n_fft >= 1, "irfft_rows: n_fft must be at least 1");
    let [rows] = unpack_shape_contract!(
        ["rows", "bins"],
        &real.dims(),
        &["rows"],
        &[("bins", rfft_bins(n_fft))]
    );
    crate::contracts::assert_shape_contract!(
        ["rows", "bins"],
        &imag.dims(),
        &[("rows", rows), ("bins", rfft_bins(n_fft))]
    );
    match has_fft_kernels(&real.device()) {
        #[cfg(feature = "cube-kernels")]
        true => Tensor::from_dispatch(<Dispatch as FftOps>::fft_irfft(
            real.into_dispatch(),
            imag.into_dispatch(),
            n_fft,
        )),
        _ => Tensor::from_dispatch(fallback::irfft::<Dispatch>(
            real.into_dispatch(),
            imag.into_dispatch(),
            n_fft,
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::testing::performance_device;

    #[test]
    fn largest_prime_factor_of_the_front_ends_sizes() {
        for (n, p) in [
            (0, 1),
            (1, 1),
            (2, 2),
            (400, 5),
            (512, 2),
            (736, 23),
            (2208, 23),
            (1009, 1009),
        ] {
            assert_eq!(largest_prime_factor(n), p, "n={n}");
        }
    }

    /// The kernel takes small radices at any length, and radices up to 23
    /// with enough butterflies (the front ends' sizes); a radix of 11 to 23
    /// with few butterflies, or any larger one, goes to the matmul.
    #[test]
    fn the_kernel_suits_small_radices_and_well_spread_mid_ones() {
        for n in [1, 2, 5, 7, 48, 112, 400, 512, 736, 832, 1216, 2208, 32 * 23] {
            assert!(fft_kernels_suit(n), "n={n} should run the kernel");
        }
        for n in [11, 23, 92, 152, 368, 29, 97, 16 * 47, 16 * 127, 401, 1009] {
            assert!(!fft_kernels_suit(n), "n={n} should run the matmul");
        }
    }

    /// The extension runs on a cube backend, with or without autodiff, and
    /// under fusion only when bunsen registered it there; never on the CPU.
    #[test]
    fn the_extension_runs_on_the_cube_backends_it_is_registered_with() {
        for (name, registered, runs) in [
            ("dispatch<cubecl<wgpu<vulkan>>>", false, true),
            ("dispatch<autodiff<cubecl<cuda<f32>>>>", false, true),
            ("dispatch<fusion<cubecl<wgpu<vulkan>>>>", false, false),
            ("dispatch<fusion<cubecl<wgpu<vulkan>>>>", true, true),
            ("dispatch<autodiff<fusion<cubecl<cuda<f32>>>>>", true, true),
            ("dispatch<flex>", true, false),
            ("dispatch<autodiff<flex>>", false, false),
        ] {
            assert_eq!(
                extension_runs_on(name, registered),
                runs,
                "{name}, fusion registered: {registered}"
            );
        }
    }

    /// Whether the test device has the kernels: `cube-kernels` with an
    /// accelerator feature, which makes `performance_device()` a cube device.
    const KERNEL_BUILD: bool = cfg!(all(
        feature = "cube-kernels",
        any(
            feature = "cuda",
            feature = "metal",
            feature = "vulkan",
            feature = "wgpu"
        )
    ));

    /// Whether the kernels run on the test device: a kernel build's, unless
    /// it is a CUDA one (`cuda` picks the test device first).
    const KERNELS_RUN: bool = KERNEL_BUILD && !cfg!(feature = "cuda");

    /// The kernels run where the device has them, but CUDA, at a length they
    /// suit whose buffers fit its shared memory (736 takes 12 KB, under the 32
    /// KB of the smallest, Metal's); a million points fit no device.
    #[test]
    fn the_kernels_run_where_the_device_has_them_and_the_length_fits() {
        let device = performance_device();
        assert_eq!(fft_kernels_run(&device, 400), KERNELS_RUN);
        assert_eq!(
            fft_kernels_run(&device.clone().autodiff(), 736),
            KERNELS_RUN
        );
        assert!(!fft_kernels_run(&device, 401));
        assert!(!fft_kernels_run(&device, 1 << 20));
    }

    /// The test device takes the extension in a kernel build, so the tests
    /// below cover it there and the fallback elsewhere.
    #[test]
    fn the_test_device_has_the_kernels_exactly_in_an_accelerator_build() {
        let device = performance_device();
        assert_eq!(has_fft_kernels(&device), KERNEL_BUILD);
        assert_eq!(has_fft_kernels(&device.autodiff()), KERNEL_BUILD);
    }

    /// `2π·(n·k mod n_fft)/n_fft`, in `f64`.
    fn theta(
        n: usize,
        k: usize,
        n_fft: usize,
    ) -> f64 {
        core::f64::consts::TAU * ((n * k) % n_fft) as f64 / n_fft as f64
    }

    /// `numpy.fft.rfft` of each `len`-sample row of `data`, by direct
    /// summation in `f64`: the real parts of every row, then the imaginary.
    fn reference_rfft(
        data: &[f64],
        len: usize,
        n_fft: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        data.chunks(len)
            .flat_map(|row| {
                (0..rfft_bins(n_fft)).map(move |k| {
                    row.iter()
                        .enumerate()
                        .fold((0.0, 0.0), |(re, im), (n, &x)| {
                            let angle = theta(n, k, n_fft);
                            (re + x * angle.cos(), im - x * angle.sin())
                        })
                })
            })
            .unzip()
    }

    fn signal(
        rows: usize,
        len: usize,
    ) -> Vec<f64> {
        (0..rows * len)
            .map(|i| ((i as f64) * 0.73).sin() + 0.25 * ((i as f64) * 1.9).cos())
            .collect()
    }

    /// The largest error the tests allow, per unit of scale. A CUDA test
    /// device (`cuda` picks it first) gets 10× more: CUDA runs the fallback's
    /// `f32` matmul at reduced precision, with errors near TF32's `2⁻¹¹` (at
    /// worst 9.9e-4 here, inverting 400 points on an RTX 5060); `main`'s
    /// own DFT tests fail on CUDA the same way.
    const TOLERANCE: f64 = match cfg!(feature = "cuda") {
        true => 2e-3,
        false => 2e-4,
    };

    fn to_vec(tensor: Tensor<2>) -> Vec<f64> {
        tensor
            .into_data()
            .convert::<f64>()
            .try_to_vec::<f64>()
            .unwrap()
    }

    /// The largest absolute difference between `actual` and `expected`.
    fn max_error(
        actual: Tensor<2>,
        expected: &[f64],
    ) -> f64 {
        to_vec(actual)
            .iter()
            .zip(expected)
            .map(|(a, e)| (a - e).abs())
            .fold(0.0, f64::max)
    }

    fn assert_close(
        actual: Tensor<2>,
        expected: &[f64],
        scale: f64,
        what: &str,
    ) {
        let worst = max_error(actual, expected);
        assert!(
            worst <= TOLERANCE * scale,
            "{what}: max error {worst:e} (scale {scale})"
        );
    }

    /// Lengths covering one and several stages, each prime radix the kernels
    /// meet in bunsen's front ends (2, 3, 5, 23; ZONOS3's 736 and 2208), a
    /// mid prime the kernels take (832, 13·64) and lengths they leave to the
    /// matmul (23 alone, 97), odd sizes without a Nyquist bin, and rows
    /// shorter than `n_fft`.
    const CASES: [(usize, usize); 13] = [
        (1, 1),
        (2, 2),
        (5, 5),
        (6, 7),
        (12, 12),
        (23, 23),
        (24, 30),
        (400, 400),
        (400, 512),
        (736, 736),
        (2208, 2208),
        (832, 832),
        (97, 97),
    ];

    #[test]
    fn rfft_rows_matches_a_direct_dft() {
        let device = performance_device();
        for (len, n_fft) in CASES {
            let rows = 3;
            let data = signal(rows, len);
            let x = Tensor::<2>::from_data(TensorData::new(data.clone(), [rows, len]), &device);
            let (re, im) = rfft_rows(x, n_fft);
            let (want_re, want_im) = reference_rfft(&data, len, n_fft);
            let scale = (len as f64).max(1.0);
            assert_close(re, &want_re, scale, &format!("re, len={len} n_fft={n_fft}"));
            assert_close(im, &want_im, scale, &format!("im, len={len} n_fft={n_fft}"));
        }
    }

    /// The kernels compute in `f32` whatever the dtype: an `f16` row's
    /// spectrum is its exact spectrum, rounded to `f16` once. A twiddle
    /// angle in `f16` would miss its index's low bits past 2048 points.
    #[test]
    fn rfft_rows_of_f16_rows_rounds_only_the_output() {
        let device = performance_device();
        for n_fft in [736, 2208] {
            if !fft_kernels_run(&device, n_fft) {
                continue;
            }
            let x = Tensor::<2>::from_data(TensorData::new(signal(2, n_fft), [2, n_fft]), &device)
                .cast(burn::tensor::DType::F16);
            let rounded = to_vec(x.clone());
            let (re, im) = rfft_rows(x, n_fft);
            let (want_re, want_im) = reference_rfft(&rounded, n_fft, n_fft);
            let peak = want_re
                .iter()
                .chain(&want_im)
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            for (got, want, part) in [(re, want_re, "re"), (im, want_im, "im")] {
                let worst = max_error(got, &want);
                assert!(
                    worst <= 1e-3 * peak,
                    "{part}, n_fft={n_fft}: max error {worst:e} against a peak of {peak:e}"
                );
            }
        }
    }

    #[test]
    fn irfft_rows_inverts_rfft_rows() {
        let device = performance_device();
        for (len, n_fft) in CASES {
            let rows = 2;
            let data = signal(rows, len);
            let x = Tensor::<2>::from_data(TensorData::new(data.clone(), [rows, len]), &device);
            let (re, im) = rfft_rows(x, n_fft);
            let back = irfft_rows(re, im, n_fft);
            let want: Vec<f64> = data
                .chunks(len)
                .flat_map(|row| {
                    row.iter()
                        .copied()
                        .chain(core::iter::repeat_n(0.0, n_fft - len))
                })
                .collect();
            assert_close(back, &want, 1.0, &format!("len={len} n_fft={n_fft}"));
        }
    }

    /// Per-bin loss weights, distinct per bin.
    fn bin_weights(bins: usize) -> (Vec<f64>, Vec<f64>) {
        (0..bins)
            .map(|k| (1.0 + 0.3 * k as f64, 0.5 - 0.2 * k as f64))
            .unzip()
    }

    /// The gradient of `Σ c·re + d·im` over `rfft_rows` is
    /// `dx[n] = Σ_k c[k]·cos θ - d[k]·sin θ`, `θ = 2πkn/n_fft`.
    #[test]
    fn rfft_rows_backward_matches_the_analytic_gradient() {
        let device = performance_device().autodiff();
        for (len, n_fft) in [(5, 5), (7, 8), (12, 12), (23, 23)] {
            let bins = rfft_bins(n_fft);
            let x = Tensor::<2>::from_data(TensorData::new(signal(2, len), [2, len]), &device)
                .require_grad();
            let (c, d) = bin_weights(bins);
            let c_t = Tensor::<2>::from_data(TensorData::new(c.clone(), [1, bins]), &device);
            let d_t = Tensor::<2>::from_data(TensorData::new(d.clone(), [1, bins]), &device);
            let (re, im) = rfft_rows(x.clone(), n_fft);
            let grads = (re * c_t + im * d_t).sum().backward();
            let row: Vec<f64> = (0..len)
                .map(|n| {
                    (0..bins)
                        .map(|k| c[k] * theta(n, k, n_fft).cos() - d[k] * theta(n, k, n_fft).sin())
                        .sum()
                })
                .collect();
            let want = [row.clone(), row].concat();
            assert_close(
                x.grad(&grads).unwrap(),
                &want,
                bins as f64,
                &format!("len={len} n_fft={n_fft}"),
            );
        }
    }

    /// The gradient of `Σ g·y` over `irfft_rows` is
    /// `dRe X[k] = w_k/n_fft·Σ_t g[t]·cos θ` and `dIm X[k] = -w_k/n_fft·Σ_t
    /// g[t]·sin θ`, `w_k` 1 at DC and Nyquist and 2 elsewhere.
    #[test]
    fn irfft_rows_backward_matches_the_analytic_gradient() {
        let device = performance_device().autodiff();
        for n_fft in [5, 8, 12, 23] {
            let bins = rfft_bins(n_fft);
            let (re0, im0) = bin_weights(bins);
            let re =
                Tensor::<2>::from_data(TensorData::new(re0, [1, bins]), &device).require_grad();
            let im =
                Tensor::<2>::from_data(TensorData::new(im0, [1, bins]), &device).require_grad();
            let g = signal(1, n_fft);
            let g_t = Tensor::<2>::from_data(TensorData::new(g.clone(), [1, n_fft]), &device);
            let grads = (irfft_rows(re.clone(), im.clone(), n_fft) * g_t)
                .sum()
                .backward();
            let (mut want_re, mut want_im) = (Vec::new(), Vec::new());
            for k in 0..bins {
                let w = match k == 0 || 2 * k == n_fft {
                    true => 1.0,
                    false => 2.0,
                } / n_fft as f64;
                let cos_sum: f64 = g
                    .iter()
                    .enumerate()
                    .map(|(t, gt)| gt * theta(t, k, n_fft).cos())
                    .sum();
                let sin_sum: f64 = g
                    .iter()
                    .enumerate()
                    .map(|(t, gt)| gt * theta(t, k, n_fft).sin())
                    .sum();
                want_re.push(w * cos_sum);
                want_im.push(-w * sin_sum);
            }
            assert_close(
                re.grad(&grads).unwrap(),
                &want_re,
                1.0,
                &format!("re, n_fft={n_fft}"),
            );
            assert_close(
                im.grad(&grads).unwrap(),
                &want_im,
                1.0,
                &format!("im, n_fft={n_fft}"),
            );
        }
    }

    #[test]
    fn irfft_rows_ignores_the_dc_and_nyquist_imaginary_parts() {
        let device = performance_device();
        let n_fft = 6;
        let re = Tensor::<2>::from_data([[1.0, 2.0, -1.0, 0.5]], &device);
        let im = Tensor::<2>::from_data([[0.0, 0.5, 1.5, 0.0]], &device);
        let im_noisy = Tensor::<2>::from_data([[3.0, 0.5, 1.5, -2.0]], &device);
        let clean = irfft_rows(re.clone(), im, n_fft).into_data();
        let noisy = irfft_rows(re, im_noisy, n_fft).into_data();
        clean.assert_approx_eq::<f32>(&noisy, burn::tensor::Tolerance::absolute(1e-5));
    }
}
