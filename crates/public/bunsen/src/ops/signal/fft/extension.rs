//! The FFT backend extension, and its autodiff.

use alloc::vec::Vec;

use burn::backend::{
    Autodiff,
    Backend,
    Shape,
    Slice,
    TensorData,
    TensorMetadata,
    autodiff::{
        checkpoint::{
            base::Checkpointer,
            strategy::CheckpointStrategy,
        },
        grads::Gradients,
        ops::{
            Backward,
            Ops,
            OpsKind,
        },
    },
    backend_extension,
    tensor::FloatTensor,
};

use super::{
    is_edge_bin,
    rfft_bins,
};

/// The real FFTs of [`rfft_rows`](super::rfft_rows) and
/// [`irfft_rows`](super::irfft_rows), as a burn backend extension.
///
/// Implemented for burn's cube backends by bunsen's kernels, and for
/// `Autodiff` over them. Call the free functions: they check the shapes and
/// fall back on devices this trait has no implementation for.
#[backend_extension(Cube, Autodiff, Fusion: cfg(feature = "fusion"))]
pub trait FftOps: Backend {
    /// `[2, rows, n_fft/2 + 1]`: the real and imaginary one-sided spectra of a
    /// `[rows, len]` signal, `len <= n_fft`, zero-padded to `n_fft`.
    #[fusion(dtype = signal, shape = rfft_shape(signal, n_fft))]
    fn fft_rfft(
        signal: FloatTensor<Self>,
        n_fft: usize,
    ) -> FloatTensor<Self>;

    /// `[rows, n_fft]`: the signal of `[rows, n_fft/2 + 1]` one-sided spectra.
    #[fusion(dtype = real, shape = irfft_shape(real, n_fft))]
    fn fft_irfft(
        real: FloatTensor<Self>,
        imag: FloatTensor<Self>,
        n_fft: usize,
    ) -> FloatTensor<Self>;
}

#[cfg(feature = "fusion")]
fn rfft_shape(
    signal: &Shape,
    n_fft: &usize,
) -> Shape {
    Shape::new([2, signal[0], rfft_bins(*n_fft)])
}

#[cfg(feature = "fusion")]
fn irfft_shape(
    real: &Shape,
    n_fft: &usize,
) -> Shape {
    Shape::new([real[0], *n_fft])
}

/// `[1, bins]` per-bin factors: `edge` at DC (and at Nyquist when `n_fft` is
/// even), `interior` elsewhere.
fn bin_weights<B: Backend>(
    n_fft: usize,
    edge: f64,
    interior: f64,
    like: &FloatTensor<B>,
) -> FloatTensor<B> {
    let bins = rfft_bins(n_fft);
    let values: Vec<f64> = (0..bins)
        .map(|k| match is_edge_bin(k, n_fft) {
            true => edge,
            false => interior,
        })
        .collect();
    B::float_from_data(
        TensorData::new(values, [1, bins]).convert_dtype(like.dtype()),
        &like.device(),
    )
}

/// The `[rows, bins]` part `part` (0 real, 1 imaginary) of a `[2, rows, bins]`
/// spectrum.
fn spectrum_part<B: Backend>(
    spectrum: FloatTensor<B>,
    part: usize,
) -> FloatTensor<B> {
    let shape = spectrum.shape();
    let (rows, bins) = (shape[1], shape[2]);
    let slices = [
        Slice::from(part..part + 1),
        Slice::from(0..rows),
        Slice::from(0..bins),
    ];
    B::float_reshape(B::float_slice(spectrum, &slices), Shape::new([rows, bins]))
}

/// The forward runs the inner backend's transform; each backward is the other
/// transform, weighted per bin.
impl<B: FftOps, C: CheckpointStrategy> FftOps for Autodiff<B, C> {
    fn fft_rfft(
        signal: FloatTensor<Self>,
        n_fft: usize,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Rfft;

        impl<B: FftOps> Backward<B, 1> for Rfft {
            /// `(n_fft, len)`.
            type State = (usize, usize);

            fn backward(
                self,
                ops: Ops<Self::State, 1>,
                grads: &mut Gradients,
                _checkpointer: &mut Checkpointer,
            ) {
                let (n_fft, len) = ops.state;
                let [node] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                let Some(node) = node else {
                    return;
                };
                // dx[n] = Σ_k Re(G[k]·e^(2πikn/n_fft)) = n_fft·irfft(G·w)[n],
                // w halving the bins irfft counts twice.
                let weights = bin_weights::<B>(n_fft, 1.0, 0.5, &grad);
                let real = B::float_mul(spectrum_part::<B>(grad.clone(), 0), weights.clone());
                let imag = B::float_mul(spectrum_part::<B>(grad, 1), weights);
                let signal =
                    B::float_mul_scalar(B::fft_irfft(real, imag, n_fft), (n_fft as f64).into());
                let rows = signal.shape()[0];
                let signal = B::float_slice(signal, &[Slice::from(0..rows), Slice::from(0..len)]);
                grads.register::<B>(node.id, signal);
            }
        }

        let len = signal.shape()[1];
        let guard = signal.node();
        let spectrum = B::fft_rfft(signal.into_primitive(), n_fft);
        match Rfft.prepare::<C>([guard]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish((n_fft, len), spectrum),
            OpsKind::UnTracked(prep) => prep.finish(spectrum),
        }
    }

    fn fft_irfft(
        real: FloatTensor<Self>,
        imag: FloatTensor<Self>,
        n_fft: usize,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Irfft;

        impl<B: FftOps> Backward<B, 2> for Irfft {
            /// `n_fft`.
            type State = usize;

            fn backward(
                self,
                ops: Ops<Self::State, 2>,
                grads: &mut Gradients,
                _checkpointer: &mut Checkpointer,
            ) {
                let n_fft = ops.state;
                let [node_real, node_imag] = ops.parents;
                let grad = grads.consume::<B>(&ops.node);
                // dRe X[k] = w_k/n_fft·Re(rfft(g))[k], dIm X[k] =
                // w_k/n_fft·Im(rfft(g))[k], w_k = 2 for the bins irfft counts
                // twice.
                let spectrum = B::fft_rfft(grad, n_fft);
                let scale = 1.0 / n_fft as f64;
                let weights = bin_weights::<B>(n_fft, scale, 2.0 * scale, &spectrum);
                if let Some(node) = node_real {
                    let part = spectrum_part::<B>(spectrum.clone(), 0);
                    grads.register::<B>(node.id, B::float_mul(part, weights.clone()));
                }
                if let Some(node) = node_imag {
                    let part = spectrum_part::<B>(spectrum, 1);
                    grads.register::<B>(node.id, B::float_mul(part, weights));
                }
            }
        }

        let guards = [real.node(), imag.node()];
        let signal = B::fft_irfft(real.into_primitive(), imag.into_primitive(), n_fft);
        match Irfft.prepare::<C>(guards).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish(n_fft, signal),
            OpsKind::UnTracked(prep) => prep.finish(signal),
        }
    }
}
