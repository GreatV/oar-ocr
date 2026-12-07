//! Convolution fast paths for the PP-DocLayout trunk.
//!
//! Candle runs a grouped convolution as one im2col + GEMM per group, so a
//! depthwise convolution over `C` channels costs `C` launches, and a 1x1
//! convolution still goes through im2col. [`FastConv2d`] wraps a loaded
//! [`Conv2d`] and runs depthwise convolutions as one direct op on CPU, CUDA,
//! and macOS Metal, and 1x1 convolutions as one matmul.
//! On Metal, small regular F32 and F16 convolutions pack patches for the same GEMM.
//! Other configurations use the wrapped convolution.

use super::err::infer_err;
use super::layers::Activation;
use crate::error::Error;
#[cfg(feature = "cuda")]
use crate::runtime::cuda::CUDA_KERNEL_MODULE;
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CustomOp3, DType, Layout, Module, Result, Shape, Tensor};
use candle_nn::Conv2d;
use rayon::prelude::*;

#[cfg(feature = "cuda")]
const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/oar_vl_kernels.ptx"));

#[derive(Debug, Clone)]
enum Path {
    /// `(out, in)` weight and `(1, out, 1, 1)` bias.
    Pointwise {
        weight: Tensor,
        bias: Option<Tensor>,
    },
    /// `(channels, k * k)` weight and `(channels,)` bias.
    Depthwise {
        weight: Tensor,
        bias: Tensor,
        kernel: usize,
        stride: usize,
        padding: usize,
    },
    General,
}

/// A [`Conv2d`] with depthwise and 1x1 fast paths.
#[derive(Debug, Clone)]
pub(super) struct FastConv2d {
    conv: Conv2d,
    path: Path,
}

impl FastConv2d {
    pub(super) fn new(conv: Conv2d) -> std::result::Result<Self, Error> {
        let err = |e| infer_err("prepare fast convolution", e);
        let cfg = *conv.config();
        let (out_channels, in_per_group, kh, kw) = conv.weight().dims4().map_err(err)?;
        let path = if cfg.groups == 1
            && kh == 1
            && kw == 1
            && cfg.stride == 1
            && cfg.padding == 0
            && cfg.dilation == 1
        {
            Path::Pointwise {
                weight: conv
                    .weight()
                    .reshape((out_channels, in_per_group))
                    .map_err(err)?,
                bias: conv
                    .bias()
                    .map(|b| b.reshape((1, out_channels, 1, 1)))
                    .transpose()
                    .map_err(err)?,
            }
        } else if cfg.groups == out_channels && in_per_group == 1 && kh == kw && cfg.dilation == 1 {
            Path::Depthwise {
                weight: conv
                    .weight()
                    .reshape((out_channels, kh * kw))
                    .and_then(|t| t.contiguous())
                    .map_err(err)?,
                bias: match conv.bias() {
                    Some(bias) => bias.contiguous().map_err(err)?,
                    None => {
                        Tensor::zeros(out_channels, conv.weight().dtype(), conv.weight().device())
                            .map_err(err)?
                    }
                },
                kernel: kh,
                stride: cfg.stride,
                padding: cfg.padding,
            }
        } else {
            Path::General
        };
        Ok(Self { conv, path })
    }

    /// The wrapped convolution.
    pub(super) fn conv(&self) -> &Conv2d {
        &self.conv
    }
}

impl Module for FastConv2d {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_with_act(x, Activation::Identity)
    }
}
impl FastConv2d {
    pub(super) fn forward_with_act(&self, x: &Tensor, activation: Activation) -> Result<Tensor> {
        let out = match &self.path {
            Path::Pointwise { weight, bias } if x.dtype() == weight.dtype() => {
                let (batch, channels, height, width) = x.dims4()?;
                let out = weight
                    .broadcast_matmul(&x.contiguous()?.reshape((
                        batch,
                        channels,
                        height * width,
                    ))?)?
                    .reshape((batch, weight.dim(0)?, height, width))?;
                #[cfg(all(feature = "metal", target_os = "macos"))]
                if out.device().is_metal() {
                    let channel_bias = bias.as_ref().map(Tensor::flatten_all).transpose()?;
                    return super::metal_conv::finish(&out, channel_bias.as_ref(), 1, activation);
                }
                match bias {
                    Some(b) => out.broadcast_add(b),
                    None => Ok(out),
                }
            }
            Path::Depthwise {
                weight,
                bias,
                kernel,
                stride,
                padding,
            } if x.dtype() == weight.dtype()
                && ((x.dtype() == DType::F32 && (x.device().is_cpu() || x.device().is_cuda()))
                    || (cfg!(all(feature = "metal", target_os = "macos"))
                        && x.device().is_metal()
                        && matches!(x.dtype(), DType::F32 | DType::F16))) =>
            {
                let (batch, channels, height, width) = x.dims4()?;
                let out = |size: usize| {
                    (size + 2 * padding)
                        .checked_sub(*kernel)
                        .map_or(0, |span| span / stride + 1)
                };
                let (out_h, out_w) = (out(height), out(width));
                if batch == 0 || channels == 0 || out_h == 0 || out_w == 0 {
                    return Tensor::zeros((batch, channels, out_h, out_w), x.dtype(), x.device());
                }
                let op = DepthwiseConv {
                    batch,
                    channels,
                    height,
                    width,
                    kernel: *kernel,
                    stride: *stride,
                    padding: *padding,
                    out_h,
                    out_w,
                    #[cfg(all(feature = "metal", target_os = "macos"))]
                    activation,
                };
                let out = x.contiguous()?.apply_op3_no_bwd(weight, bias, &op)?;
                #[cfg(all(feature = "metal", target_os = "macos"))]
                if x.device().is_metal() && !matches!(activation, Activation::Gelu) {
                    return Ok(out);
                }
                Ok(out)
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Path::General if x.device().is_metal() => {
                if let Some(result) = super::metal_conv::try_conv2d(&self.conv, x, activation) {
                    return result;
                }
                self.conv.forward(x)
            }
            _ => self.conv.forward(x),
        }?;
        activation.forward(&out)
    }
}

#[derive(Debug, Clone, Copy)]
struct DepthwiseConv {
    batch: usize,
    channels: usize,
    height: usize,
    width: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    out_h: usize,
    out_w: usize,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    activation: Activation,
}

impl DepthwiseConv {
    fn shape(&self) -> Shape {
        Shape::from_dims(&[self.batch, self.channels, self.out_h, self.out_w])
    }

    fn validate(&self, x: &Layout, weight: &Layout, bias: &Layout) -> Result<()> {
        let k = self.kernel * self.kernel;
        if !x.is_contiguous() || !weight.is_contiguous() || !bias.is_contiguous() {
            candle_core::bail!("depthwise convolution requires contiguous inputs")
        }
        if x.shape().dims() != [self.batch, self.channels, self.height, self.width]
            || weight.shape().dims() != [self.channels, k]
            || bias.shape().dims() != [self.channels]
        {
            candle_core::bail!(
                "depthwise convolution shape mismatch: x {:?}, weight {:?}, bias {:?}",
                x.shape(),
                weight.shape(),
                bias.shape()
            )
        }
        Ok(())
    }
}

fn f32_slice<'a>(storage: &'a CpuStorage, layout: &Layout) -> Result<&'a [f32]> {
    let (start, end) = layout.contiguous_offsets().ok_or_else(|| {
        candle_core::Error::Msg("depthwise convolution input must be contiguous".into())
    })?;
    Ok(&storage.as_slice::<f32>()?[start..end])
}

impl CustomOp3 for DepthwiseConv {
    fn name(&self) -> &'static str {
        "pp-doclayout-depthwise-conv2d"
    }

    fn cpu_fwd(
        &self,
        x: &CpuStorage,
        x_layout: &Layout,
        weight: &CpuStorage,
        weight_layout: &Layout,
        bias: &CpuStorage,
        bias_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        self.validate(x_layout, weight_layout, bias_layout)?;
        let (x, weight, bias) = (
            f32_slice(x, x_layout)?,
            f32_slice(weight, weight_layout)?,
            f32_slice(bias, bias_layout)?,
        );
        let op = *self;
        let (plane, out_plane, k) = (op.height * op.width, op.out_h * op.out_w, op.kernel);
        let mut output = vec![0f32; op.batch * op.channels * out_plane];
        output
            .par_chunks_exact_mut(out_plane)
            .enumerate()
            .for_each(|(bc, out)| {
                let c = bc % op.channels;
                let input = &x[bc * plane..(bc + 1) * plane];
                let taps = &weight[c * k * k..(c + 1) * k * k];
                for oy in 0..op.out_h {
                    for ox in 0..op.out_w {
                        let mut acc = 0f32;
                        for ky in 0..k {
                            let iy = (oy * op.stride + ky) as isize - op.padding as isize;
                            if iy < 0 || iy >= op.height as isize {
                                continue;
                            }
                            let row = &input[iy as usize * op.width..(iy as usize + 1) * op.width];
                            for kx in 0..k {
                                let ix = (ox * op.stride + kx) as isize - op.padding as isize;
                                if ix >= 0 && ix < op.width as isize {
                                    acc += row[ix as usize] * taps[ky * k + kx];
                                }
                            }
                        }
                        out[oy * op.out_w + ox] = acc + bias[c];
                    }
                }
            });
        Ok((CpuStorage::F32(output), self.shape()))
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn metal_fwd(
        &self,
        x: &candle_core::MetalStorage,
        x_layout: &Layout,
        weight: &candle_core::MetalStorage,
        weight_layout: &Layout,
        bias: &candle_core::MetalStorage,
        bias_layout: &Layout,
    ) -> Result<(candle_core::MetalStorage, Shape)> {
        use crate::runtime::metal::{Grid, dispatch, load_pipeline};

        self.validate(x_layout, weight_layout, bias_layout)?;
        let kernel = match x.dtype() {
            DType::F32 => "depthwise_conv2d_f32",
            DType::F16 => "depthwise_conv2d_f16",
            dtype => candle_core::bail!("unsupported depthwise convolution dtype {dtype:?}"),
        };
        if weight.dtype() != x.dtype() || bias.dtype() != x.dtype() {
            candle_core::bail!(
                "depthwise convolution requires matching input, weight and bias dtypes"
            )
        }
        #[repr(C)]
        struct Params {
            count: u32,
            channels: u32,
            height: u32,
            width: u32,
            out_h: u32,
            out_w: u32,
            kernel: u32,
            stride: u32,
            padding: u32,
            activation: u32,
        }
        let shape = self.shape();
        let params = Params {
            count: shape.elem_count().try_into()?,
            channels: self.channels.try_into()?,
            height: self.height.try_into()?,
            width: self.width.try_into()?,
            out_h: self.out_h.try_into()?,
            out_w: self.out_w.try_into()?,
            kernel: self.kernel.try_into()?,
            stride: self.stride.try_into()?,
            padding: self.padding.try_into()?,
            activation: match self.activation {
                Activation::Relu => 1,
                Activation::Silu => 2,
                _ => 0,
            },
        };
        let pipeline = load_pipeline(x.device(), file!(), include_str!("dw_conv2d.metal"), kernel)?;
        dispatch(
            &pipeline,
            [(x, x_layout), (weight, weight_layout), (bias, bias_layout)],
            &params,
            x.dtype(),
            shape,
            Grid::Linear(params.count as usize),
        )
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        x: &candle_core::CudaStorage,
        x_layout: &Layout,
        weight: &candle_core::CudaStorage,
        weight_layout: &Layout,
        bias: &candle_core::CudaStorage,
        bias_layout: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};

        self.validate(x_layout, weight_layout, bias_layout)?;
        let elements = self.batch * self.channels * self.out_h * self.out_w;
        if elements == 0 {
            candle_core::bail!("depthwise convolution CUDA kernel needs a non-empty output")
        }
        let device = x.device().clone();
        let x = x.as_cuda_slice::<f32>()?;
        let x = x.slice(x_layout.start_offset()..);
        let weight = weight.as_cuda_slice::<f32>()?;
        let weight = weight.slice(weight_layout.start_offset()..);
        let bias = bias.as_cuda_slice::<f32>()?;
        let bias = bias.slice(bias_layout.start_offset()..);
        let output = unsafe { device.alloc::<f32>(elements) }?;
        let function = device.get_or_load_custom_func(
            "pp_doclayout_dw_conv2d_f32",
            CUDA_KERNEL_MODULE,
            PTX,
        )?;
        let mut builder = function.builder();
        builder.arg(&x);
        builder.arg(&weight);
        builder.arg(&bias);
        builder.arg(&output);
        candle_core::builder_arg!(
            builder,
            elements as u32,
            self.channels as u32,
            self.height as u32,
            self.width as u32,
            self.out_h as u32,
            self.out_w as u32,
            self.kernel as u32,
            self.stride as u32,
            self.padding as u32
        );
        const THREADS: u32 = 256;
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: ((elements as u32).div_ceil(THREADS), 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
        Ok((
            candle_core::CudaStorage::wrap_cuda_slice(output, device),
            self.shape(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use candle_nn::Conv2dConfig;

    /// Depthwise (3x3 stride 2, 5x5 stride 1) and 1x1 fast paths equal
    /// Candle's convolution for batch 1 and 2 on `device`.
    fn check(device: &Device) -> Result<()> {
        let cpu = Device::Cpu;
        let cases = [
            (16, 16, 3, 2, 1, 16),
            (16, 16, 5, 1, 2, 16),
            (12, 8, 1, 1, 0, 1),
        ];
        for (in_c, out_c, k, stride, padding, groups) in cases {
            let weight =
                Tensor::randn(0f32, 1., (out_c, in_c / groups, k, k), &cpu)?.to_device(device)?;
            let bias = Tensor::randn(0f32, 1., out_c, &cpu)?.to_device(device)?;
            let cfg = Conv2dConfig {
                padding,
                stride,
                groups,
                ..Default::default()
            };
            let conv = Conv2d::new(weight, Some(bias), cfg);
            let fast = FastConv2d::new(conv.clone()).unwrap();
            assert!(
                !matches!(fast.path, Path::General),
                "{k}x{k} took the general path"
            );
            for batch in [1, 2] {
                let x = Tensor::randn(0f32, 1., (batch, in_c, 13, 11), &cpu)?.to_device(device)?;
                let diff = (fast.forward(&x)? - conv.forward(&x)?)?
                    .abs()?
                    .flatten_all()?
                    .max(0)?
                    .to_scalar::<f32>()?;
                assert!(
                    diff < 1e-5,
                    "{k}x{k} g{groups} b{batch} on {device:?}: off by {diff}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn fast_convolutions_match_candle() -> Result<()> {
        check(&Device::Cpu)
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_depthwise_matches_cpu_and_candle_with_and_without_bias() -> Result<()> {
        use crate::runtime::metal::offset_fixture;

        let Ok(metal) = Device::new_metal(0) else {
            return Ok(());
        };
        let channels = 5;
        let x = offset_fixture((2, channels, 9, 11), DType::F32, |i| {
            (i % 29) as f32 / 29. - 0.5
        })?;
        let mx = x.to_device(&metal)?;
        let bias = offset_fixture(channels, DType::F32, |i| i as f32 / 7.)?;
        for (k, stride, padding) in [(3, 1, 0), (3, 2, 1), (5, 1, 2), (5, 2, 0)] {
            let weight = offset_fixture((channels, 1, k, k), DType::F32, |i| {
                (i % 17) as f32 / 17. - 0.5
            })?;
            let cfg = Conv2dConfig {
                groups: channels,
                padding,
                stride,
                ..Default::default()
            };
            for bias in [None, Some(&bias)] {
                let cpu_conv = Conv2d::new(weight.clone(), bias.cloned(), cfg);
                let metal_conv = Conv2d::new(
                    weight.to_device(&metal)?,
                    bias.map(|b| b.to_device(&metal)).transpose()?,
                    cfg,
                );
                let fast = FastConv2d::new(metal_conv.clone()).unwrap();
                assert!(matches!(fast.path, Path::Depthwise { .. }));
                let actual = fast.forward(&mx)?.to_device(&Device::Cpu)?;
                for expected in [
                    cpu_conv.forward(&x)?,
                    FastConv2d::new(cpu_conv).unwrap().forward(&x)?,
                    metal_conv.forward(&mx)?.to_device(&Device::Cpu)?,
                ] {
                    let error = (&actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
                    assert!(
                        error < 1e-5,
                        "k={k} stride={stride} padding={padding} error={error}"
                    );
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_fast_convolutions_match_candle() -> Result<()> {
        let Ok(device) = crate::runtime::cuda::CudaTestDevice::new() else {
            eprintln!("skipping: no CUDA device");
            return Ok(());
        };
        check(&device)
    }
}
