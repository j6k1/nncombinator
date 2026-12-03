//! Quantization / dequantization primitives for the int8 pipeline.
//!
//! The elementwise wrappers deliberately keep type conversion and scaling as separate operations
//! so they can be composed by `crate::mapper::ScalingMapper` / bridge implementations, which never
//! fuse the two steps. All kernels use grid-stride loops over a flat buffer; the row-major layout
//! of the source tensors is preserved.
//!
//! The quantizing wrappers are generic over the input and output scalar types (`T`, `Q`) while the
//! kernel instantiations are provided for f32 <-> i8 and f32 <-> i16: the concrete symbol bindings
//! live in the specialized `Kernel` impls, so further widths only need new specializations here and
//! a matching `__global__` shim in src/kernel.cu (the device-side templates already support them).

use std::ffi::c_uint;
use std::fmt::Debug;
use std::marker::PhantomData;
use cuda_runtime_sys::dim3;
use libc::{c_void, size_t};
use crate::cuda::{AsKernelPtr, AsMutPtr, CudaConstPtr, CudaMutPtr, CooperativeKernel, CudaTensor1dPtr, CudaTensor2dPtr, CudaVec, Kernel, KernelArgs, KernelLaunchConfig, WriteMemory};
use crate::cuda::allocator::CudaAllocator;

extern "C" {
    fn scale_matrix_float(input: *const f32, output: *mut f32, len: size_t, factor: f32);
    fn scale_matrix_double(input: *const f64, output: *mut f64, len: size_t, factor: f64);
    fn inverse_scale_matrix_float(input: *const f32, output: *mut f32, len: size_t, divisor: f32);
    fn inverse_scale_matrix_double(input: *const f64, output: *mut f64, len: size_t, divisor: f64);
    fn quantizing_scalar_float_to_int8(input: *const f32, output: *mut i8, len: size_t, lim: f32);
    fn quantizing_scalar_float_to_int16(input: *const f32, output: *mut i16, len: size_t, lim: f32);
    fn dequantizing_scalar_int8_to_float(input: *const i8, output: *mut f32, len: size_t);
    fn dequantizing_scalar_int16_to_float(input: *const i16, output: *mut f32, len: size_t);
    // Must be launched with cudaLaunchCooperativeKernel (see crate::cuda::CooperativeKernel).
    fn quantizing_linear_layer_float_to_int8(units: *const f32, bias: *const f32, qunits: *mut i8, qbias: *mut i8, scratch: *mut f32, stats_out: *mut f32, ni: size_t, no: size_t, input_max: f32, lim: f32);
    // Must be launched with cudaLaunchCooperativeKernel (see crate::cuda::CooperativeKernel).
    fn quantizing_linear_layer_float_to_int16(units: *const f32, bias: *const f32, qunits: *mut i16, qbias: *mut i16, scratch: *mut f32, stats_out: *mut f32, ni: size_t, no: size_t, input_max: f32, lim: f32);
}

/// Elementwise grid-stride launch config for flat buffers of `len` elements.
fn elementwise_config(len:usize) -> KernelLaunchConfig {
    KernelLaunchConfig {
        grid_dim: dim3 { x: (len + 255) as c_uint / 256, y: 1, z: 1 },
        block_dim: dim3 { x: 256, y: 1, z: 1 },
        shared_memory_size: 0
    }
}

/// Argument list of the elementwise scaling of a single 1d tensor (output = input * factor).
pub struct ScaleMatrixArgs<'a,T,A,const N:usize>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    input: CudaConstPtr<'a,CudaTensor1dPtr<T,A,N>>,
    pub output: CudaTensor1dPtr<T,A,N>,
    len: usize,
    factor: T
}
impl<'a,T,A,const N:usize> ScaleMatrixArgs<'a,T,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    /// Create a ScaleMatrixArgs instance
    /// # Arguments
    /// * `input` - input tensor
    /// * `output` - output tensor (same length)
    /// * `factor` - multiplicative scale factor
    pub fn new(input:&'a CudaTensor1dPtr<T,A,N>, output:CudaTensor1dPtr<T,A,N>, factor:T) -> ScaleMatrixArgs<'a,T,A,N> {
        ScaleMatrixArgs {
            input: CudaConstPtr::new(input),
            output: output,
            len: N,
            factor: factor
        }
    }
}
impl<'a,T,A,const N:usize> KernelArgs for ScaleMatrixArgs<'a,T,A,N>
    where T: AsKernelPtr + Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.input,
            &mut self.output,
            &mut self.len,
            &mut self.factor
        ]
    }
}
/// Elementwise scaling of a single 1d tensor (output = input * factor).
pub struct ScaleMatrix<'a,T,A,const N:usize>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    t:PhantomData<T>,
    a:PhantomData<A>,
    n:PhantomData<[();N]>,
    l:PhantomData<&'a ()>
}
impl<'a,T,A,const N:usize> ScaleMatrix<'a,T,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    /// Create a ScaleMatrix instance
    pub fn new() -> ScaleMatrix<'a,T,A,N> {
        ScaleMatrix {
            t: PhantomData::<T>,
            a: PhantomData::<A>,
            n: PhantomData::<[();N]>,
            l: PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const N:usize> Kernel for ScaleMatrix<'a,f32,A,N> where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = scale_matrix_float as *const c_void;
    type Args = ScaleMatrixArgs<'a,f32,A,N>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        elementwise_config(args.len)
    }
}
impl<'a,A,const N:usize> Kernel for ScaleMatrix<'a,f64,A,N> where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = scale_matrix_double as *const c_void;
    type Args = ScaleMatrixArgs<'a,f64,A,N>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        elementwise_config(args.len)
    }
}

/// Argument list of the batched elementwise scaling (output = input * factor).
pub struct ScaleMatrixBatchArgs<'a,T,A,const N:usize>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    input: CudaConstPtr<'a,CudaVec<T,CudaTensor1dPtr<T,A,N>,A>>,
    pub output: CudaVec<T,CudaTensor1dPtr<T,A,N>,A>,
    len: usize,
    factor: T
}
impl<'a,T,A,const N:usize> ScaleMatrixBatchArgs<'a,T,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    /// Create a ScaleMatrixBatchArgs instance
    /// # Arguments
    /// * `input` - input batch buffer (contiguous)
    /// * `output` - output batch buffer
    /// * `len` - total number of elements to scale
    /// * `factor` - multiplicative scale factor
    pub fn new(input:&'a CudaVec<T,CudaTensor1dPtr<T,A,N>,A>, output:CudaVec<T,CudaTensor1dPtr<T,A,N>,A>, len:usize, factor:T) -> ScaleMatrixBatchArgs<'a,T,A,N> {
        ScaleMatrixBatchArgs {
            input: CudaConstPtr::new(input),
            output: output,
            len: len,
            factor: factor
        }
    }
}
impl<'a,T,A,const N:usize> KernelArgs for ScaleMatrixBatchArgs<'a,T,A,N>
    where T: AsKernelPtr + Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.input,
            &mut self.output,
            &mut self.len,
            &mut self.factor
        ]
    }
}
/// Batched elementwise scaling (output = input * factor).
pub struct ScaleMatrixBatch<'a,T,A,const N:usize>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    t:PhantomData<T>,
    a:PhantomData<A>,
    n:PhantomData<[();N]>,
    l:PhantomData<&'a ()>
}
impl<'a,T,A,const N:usize> ScaleMatrixBatch<'a,T,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    /// Create a ScaleMatrixBatch instance
    pub fn new() -> ScaleMatrixBatch<'a,T,A,N> {
        ScaleMatrixBatch {
            t: PhantomData::<T>,
            a: PhantomData::<A>,
            n: PhantomData::<[();N]>,
            l: PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const N:usize> Kernel for ScaleMatrixBatch<'a,f32,A,N> where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = scale_matrix_float as *const c_void;
    type Args = ScaleMatrixBatchArgs<'a,f32,A,N>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        elementwise_config(args.len)
    }
}
impl<'a,A,const N:usize> Kernel for ScaleMatrixBatch<'a,f64,A,N> where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = scale_matrix_double as *const c_void;
    type Args = ScaleMatrixBatchArgs<'a,f64,A,N>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        elementwise_config(args.len)
    }
}

/// Argument list of the elementwise inverse scaling of a single 1d tensor (output = input / divisor).
pub struct InverseScaleMatrixArgs<'a,T,A,const N:usize>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    input: CudaConstPtr<'a,CudaTensor1dPtr<T,A,N>>,
    pub output: CudaTensor1dPtr<T,A,N>,
    len: usize,
    divisor: T
}
impl<'a,T,A,const N:usize> InverseScaleMatrixArgs<'a,T,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    /// Create an InverseScaleMatrixArgs instance
    /// # Arguments
    /// * `input` - input tensor
    /// * `output` - output tensor (same length)
    /// * `divisor` - divisor of the inverse scaling
    pub fn new(input:&'a CudaTensor1dPtr<T,A,N>, output:CudaTensor1dPtr<T,A,N>, divisor:T) -> InverseScaleMatrixArgs<'a,T,A,N> {
        InverseScaleMatrixArgs {
            input: CudaConstPtr::new(input),
            output: output,
            len: N,
            divisor: divisor
        }
    }
}
impl<'a,T,A,const N:usize> KernelArgs for InverseScaleMatrixArgs<'a,T,A,N>
    where T: AsKernelPtr + Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.input,
            &mut self.output,
            &mut self.len,
            &mut self.divisor
        ]
    }
}
/// Elementwise inverse scaling of a single 1d tensor (output = input / divisor).
pub struct InverseScaleMatrix<'a,T,A,const N:usize>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    t:PhantomData<T>,
    a:PhantomData<A>,
    n:PhantomData<[();N]>,
    l:PhantomData<&'a ()>
}
impl<'a,T,A,const N:usize> InverseScaleMatrix<'a,T,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    /// Create an InverseScaleMatrix instance
    pub fn new() -> InverseScaleMatrix<'a,T,A,N> {
        InverseScaleMatrix {
            t: PhantomData::<T>,
            a: PhantomData::<A>,
            n: PhantomData::<[();N]>,
            l: PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const N:usize> Kernel for InverseScaleMatrix<'a,f32,A,N> where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = inverse_scale_matrix_float as *const c_void;
    type Args = InverseScaleMatrixArgs<'a,f32,A,N>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        elementwise_config(args.len)
    }
}
impl<'a,A,const N:usize> Kernel for InverseScaleMatrix<'a,f64,A,N> where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = inverse_scale_matrix_double as *const c_void;
    type Args = InverseScaleMatrixArgs<'a,f64,A,N>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        elementwise_config(args.len)
    }
}

/// Argument list of the batched elementwise inverse scaling (output = input / divisor).
pub struct InverseScaleMatrixBatchArgs<'a,T,A,const N:usize>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    input: CudaConstPtr<'a,CudaVec<T,CudaTensor1dPtr<T,A,N>,A>>,
    pub output: CudaVec<T,CudaTensor1dPtr<T,A,N>,A>,
    len: usize,
    divisor: T
}
impl<'a,T,A,const N:usize> InverseScaleMatrixBatchArgs<'a,T,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    /// Create an InverseScaleMatrixBatchArgs instance
    /// # Arguments
    /// * `input` - input batch buffer (contiguous)
    /// * `output` - output batch buffer
    /// * `len` - total number of elements to scale
    /// * `divisor` - divisor of the inverse scaling
    pub fn new(input:&'a CudaVec<T,CudaTensor1dPtr<T,A,N>,A>, output:CudaVec<T,CudaTensor1dPtr<T,A,N>,A>, len:usize, divisor:T) -> InverseScaleMatrixBatchArgs<'a,T,A,N> {
        InverseScaleMatrixBatchArgs {
            input: CudaConstPtr::new(input),
            output: output,
            len: len,
            divisor: divisor
        }
    }
}
impl<'a,T,A,const N:usize> KernelArgs for InverseScaleMatrixBatchArgs<'a,T,A,N>
    where T: AsKernelPtr + Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.input,
            &mut self.output,
            &mut self.len,
            &mut self.divisor
        ]
    }
}
/// Batched elementwise inverse scaling (output = input / divisor).
pub struct InverseScaleMatrixBatch<'a,T,A,const N:usize>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    t:PhantomData<T>,
    a:PhantomData<A>,
    n:PhantomData<[();N]>,
    l:PhantomData<&'a ()>
}
impl<'a,T,A,const N:usize> InverseScaleMatrixBatch<'a,T,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    /// Create an InverseScaleMatrixBatch instance
    pub fn new() -> InverseScaleMatrixBatch<'a,T,A,N> {
        InverseScaleMatrixBatch {
            t: PhantomData::<T>,
            a: PhantomData::<A>,
            n: PhantomData::<[();N]>,
            l: PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const N:usize> Kernel for InverseScaleMatrixBatch<'a,f32,A,N> where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = inverse_scale_matrix_float as *const c_void;
    type Args = InverseScaleMatrixBatchArgs<'a,f32,A,N>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        elementwise_config(args.len)
    }
}
impl<'a,A,const N:usize> Kernel for InverseScaleMatrixBatch<'a,f64,A,N> where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = inverse_scale_matrix_double as *const c_void;
    type Args = InverseScaleMatrixBatchArgs<'a,f64,A,N>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        elementwise_config(args.len)
    }
}

/// Argument list of the quantizing scalar conversion (T -> Q) with round-half-away-from-zero and a
/// symmetric clamp to +-`lim`, applied to a single 1d tensor. Scaling must be applied beforehand as
/// a separate step (bridge / ScalarMapper semantics keep the two operations distinct).
pub struct QuantizingScalarArgs<'a,T,Q,A,const N:usize>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    input: CudaConstPtr<'a,CudaTensor1dPtr<T,A,N>>,
    pub output: CudaTensor1dPtr<Q,A,N>,
    len: usize,
    lim: f32
}
impl<'a,T,Q,A,const N:usize> QuantizingScalarArgs<'a,T,Q,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    /// Create a QuantizingScalarArgs instance
    /// # Arguments
    /// * `input` - already scaled input tensor
    /// * `output` - quantized output tensor (same length)
    /// * `lim` - symmetric clamp limit (Q::max_value() as f32, e.g. 127.0 for i8)
    pub fn new(input:&'a CudaTensor1dPtr<T,A,N>, output:CudaTensor1dPtr<Q,A,N>, lim:f32) -> QuantizingScalarArgs<'a,T,Q,A,N> {
        QuantizingScalarArgs {
            input: CudaConstPtr::new(input),
            output: output,
            len: N,
            lim: lim
        }
    }
}
impl<'a,T,Q,A,const N:usize> KernelArgs for QuantizingScalarArgs<'a,T,Q,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.input,
            &mut self.output,
            &mut self.len,
            &mut self.lim
        ]
    }
}
/// Quantizing scalar conversion (T -> Q) with rounding and symmetric clamp (single 1d tensor).
pub struct QuantizingScalar<'a,T,Q,A,const N:usize>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    t:PhantomData<T>,
    q:PhantomData<Q>,
    a:PhantomData<A>,
    n:PhantomData<[();N]>,
    l:PhantomData<&'a ()>
}
impl<'a,T,Q,A,const N:usize> QuantizingScalar<'a,T,Q,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    /// Create a QuantizingScalar instance
    pub fn new() -> QuantizingScalar<'a,T,Q,A,N> {
        QuantizingScalar {
            t: PhantomData::<T>,
            q: PhantomData::<Q>,
            a: PhantomData::<A>,
            n: PhantomData::<[();N]>,
            l: PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const N:usize> Kernel for QuantizingScalar<'a,f32,i8,A,N> where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = quantizing_scalar_float_to_int8 as *const c_void;
    type Args = QuantizingScalarArgs<'a,f32,i8,A,N>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        elementwise_config(args.len)
    }
}
impl<'a,A,const N:usize> Kernel for QuantizingScalar<'a,f32,i16,A,N> where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = quantizing_scalar_float_to_int16 as *const c_void;
    type Args = QuantizingScalarArgs<'a,f32,i16,A,N>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        elementwise_config(args.len)
    }
}

/// Argument list of the batched quantizing scalar conversion (T -> Q) with rounding and symmetric clamp.
pub struct QuantizingScalarBatchArgs<'a,T,Q,A,const N:usize>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    input: CudaConstPtr<'a,CudaVec<T,CudaTensor1dPtr<T,A,N>,A>>,
    pub output: CudaVec<Q,CudaTensor1dPtr<Q,A,N>,A>,
    len: usize,
    lim: f32
}
impl<'a,T,Q,A,const N:usize> QuantizingScalarBatchArgs<'a,T,Q,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    /// Create a QuantizingScalarBatchArgs instance
    /// # Arguments
    /// * `input` - already scaled input batch buffer (contiguous)
    /// * `output` - quantized output batch buffer
    /// * `len` - total number of elements to convert
    /// * `lim` - symmetric clamp limit (Q::max_value() as f32, e.g. 127.0 for i8)
    pub fn new(input:&'a CudaVec<T,CudaTensor1dPtr<T,A,N>,A>, output:CudaVec<Q,CudaTensor1dPtr<Q,A,N>,A>, len:usize, lim:f32) -> QuantizingScalarBatchArgs<'a,T,Q,A,N> {
        QuantizingScalarBatchArgs {
            input: CudaConstPtr::new(input),
            output: output,
            len: len,
            lim: lim
        }
    }
}
impl<'a,T,Q,A,const N:usize> KernelArgs for QuantizingScalarBatchArgs<'a,T,Q,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.input,
            &mut self.output,
            &mut self.len,
            &mut self.lim
        ]
    }
}
/// Batched quantizing scalar conversion (T -> Q) with rounding and symmetric clamp.
pub struct QuantizingScalarBatch<'a,T,Q,A,const N:usize>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    t:PhantomData<T>,
    q:PhantomData<Q>,
    a:PhantomData<A>,
    n:PhantomData<[();N]>,
    l:PhantomData<&'a ()>
}
impl<'a,T,Q,A,const N:usize> QuantizingScalarBatch<'a,T,Q,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    /// Create a QuantizingScalarBatch instance
    pub fn new() -> QuantizingScalarBatch<'a,T,Q,A,N> {
        QuantizingScalarBatch {
            t: PhantomData::<T>,
            q: PhantomData::<Q>,
            a: PhantomData::<A>,
            n: PhantomData::<[();N]>,
            l: PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const N:usize> Kernel for QuantizingScalarBatch<'a,f32,i8,A,N> where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = quantizing_scalar_float_to_int8 as *const c_void;
    type Args = QuantizingScalarBatchArgs<'a,f32,i8,A,N>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        elementwise_config(args.len)
    }
}
impl<'a,A,const N:usize> Kernel for QuantizingScalarBatch<'a,f32,i16,A,N> where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = quantizing_scalar_float_to_int16 as *const c_void;
    type Args = QuantizingScalarBatchArgs<'a,f32,i16,A,N>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        elementwise_config(args.len)
    }
}

/// Argument list of the dequantizing scalar conversion (T -> Q, an exact widening cast) of a
/// single 1d tensor. The inverse scaling by the quantization scale is a separate step.
pub struct DequantizingScalarArgs<'a,T,Q,A,const N:usize>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    input: CudaConstPtr<'a,CudaTensor1dPtr<T,A,N>>,
    pub output: CudaTensor1dPtr<Q,A,N>,
    len: usize
}
impl<'a,T,Q,A,const N:usize> DequantizingScalarArgs<'a,T,Q,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    /// Create a DequantizingScalarArgs instance
    pub fn new(input:&'a CudaTensor1dPtr<T,A,N>, output:CudaTensor1dPtr<Q,A,N>) -> DequantizingScalarArgs<'a,T,Q,A,N> {
        DequantizingScalarArgs {
            input: CudaConstPtr::new(input),
            output: output,
            len: N
        }
    }
}
impl<'a,T,Q,A,const N:usize> KernelArgs for DequantizingScalarArgs<'a,T,Q,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.input,
            &mut self.output,
            &mut self.len
        ]
    }
}
/// Dequantizing scalar conversion (T -> Q, an exact widening cast) of a single 1d tensor.
pub struct DequantizingScalar<'a,T,Q,A,const N:usize>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    t:PhantomData<T>,
    q:PhantomData<Q>,
    a:PhantomData<A>,
    n:PhantomData<[();N]>,
    l:PhantomData<&'a ()>
}
impl<'a,T,Q,A,const N:usize> DequantizingScalar<'a,T,Q,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    /// Create a DequantizingScalar instance
    pub fn new() -> DequantizingScalar<'a,T,Q,A,N> {
        DequantizingScalar {
            t: PhantomData::<T>,
            q: PhantomData::<Q>,
            a: PhantomData::<A>,
            n: PhantomData::<[();N]>,
            l: PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const N:usize> Kernel for DequantizingScalar<'a,i8,f32,A,N> where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = dequantizing_scalar_int8_to_float as *const c_void;
    type Args = DequantizingScalarArgs<'a,i8,f32,A,N>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        elementwise_config(args.len)
    }
}
impl<'a,A,const N:usize> Kernel for DequantizingScalar<'a,i16,f32,A,N> where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = dequantizing_scalar_int16_to_float as *const c_void;
    type Args = DequantizingScalarArgs<'a,i16,f32,A,N>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        elementwise_config(args.len)
    }
}

/// Argument list of the batched dequantizing scalar conversion (T -> Q, an exact widening cast).
pub struct DequantizingScalarBatchArgs<'a,T,Q,A,const N:usize>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    input: CudaConstPtr<'a,CudaVec<T,CudaTensor1dPtr<T,A,N>,A>>,
    pub output: CudaVec<Q,CudaTensor1dPtr<Q,A,N>,A>,
    len: usize
}
impl<'a,T,Q,A,const N:usize> DequantizingScalarBatchArgs<'a,T,Q,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    /// Create a DequantizingScalarBatchArgs instance
    /// # Arguments
    /// * `input` - quantized input batch buffer (contiguous)
    /// * `output` - dequantized output batch buffer
    /// * `len` - total number of elements to convert
    pub fn new(input:&'a CudaVec<T,CudaTensor1dPtr<T,A,N>,A>, output:CudaVec<Q,CudaTensor1dPtr<Q,A,N>,A>, len:usize) -> DequantizingScalarBatchArgs<'a,T,Q,A,N> {
        DequantizingScalarBatchArgs {
            input: CudaConstPtr::new(input),
            output: output,
            len: len
        }
    }
}
impl<'a,T,Q,A,const N:usize> KernelArgs for DequantizingScalarBatchArgs<'a,T,Q,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.input,
            &mut self.output,
            &mut self.len
        ]
    }
}
/// Batched dequantizing scalar conversion (T -> Q, an exact widening cast).
pub struct DequantizingScalarBatch<'a,T,Q,A,const N:usize>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    t:PhantomData<T>,
    q:PhantomData<Q>,
    a:PhantomData<A>,
    n:PhantomData<[();N]>,
    l:PhantomData<&'a ()>
}
impl<'a,T,Q,A,const N:usize> DequantizingScalarBatch<'a,T,Q,A,N>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    /// Create a DequantizingScalarBatch instance
    pub fn new() -> DequantizingScalarBatch<'a,T,Q,A,N> {
        DequantizingScalarBatch {
            t: PhantomData::<T>,
            q: PhantomData::<Q>,
            a: PhantomData::<A>,
            n: PhantomData::<[();N]>,
            l: PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const N:usize> Kernel for DequantizingScalarBatch<'a,i8,f32,A,N> where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = dequantizing_scalar_int8_to_float as *const c_void;
    type Args = DequantizingScalarBatchArgs<'a,i8,f32,A,N>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        elementwise_config(args.len)
    }
}
impl<'a,A,const N:usize> Kernel for DequantizingScalarBatch<'a,i16,f32,A,N> where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = dequantizing_scalar_int16_to_float as *const c_void;
    type Args = DequantizingScalarBatchArgs<'a,i16,f32,A,N>;

    fn launch_config(&self,args:&Self::Args) -> KernelLaunchConfig {
        elementwise_config(args.len)
    }
}

/// Argument list of the fused single-launch quantization of one linear layer (weights + bias).
/// The kernel computes the global weight abs-max, quantizes units and bias from T to Q in row-major
/// layout, and derives `raw_next_input_max`, all within one cooperative launch. It writes
/// `[w_max, raw_next_input_max]` into `stats`; the shift / scale tuple is completed host-side so
/// it matches the CPU reference formula bit for bit (see DeviceQuantizedLinear::quantization).
pub struct QuantizingLinearLayerArgs<'a,T,Q,A,const NI:usize,const NO:usize>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    units: CudaConstPtr<'a,CudaTensor2dPtr<T,A,NI,NO>>,
    bias: CudaConstPtr<'a,CudaTensor1dPtr<T,A,NO>>,
    pub qunits: CudaTensor2dPtr<Q,A,NI,NO>,
    pub qbias: CudaTensor1dPtr<Q,A,NO>,
    scratch: CudaTensor1dPtr<f32,A,4>,
    pub stats: CudaTensor1dPtr<f32,A,4>,
    ni: usize,
    no: usize,
    input_max: f32,
    lim: f32
}
impl<'a,T,Q,A,const NI:usize,const NO:usize> QuantizingLinearLayerArgs<'a,T,Q,A,NI,NO>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + Debug + 'static,
          for<'z> CudaMutPtr<'z,f32,A>: WriteMemory<f32> + AsMutPtr<f32> {
    /// Create a QuantizingLinearLayerArgs instance. The scratch buffer is zeroed here and the
    /// kernel leaves it zeroed on exit, so reusing the same args object keeps every subsequent
    /// quantization at exactly one launch.
    /// # Arguments
    /// * `units` - weights in row-major [NI][NO] layout
    /// * `bias` - bias (length NO)
    /// * `qunits` - quantized output for the weights (row-major, same shape as units)
    /// * `qbias` - quantized output for the bias
    /// * `scratch` - 4-element float scratch buffer (first two slots used by the kernel)
    /// * `stats` - 4-element float buffer receiving [w_max, raw_next_input_max]
    /// * `input_max` - maximum absolute value of the layer input domain
    /// * `lim` - symmetric clamp limit (Q::max_value() as f32, e.g. 127.0 for i8)
    pub fn new(units:&'a CudaTensor2dPtr<T,A,NI,NO>,
               bias:&'a CudaTensor1dPtr<T,A,NO>,
               qunits:CudaTensor2dPtr<Q,A,NI,NO>,
               qbias:CudaTensor1dPtr<Q,A,NO>,
               mut scratch:CudaTensor1dPtr<f32,A,4>,
               stats:CudaTensor1dPtr<f32,A,4>,
               input_max:f32, lim:f32) -> Result<QuantizingLinearLayerArgs<'a,T,Q,A,NI,NO>,crate::cuda::CudaError> {
        let zeros = [0.0f32; 4];
        scratch.memcpy(zeros.as_ptr(), 4)?;
        Ok(QuantizingLinearLayerArgs {
            units: CudaConstPtr::new(units),
            bias: CudaConstPtr::new(bias),
            qunits: qunits,
            qbias: qbias,
            scratch: scratch,
            stats: stats,
            ni: NI,
            no: NO,
            input_max: input_max,
            lim: lim
        })
    }
}
impl<'a,T,Q,A,const NI:usize,const NO:usize> KernelArgs for QuantizingLinearLayerArgs<'a,T,Q,A,NI,NO>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    fn as_vec(&mut self) -> Vec<&mut dyn AsKernelPtr> {
        vec![
            &mut self.units,
            &mut self.bias,
            &mut self.qunits,
            &mut self.qbias,
            &mut self.scratch,
            &mut self.stats,
            &mut self.ni,
            &mut self.no,
            &mut self.input_max,
            &mut self.lim
        ]
    }
}
/// Fused single-launch quantization of one linear layer (cooperative kernel).
pub struct QuantizingLinearLayer<'a,T,Q,A,const NI:usize,const NO:usize>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    t:PhantomData<T>,
    q:PhantomData<Q>,
    a:PhantomData<A>,
    ni:PhantomData<[();NI]>,
    no:PhantomData<[();NO]>,
    l:PhantomData<&'a ()>
}
impl<'a,T,Q,A,const NI:usize,const NO:usize> QuantizingLinearLayer<'a,T,Q,A,NI,NO>
    where T: Debug + Default + Clone + Copy + Send + Sync + 'static,
          Q: Debug + Default + Clone + Copy + Send + Sync + 'static,
          A: CudaAllocator + 'static {
    /// Create a QuantizingLinearLayer instance
    pub fn new() -> QuantizingLinearLayer<'a,T,Q,A,NI,NO> {
        QuantizingLinearLayer {
            t: PhantomData::<T>,
            q: PhantomData::<Q>,
            a: PhantomData::<A>,
            ni: PhantomData::<[();NI]>,
            no: PhantomData::<[();NO]>,
            l: PhantomData::<&'a ()>
        }
    }
}
impl<'a,A,const NI:usize,const NO:usize> CooperativeKernel for QuantizingLinearLayer<'a,f32,i8,A,NI,NO>
    where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = quantizing_linear_layer_float_to_int8 as *const c_void;
    type Args = QuantizingLinearLayerArgs<'a,f32,i8,A,NI,NO>;

    fn launch_config(&self,_:&Self::Args) -> KernelLaunchConfig {
        // Cooperative launches require every block to be resident. 8 blocks of 256 threads with a
        // tiny register footprint stay well within the residency limits of any sm_70+ device;
        // grid-stride loops cover any layer size. cudaErrorCooperativeLaunchTooLarge is surfaced
        // as an error (never a hang) if this assumption is ever violated.
        KernelLaunchConfig {
            grid_dim: dim3 { x: 8, y: 1, z: 1 },
            block_dim: dim3 { x: 256, y: 1, z: 1 },
            shared_memory_size: 0
        }
    }
}
impl<'a,A,const NI:usize,const NO:usize> CooperativeKernel for QuantizingLinearLayer<'a,f32,i16,A,NI,NO>
    where A: CudaAllocator + 'static {
    const FUNC_PTR: *const c_void = quantizing_linear_layer_float_to_int16 as *const c_void;
    type Args = QuantizingLinearLayerArgs<'a,f32,i16,A,NI,NO>;

    fn launch_config(&self,_:&Self::Args) -> KernelLaunchConfig {
        KernelLaunchConfig {
            grid_dim: dim3 { x: 8, y: 1, z: 1 },
            block_dim: dim3 { x: 256, y: 1, z: 1 },
            shared_memory_size: 0
        }
    }
}
