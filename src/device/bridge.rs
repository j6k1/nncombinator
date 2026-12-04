//! Implementation of the calculation process for bridge layers

use std::fmt::Debug;
use simdoperator::backend::common::Backend;
use crate::cast::Assume;
#[cfg(feature = "cuda")]
use crate::cuda::allocator::CudaAllocator;
#[cfg(feature = "cuda")]
use crate::cuda::{AsCudaView, CudaTensor1dPtr, CudaVec, CudaView, Kernel};
#[cfg(feature = "cuda")]
use crate::cuda::kernel::quantization::{DequantizingScalar, DequantizingScalarArgs, DequantizingScalarBatch, DequantizingScalarBatchArgs, QuantizingScalar, QuantizingScalarArgs, QuantizingScalarBatch, QuantizingScalarBatchArgs};
#[cfg(feature = "cuda")]
use crate::device::DeviceAllocator;
#[cfg(feature = "cuda")]
use crate::device::DeviceGpu;
use crate::device::{DeviceCpu, DeviceSimd};
use crate::error::{EvaluateError, TrainingError};
use crate::layer::BatchDataType;
#[cfg(feature = "cuda")]
use crate::layer::BatchSize;

/// Trait that defines the implementation of various calculation processes in the bridge layer
pub trait DeviceBridge<U,SO,PI,CI>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          PI: BatchDataType + Debug,
          CI: BatchDataType + Debug {
    /// Perform generalization of bias data
    /// # Arguments
    /// `input` - input data.
    ///
    /// # Errors
    ///
    /// This function may return the following errors
    /// * [`EvaluateError`]
    fn bridge_forward(&self, input:&PI) -> Result<CI, EvaluateError>;
    /// Error back propagation calculation
    /// # Arguments
    /// * `input` - input data.
    ///
    /// # Errors
    ///
    /// This function may return the following errors
    /// * [`TrainingError`]
    fn bridge_backward(&self, input: &CI) -> Result<PI, TrainingError>;
    /// Forward propagation calculation in batch
    /// # Arguments
    /// * `input` - input data.
    ///
    /// # Errors
    ///
    /// This function may return the following errors
    /// * [`TrainingError`]
    fn batch_bridge_forward(&self,input: &<PI as BatchDataType>::Type) ->
        Result<<CI as BatchDataType>::Type,EvaluateError>;
    /// Error back propagation in batch
    /// # Arguments
    /// * `loss` - input
    ///
    /// # Errors
    ///
    /// This function may return the following errors
    /// * [`TrainingError`]
    fn batch_bridge_backward(&self, input:&<CI as BatchDataType>::Type) ->
        Result<<PI as BatchDataType>::Type, TrainingError>;
}
impl<U,SO,PI,CI> DeviceBridge<U,SO,PI,CI> for DeviceCpu
    where U: Default + Clone + Copy + Debug + Send + Sync + Assume<SO> + 'static,
          SO: Default + Clone + Copy + Debug + Send + Sync + Assume<U> + 'static,
          for<'a> PI: From<&'a CI> + BatchDataType + Debug,
          for<'a> CI: From<&'a PI> + BatchDataType + Debug,
          for<'a> <PI as BatchDataType>::Type: From<&'a <CI as BatchDataType>::Type>,
          for<'a> <CI as BatchDataType>::Type: From<&'a <PI as BatchDataType>::Type> {
    fn bridge_forward(&self, input: &PI) -> Result<CI,EvaluateError> {
        Ok(input.into())
    }

    fn bridge_backward(&self, input: &CI) -> Result<PI,TrainingError> {
        Ok(input.into())
    }

    fn batch_bridge_forward(&self, input: &<PI as BatchDataType>::Type)
        -> Result<<CI as BatchDataType>::Type, EvaluateError> {
        Ok(input.into())
    }

    fn batch_bridge_backward(&self, input: &<CI as BatchDataType>::Type)
        -> Result<<PI as BatchDataType>::Type, TrainingError> {
        Ok(input.into())
    }
}
#[cfg(feature = "cuda")]
impl<U,SO,A,PI,CI> DeviceBridge<U,SO,PI,CI> for DeviceGpu<A>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          A: CudaAllocator,
          for<'a> &'a PI: AsCudaView<'a>,
          for<'a> &'a CI: AsCudaView<'a>,
          for<'a> PI: TryFrom<<&'a CI as CudaView<'a>>::Type> + BatchDataType + Debug,
          for<'a> CI: TryFrom<<&'a PI as CudaView<'a>>::Type> + BatchDataType + Debug,
          for<'a> &'a <PI as BatchDataType>::Type: AsCudaView<'a>,
          for<'a> &'a <CI as BatchDataType>::Type: AsCudaView<'a>,
          for<'a> <PI as BatchDataType>::Type: TryFrom<<&'a <CI as BatchDataType>::Type as CudaView<'a>>::Type>,
          for<'a> <CI as BatchDataType>::Type: TryFrom<<&'a <PI as BatchDataType>::Type as CudaView<'a>>::Type>,
          for<'a> EvaluateError: From<<<PI as BatchDataType>::Type as TryFrom<<&'a <CI as BatchDataType>::Type as CudaView<'a>>::Type>>::Error>,
          for<'a> EvaluateError: From<<<CI as BatchDataType>::Type as TryFrom<<&'a <PI as BatchDataType>::Type as CudaView<'a>>::Type>>::Error>,
          for<'a> TrainingError: From<<<PI as BatchDataType>::Type as TryFrom<<&'a <CI as BatchDataType>::Type as CudaView<'a>>::Type>>::Error>,
          for<'a> TrainingError: From<<<CI as BatchDataType>::Type as TryFrom<<&'a <PI as BatchDataType>::Type as CudaView<'a>>::Type>>::Error>,
          for<'a> EvaluateError: From<<PI as TryFrom<<&'a CI as CudaView<'a>>::Type>>::Error>,
          for<'a> EvaluateError: From<<CI as TryFrom<<&'a PI as CudaView<'a>>::Type>>::Error>,
          for<'a> TrainingError: From<<PI as TryFrom<<&'a CI as CudaView<'a>>::Type>>::Error>,
          for<'a> TrainingError: From<<CI as TryFrom<<&'a PI as CudaView<'a>>::Type>>::Error> {
    fn bridge_forward(&self, input: &PI) -> Result<CI, EvaluateError> {
        Ok(input.as_cuda_view().try_into()?)
    }

    fn bridge_backward(&self, input: &CI) -> Result<PI, TrainingError> {
        Ok(input.as_cuda_view().try_into()?)
    }

    fn batch_bridge_forward(&self, input: &<PI as BatchDataType>::Type)
        -> Result<<CI as BatchDataType>::Type, EvaluateError> {
        Ok(input.as_cuda_view().try_into()?)
    }

    fn batch_bridge_backward(&self, input: &<CI as BatchDataType>::Type)
        -> Result<<PI as BatchDataType>::Type, TrainingError> {
        Ok(input.as_cuda_view().try_into()?)
    }
}
/// Cross-type bridge for the quantized pipeline (i8 flows between layers and widens back to f32
/// at the dequantize boundary): forward is an exact widening cast, backward returns through a
/// round-half-away + symmetric clamp cast. Scaling never happens inside the bridge (it stays in
/// DeviceScale / ScalingMapper), so this mirrors the scalar mapper semantics exactly.
#[cfg(feature = "cuda")]
impl<U,SO,A,const N:usize> DeviceBridge<U,SO,CudaTensor1dPtr<i8,A,N>,CudaTensor1dPtr<f32,A,N>> for DeviceGpu<A>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          SO: Default + Clone + Copy + Debug + Send + Sync + 'static,
          A: CudaAllocator + Clone + Debug + 'static {
    fn bridge_forward(&self, input:&CudaTensor1dPtr<i8,A,N>) -> Result<CudaTensor1dPtr<f32,A,N>, EvaluateError> {
        let mut args = DequantizingScalarArgs::<'_,i8,f32,A,N>::new(input,CudaTensor1dPtr::new(self.get_allocator())?);

        DequantizingScalar::<'_,i8,f32,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn bridge_backward(&self, input: &CudaTensor1dPtr<f32,A,N>) -> Result<CudaTensor1dPtr<i8,A,N>, TrainingError> {
        let mut args = QuantizingScalarArgs::<'_,f32,i8,A,N>::new(input,CudaTensor1dPtr::new(self.get_allocator())?,127.0);

        QuantizingScalar::<'_,f32,i8,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn batch_bridge_forward(&self, input: &CudaVec<i8,CudaTensor1dPtr<i8,A,N>,A>) ->
        Result<CudaVec<f32,CudaTensor1dPtr<f32,A,N>,A>, EvaluateError> {
        let len = input.size() * N;

        let mut args = DequantizingScalarBatchArgs::<'_,i8,f32,A,N>::new(input,CudaVec::new(input.size(),self.get_allocator())?,len);

        DequantizingScalarBatch::<'_,i8,f32,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn batch_bridge_backward(&self, input:&CudaVec<f32,CudaTensor1dPtr<f32,A,N>,A>) ->
        Result<CudaVec<i8,CudaTensor1dPtr<i8,A,N>,A>, TrainingError> {
        let len = input.size() * N;

        let mut args = QuantizingScalarBatchArgs::<'_,f32,i8,A,N>::new(input,CudaVec::new(input.size(),self.get_allocator())?,len,127.0);

        QuantizingScalarBatch::<'_,f32,i8,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }
}
/// Mirror direction of the i8 bridge: an f32 parent feeding a quantized child narrows on forward
/// and widens on backward (see the pair above).
#[cfg(feature = "cuda")]
impl<U,SO,A,const N:usize> DeviceBridge<U,SO,CudaTensor1dPtr<f32,A,N>,CudaTensor1dPtr<i8,A,N>> for DeviceGpu<A>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          SO: Default + Clone + Copy + Debug + Send + Sync + 'static,
          A: CudaAllocator + Clone + Debug + 'static {
    fn bridge_forward(&self, input:&CudaTensor1dPtr<f32,A,N>) -> Result<CudaTensor1dPtr<i8,A,N>, EvaluateError> {
        let mut args = QuantizingScalarArgs::<'_,f32,i8,A,N>::new(input,CudaTensor1dPtr::new(self.get_allocator())?,127.0);

        QuantizingScalar::<'_,f32,i8,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn bridge_backward(&self, input: &CudaTensor1dPtr<i8,A,N>) -> Result<CudaTensor1dPtr<f32,A,N>, TrainingError> {
        let mut args = DequantizingScalarArgs::<'_,i8,f32,A,N>::new(input,CudaTensor1dPtr::new(self.get_allocator())?);

        DequantizingScalar::<'_,i8,f32,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn batch_bridge_forward(&self, input: &CudaVec<f32,CudaTensor1dPtr<f32,A,N>,A>) ->
        Result<CudaVec<i8,CudaTensor1dPtr<i8,A,N>,A>, EvaluateError> {
        let len = input.size() * N;

        let mut args = QuantizingScalarBatchArgs::<'_,f32,i8,A,N>::new(input,CudaVec::new(input.size(),self.get_allocator())?,len,127.0);

        QuantizingScalarBatch::<'_,f32,i8,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn batch_bridge_backward(&self, input:&CudaVec<i8,CudaTensor1dPtr<i8,A,N>,A>) ->
        Result<CudaVec<f32,CudaTensor1dPtr<f32,A,N>,A>, TrainingError> {
        let len = input.size() * N;

        let mut args = DequantizingScalarBatchArgs::<'_,i8,f32,A,N>::new(input,CudaVec::new(input.size(),self.get_allocator())?,len);

        DequantizingScalarBatch::<'_,i8,f32,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }
}
/// int16 variant of the cross-type bridges above (clamp limit 32767).
#[cfg(feature = "cuda")]
impl<U,SO,A,const N:usize> DeviceBridge<U,SO,CudaTensor1dPtr<i16,A,N>,CudaTensor1dPtr<f32,A,N>> for DeviceGpu<A>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          SO: Default + Clone + Copy + Debug + Send + Sync + 'static,
          A: CudaAllocator + Clone + Debug + 'static {
    fn bridge_forward(&self, input:&CudaTensor1dPtr<i16,A,N>) -> Result<CudaTensor1dPtr<f32,A,N>, EvaluateError> {
        let mut args = DequantizingScalarArgs::<'_,i16,f32,A,N>::new(input,CudaTensor1dPtr::new(self.get_allocator())?);

        DequantizingScalar::<'_,i16,f32,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn bridge_backward(&self, input: &CudaTensor1dPtr<f32,A,N>) -> Result<CudaTensor1dPtr<i16,A,N>, TrainingError> {
        let mut args = QuantizingScalarArgs::<'_,f32,i16,A,N>::new(input,CudaTensor1dPtr::new(self.get_allocator())?,32767.0);

        QuantizingScalar::<'_,f32,i16,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn batch_bridge_forward(&self, input: &CudaVec<i16,CudaTensor1dPtr<i16,A,N>,A>) ->
        Result<CudaVec<f32,CudaTensor1dPtr<f32,A,N>,A>, EvaluateError> {
        let len = input.size() * N;

        let mut args = DequantizingScalarBatchArgs::<'_,i16,f32,A,N>::new(input,CudaVec::new(input.size(),self.get_allocator())?,len);

        DequantizingScalarBatch::<'_,i16,f32,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn batch_bridge_backward(&self, input:&CudaVec<f32,CudaTensor1dPtr<f32,A,N>,A>) ->
        Result<CudaVec<i16,CudaTensor1dPtr<i16,A,N>,A>, TrainingError> {
        let len = input.size() * N;

        let mut args = QuantizingScalarBatchArgs::<'_,f32,i16,A,N>::new(input,CudaVec::new(input.size(),self.get_allocator())?,len,32767.0);

        QuantizingScalarBatch::<'_,f32,i16,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }
}
/// int16 mirror direction (see the f32 -> i8 bridge above).
#[cfg(feature = "cuda")]
impl<U,SO,A,const N:usize> DeviceBridge<U,SO,CudaTensor1dPtr<f32,A,N>,CudaTensor1dPtr<i16,A,N>> for DeviceGpu<A>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          SO: Default + Clone + Copy + Debug + Send + Sync + 'static,
          A: CudaAllocator + Clone + Debug + 'static {
    fn bridge_forward(&self, input:&CudaTensor1dPtr<f32,A,N>) -> Result<CudaTensor1dPtr<i16,A,N>, EvaluateError> {
        let mut args = QuantizingScalarArgs::<'_,f32,i16,A,N>::new(input,CudaTensor1dPtr::new(self.get_allocator())?,32767.0);

        QuantizingScalar::<'_,f32,i16,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn bridge_backward(&self, input: &CudaTensor1dPtr<i16,A,N>) -> Result<CudaTensor1dPtr<f32,A,N>, TrainingError> {
        let mut args = DequantizingScalarArgs::<'_,i16,f32,A,N>::new(input,CudaTensor1dPtr::new(self.get_allocator())?);

        DequantizingScalar::<'_,i16,f32,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn batch_bridge_forward(&self, input: &CudaVec<f32,CudaTensor1dPtr<f32,A,N>,A>) ->
        Result<CudaVec<i16,CudaTensor1dPtr<i16,A,N>,A>, EvaluateError> {
        let len = input.size() * N;

        let mut args = QuantizingScalarBatchArgs::<'_,f32,i16,A,N>::new(input,CudaVec::new(input.size(),self.get_allocator())?,len,32767.0);

        QuantizingScalarBatch::<'_,f32,i16,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn batch_bridge_backward(&self, input:&CudaVec<i16,CudaTensor1dPtr<i16,A,N>,A>) ->
        Result<CudaVec<f32,CudaTensor1dPtr<f32,A,N>,A>, TrainingError> {
        let len = input.size() * N;

        let mut args = DequantizingScalarBatchArgs::<'_,i16,f32,A,N>::new(input,CudaVec::new(input.size(),self.get_allocator())?,len);

        DequantizingScalarBatch::<'_,i16,f32,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }
}
impl<U,SO,PI,CI,BE> DeviceBridge<U,SO,PI,CI> for DeviceSimd<BE>
    where U: Default + Clone + Copy + Debug + Send + Sync + Assume<SO> + 'static,
          SO: Default + Clone + Copy + Debug + Send + Sync + Assume<U> + 'static,
          BE: Backend,
          for<'a> PI: From<&'a CI> + BatchDataType + Debug,
          for<'a> CI: From<&'a PI> + BatchDataType + Debug,
          for<'a> <PI as BatchDataType>::Type: From<&'a <CI as BatchDataType>::Type>,
          for<'a> <CI as BatchDataType>::Type: From<&'a <PI as BatchDataType>::Type> {
    fn bridge_forward(&self, input: &PI) -> Result<CI,EvaluateError> {
        Ok(input.into())
    }

    fn bridge_backward(&self, input: &CI) -> Result<PI,TrainingError> {
        Ok(input.into())
    }

    fn batch_bridge_forward(&self, input: &<PI as BatchDataType>::Type)
                            -> Result<<CI as BatchDataType>::Type, EvaluateError> {
        Ok(input.into())
    }

    fn batch_bridge_backward(&self, input: &<CI as BatchDataType>::Type)
                             -> Result<<PI as BatchDataType>::Type, TrainingError> {
        Ok(input.into())
    }
}
