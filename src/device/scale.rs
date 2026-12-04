//! Computational processes used in the implementation of scale layers

use std::fmt::Debug;
use std::ops::{Mul, Div};
use simdoperator::backend::common::Backend;
#[cfg(feature = "cuda")]
use crate::cuda::{CudaTensor1dPtr, CudaVec, Kernel, TryClone};
#[cfg(feature = "cuda")]
use crate::cuda::allocator::CudaAllocator;
#[cfg(feature = "cuda")]
use crate::cuda::kernel::quantization::{InverseScaleMatrix, InverseScaleMatrixArgs, InverseScaleMatrixBatch, InverseScaleMatrixBatchArgs, ScaleMatrix, ScaleMatrixArgs, ScaleMatrixBatch, ScaleMatrixBatchArgs};
#[cfg(feature = "cuda")]
use crate::device::{DeviceAllocator, DeviceGpu};
use crate::device::{DeviceCpu, DeviceSimd};
use crate::error::{EvaluateError};
use crate::layer::{BatchDataType, BatchSize};

/// Trait that defines the implementation of inverse scaling processes in the scale layer.
pub trait DeviceScale<U,IO,const N: usize>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          IO: BatchDataType + Debug,
          <IO as BatchDataType>::Type: BatchSize + Debug {
    /// inverse scaling calculation.
    ///
    /// # Arguments
    /// * `scale` - input scale
    /// * `input` - input
    ///
    /// # Errors
    ///
    /// This function may return the following errors
    /// * [`EvaluateError`]
    fn inverse_scaling<'a>(&self, scale: U, input: &'a IO) -> Result<IO, EvaluateError>;
    /// scaling calculation.
    ///
    /// # Arguments
    /// * `scale` - input scale
    /// * `input` - input
    ///
    /// # Errors
    ///
    /// This function may return the following errors
    /// * [`TrainingError`]
    fn scaling<'a>(&self, scale: U, input: &'a IO) -> Result<IO, EvaluateError>;
    /// Duplicate the input exactly as it is and return it
    ///
    /// # Arguments
    /// * `input` - input
    ///
    /// # Errors
    ///
    /// This function may return the following errors
    /// * [`TrainingError`]
    fn identity<'a>(&self, input: &'a IO) -> Result<IO, EvaluateError>;
    /// batch inverse scaling calculation in batch.
    ///
    /// # Arguments
    /// * `scale` - input scale
    /// * `input` - input
    ///
    /// # Errors
    ///
    /// This function may return the following errors
    /// * [`TrainingError`]
    fn batch_inverse_scaling<'a>(&self, scale: U, input: &'a <IO as BatchDataType>::Type)
                                 -> Result<<IO as BatchDataType>::Type, EvaluateError>;
    /// batch scaling calculation in batch.
    ///
    /// # Arguments
    /// * `scale` - input scale
    /// * `input` - input
    ///
    /// # Errors
    ///
    /// This function may return the following errors
    /// * [`TrainingError`]
    fn batch_scaling<'a>(&self, scale: U, input: &'a <IO as BatchDataType>::Type)
                         -> Result<<IO as BatchDataType>::Type, EvaluateError>;
    /// Duplicate the input exactly as it is and return it
    ///
    /// # Arguments
    /// * `input` - input
    ///
    /// # Errors
    ///
    /// This function may return the following errors
    /// * [`TrainingError`]
    fn batch_identity<'a>(&self, input: &'a <IO as BatchDataType>::Type)
        -> Result<<IO as BatchDataType>::Type, EvaluateError>;
}
impl<U,IO,const N:usize> DeviceScale<U,IO,N> for DeviceCpu
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          IO: BatchDataType + Debug + Clone,
          for<'a> &'a IO: Mul<U,Output=IO> + Div<U,Output=IO>,
          <IO as BatchDataType>::Type: BatchSize + Debug + Clone,
          for<'a> &'a <IO as BatchDataType>::Type: Mul<U,Output=<IO as BatchDataType>::Type> +
                                                   Div<U,Output=<IO as BatchDataType>::Type> {
    fn inverse_scaling<'a>(&self, scale: U, input: &'a IO) -> Result<IO, EvaluateError> {
        Ok(input / scale)
    }

    fn scaling<'a>(&self, scale: U, input: &'a IO) -> Result<IO, EvaluateError> {
        Ok(input * scale)
    }

    fn identity<'a>(&self, input: &'a IO) -> Result<IO, EvaluateError> {
        Ok(input.clone())
    }

    fn batch_inverse_scaling<'a>(&self, scale: U, input: &'a <IO as BatchDataType>::Type)
        -> Result<<IO as BatchDataType>::Type, EvaluateError> {
        Ok(input / scale)
    }

    fn batch_scaling<'a>(&self, scale: U, input: &'a <IO as BatchDataType>::Type)
        -> Result<<IO as BatchDataType>::Type, EvaluateError> {
        Ok(input * scale)
    }

    fn batch_identity<'a>(&self, input: &'a <IO as BatchDataType>::Type)
        -> Result<<IO as BatchDataType>::Type, EvaluateError> {
        Ok(input.clone())
    }
}
impl<U,IO,BE,const N:usize> DeviceScale<U,IO,N> for DeviceSimd<BE>
where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
      IO: BatchDataType + Debug + Clone,
      BE: Backend,
      for<'a> &'a IO: Mul<U,Output=IO> + Div<U,Output=IO>,
      <IO as BatchDataType>::Type: BatchSize + Debug + Clone,
      for<'a> &'a <IO as BatchDataType>::Type: Mul<U,Output=<IO as BatchDataType>::Type> +
      Div<U,Output=<IO as BatchDataType>::Type> {
    fn inverse_scaling<'a>(&self, scale: U, input: &'a IO) -> Result<IO, EvaluateError> {
        Ok(input / scale)
    }

    fn scaling<'a>(&self, scale: U, input: &'a IO) -> Result<IO, EvaluateError> {
        Ok(input * scale)
    }

    fn identity<'a>(&self, input: &'a IO) -> Result<IO, EvaluateError> {
        Ok(input.clone())
    }

    fn batch_inverse_scaling<'a>(&self, scale: U, input: &'a <IO as BatchDataType>::Type)
                                 -> Result<<IO as BatchDataType>::Type, EvaluateError> {
        Ok(input / scale)
    }

    fn batch_scaling<'a>(&self, scale: U, input: &'a <IO as BatchDataType>::Type)
                         -> Result<<IO as BatchDataType>::Type, EvaluateError> {
        Ok(input * scale)
    }

    fn batch_identity<'a>(&self, input: &'a <IO as BatchDataType>::Type)
                          -> Result<<IO as BatchDataType>::Type, EvaluateError> {
        Ok(input.clone())
    }
}
/// GPU scaling implementation: the elementwise multiply / divide runs on the ScaleMatrix and
/// InverseScaleMatrix kernels (one launch per call), while identity is a device-to-device clone.
#[cfg(feature = "cuda")]
impl<A,const N:usize> DeviceScale<f32,CudaTensor1dPtr<f32,A,N>,N> for DeviceGpu<A>
    where A: CudaAllocator + Clone + Debug + 'static,
          CudaTensor1dPtr<f32,A,N>: TryClone,
          CudaVec<f32,CudaTensor1dPtr<f32,A,N>,A>: TryClone,
          EvaluateError: From<<CudaTensor1dPtr<f32,A,N> as TryClone>::Error> + From<<CudaVec<f32,CudaTensor1dPtr<f32,A,N>,A> as TryClone>::Error> {
    fn inverse_scaling<'a>(&self, scale: f32, input: &'a CudaTensor1dPtr<f32,A,N>) -> Result<CudaTensor1dPtr<f32,A,N>, EvaluateError> {
        let mut args = InverseScaleMatrixArgs::<'_,f32,A,N>::new(input,CudaTensor1dPtr::new(self.get_allocator())?,scale);

        InverseScaleMatrix::<'_,f32,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn scaling<'a>(&self, scale: f32, input: &'a CudaTensor1dPtr<f32,A,N>) -> Result<CudaTensor1dPtr<f32,A,N>, EvaluateError> {
        let mut args = ScaleMatrixArgs::<'_,f32,A,N>::new(input,CudaTensor1dPtr::new(self.get_allocator())?,scale);

        ScaleMatrix::<'_,f32,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn identity<'a>(&self, input: &'a CudaTensor1dPtr<f32,A,N>) -> Result<CudaTensor1dPtr<f32,A,N>, EvaluateError> {
        Ok(input.try_clone()?)
    }

    fn batch_inverse_scaling<'a>(&self, scale: f32, input: &'a CudaVec<f32,CudaTensor1dPtr<f32,A,N>,A>)
                                 -> Result<CudaVec<f32,CudaTensor1dPtr<f32,A,N>,A>, EvaluateError> {
        let len = input.size() * N;

        let mut args = InverseScaleMatrixBatchArgs::<'_,f32,A,N>::new(input,CudaVec::new(input.size(),self.get_allocator())?,len,scale);

        InverseScaleMatrixBatch::<'_,f32,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn batch_scaling<'a>(&self, scale: f32, input: &'a CudaVec<f32,CudaTensor1dPtr<f32,A,N>,A>)
                         -> Result<CudaVec<f32,CudaTensor1dPtr<f32,A,N>,A>, EvaluateError> {
        let len = input.size() * N;

        let mut args = ScaleMatrixBatchArgs::<'_,f32,A,N>::new(input,CudaVec::new(input.size(),self.get_allocator())?,len,scale);

        ScaleMatrixBatch::<'_,f32,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn batch_identity<'a>(&self, input: &'a CudaVec<f32,CudaTensor1dPtr<f32,A,N>,A>)
                          -> Result<CudaVec<f32,CudaTensor1dPtr<f32,A,N>,A>, EvaluateError> {
        Ok(input.try_clone()?)
    }
}
/// GPU scaling implementation (double precision), see the f32 impl above.
#[cfg(feature = "cuda")]
impl<A,const N:usize> DeviceScale<f64,CudaTensor1dPtr<f64,A,N>,N> for DeviceGpu<A>
    where A: CudaAllocator + Clone + Debug + 'static,
          CudaTensor1dPtr<f64,A,N>: TryClone,
          CudaVec<f64,CudaTensor1dPtr<f64,A,N>,A>: TryClone,
          EvaluateError: From<<CudaTensor1dPtr<f64,A,N> as TryClone>::Error> + From<<CudaVec<f64,CudaTensor1dPtr<f64,A,N>,A> as TryClone>::Error> {
    fn inverse_scaling<'a>(&self, scale: f64, input: &'a CudaTensor1dPtr<f64,A,N>) -> Result<CudaTensor1dPtr<f64,A,N>, EvaluateError> {
        let mut args = InverseScaleMatrixArgs::<'_,f64,A,N>::new(input,CudaTensor1dPtr::new(self.get_allocator())?,scale);

        InverseScaleMatrix::<'_,f64,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn scaling<'a>(&self, scale: f64, input: &'a CudaTensor1dPtr<f64,A,N>) -> Result<CudaTensor1dPtr<f64,A,N>, EvaluateError> {
        let mut args = ScaleMatrixArgs::<'_,f64,A,N>::new(input,CudaTensor1dPtr::new(self.get_allocator())?,scale);

        ScaleMatrix::<'_,f64,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn identity<'a>(&self, input: &'a CudaTensor1dPtr<f64,A,N>) -> Result<CudaTensor1dPtr<f64,A,N>, EvaluateError> {
        Ok(input.try_clone()?)
    }

    fn batch_inverse_scaling<'a>(&self, scale: f64, input: &'a CudaVec<f64,CudaTensor1dPtr<f64,A,N>,A>)
                                 -> Result<CudaVec<f64,CudaTensor1dPtr<f64,A,N>,A>, EvaluateError> {
        let len = input.size() * N;

        let mut args = InverseScaleMatrixBatchArgs::<'_,f64,A,N>::new(input,CudaVec::new(input.size(),self.get_allocator())?,len,scale);

        InverseScaleMatrixBatch::<'_,f64,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn batch_scaling<'a>(&self, scale: f64, input: &'a CudaVec<f64,CudaTensor1dPtr<f64,A,N>,A>)
                         -> Result<CudaVec<f64,CudaTensor1dPtr<f64,A,N>,A>, EvaluateError> {
        let len = input.size() * N;

        let mut args = ScaleMatrixBatchArgs::<'_,f64,A,N>::new(input,CudaVec::new(input.size(),self.get_allocator())?,len,scale);

        ScaleMatrixBatch::<'_,f64,A,N>::new().launch(&mut args)?;

        Ok(args.output)
    }

    fn batch_identity<'a>(&self, input: &'a CudaVec<f64,CudaTensor1dPtr<f64,A,N>,A>)
                          -> Result<CudaVec<f64,CudaTensor1dPtr<f64,A,N>,A>, EvaluateError> {
        Ok(input.try_clone()?)
    }
}
