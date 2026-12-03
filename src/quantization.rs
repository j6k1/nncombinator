//! Quantization related functions

use crate::layer::InputTensorScalar;

/// A trait that represents the type to be quantized
pub trait Quantizable<S> {
    /// Quantized type
    type Quantized: InputTensorScalar<Scalar=S>;
}

#[cfg(feature = "cuda")]
mod cuda_quantizable {
    use super::Quantizable;
    use crate::cuda::{CudaTensor1dPtr, CudaTensor2dPtr};
    use crate::cuda::allocator::CudaAllocator;

    // The quantized type of a CUDA tensor keeps the same container and memory layout (row-major)
    // and only replaces the scalar type with the quantization target, mirroring the host-side
    // `Quantizable` implementations for Arr / Arr2.

    impl<A,const N:usize> Quantizable<i8> for CudaTensor1dPtr<f32,A,N>
        where A: CudaAllocator + 'static {
        type Quantized = CudaTensor1dPtr<i8,A,N>;
    }

    impl<A,const N:usize> Quantizable<i16> for CudaTensor1dPtr<f32,A,N>
        where A: CudaAllocator + 'static {
        type Quantized = CudaTensor1dPtr<i16,A,N>;
    }

    impl<A,const N1:usize,const N2:usize> Quantizable<i8> for CudaTensor2dPtr<f32,A,N1,N2>
        where A: CudaAllocator + 'static {
        type Quantized = CudaTensor2dPtr<i8,A,N1,N2>;
    }

    impl<A,const N1:usize,const N2:usize> Quantizable<i16> for CudaTensor2dPtr<f32,A,N1,N2>
        where A: CudaAllocator + 'static {
        type Quantized = CudaTensor2dPtr<i16,A,N1,N2>;
    }
}