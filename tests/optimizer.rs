//! Type level verification for the Optimizer / OptimizerBuilder implementations.
//!
//! For each optimizer (SGD, MomentumSGD, Adagrad, RMSprop, Adam, AdamW) and each device
//! (DeviceCpu, DeviceSimd, DeviceGpu) this module checks, at compile time only:
//! * the optimizer can be instantiated through its matching OptimizerBuilder
//!   (`OptimizerBuilder::Output` equals the expected concrete optimizer type),
//! * the instantiated optimizer implements `Optimizer`,
//! * the instantiated optimizer implements `OptimizerState` (except SGD which is stateless),
//! * the instantiated optimizer implements `Persistence` for both persistence flavors:
//!   `TextFilePersistence`(Specialized) and a `LinearPersistence` implementor type(BinFilePersistence, Linear).
//!
//! No device instance is created and `update()` is never called.

use std::fmt::Debug;

use simdoperator::backend::autoselect::AutoSelect;

use nncombinator::device::{Device, DeviceCpu, DeviceSimd};
#[cfg(feature = "cuda")]
use nncombinator::device::DeviceGpu;
use nncombinator::optimizer::{
    Adagrad, AdagradBuilder, Adam, AdamBuilder, AdamW, AdamWBuilder, CpuOptimizer, MomentumSGD,
    MomentumSGDBuilder, Optimizer, OptimizerBuilder, OptimizerKernel, OptimizerState, RMSprop,
    RMSpropBuilder, SGD, SGDBuilder,
};
#[cfg(feature = "cuda")]
use nncombinator::optimizer::CudaOptimizer;
use nncombinator::persistence::{BinFilePersistence, Linear, LinearPersistence, Persistence, Specialized, TextFilePersistence};
use nncombinator::scheduler::IdentityLR;

#[cfg(feature = "cuda")]
use nncombinator::cuda::allocator::{DeviceAlloc, MemoryPoolAllocator};

/// Assert that `B` is an optimizer builder for the device `D`, kernel kind `K`
/// and that it instantiates exactly the optimizer type `O`.
fn assert_builder<U,D,K,B,O>()
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          D: Device<U>,
          K: OptimizerKernel,
          B: OptimizerBuilder<U,D,K,Output=O> {}

/// Assert that `O` implements the `Optimizer` trait for the device `D` and kernel kind `K`.
fn assert_optimizer<U,D,K,O>()
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          D: Device<U>,
          K: OptimizerKernel,
          O: Optimizer<U,D,K> {}

/// Assert that `O` carries optimizer state for the device `D`.
fn assert_optimizer_state<U,D,O>()
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          D: Device<U>,
          O: OptimizerState<U,D> {}

/// Assert that `O` can be persisted to / loaded from a text file.
fn assert_text_file_persistence<O>()
    where O: Persistence<TextFilePersistence,Specialized> {}

/// Assert that `O` can be persisted through any linear (binary) persistence type `T`.
fn assert_linear_persistence<U,T,O>()
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          T: LinearPersistence<U>,
          O: Persistence<T,Linear> {}

/// Check builder instantiation, Optimizer / TextFilePersistence / LinearPersistence implementations.
macro_rules! assert_optimizer_package {
    ($u:ty,$d:ty,$k:ty,$builder:ty,$optimizer:ty) => {{
        assert_builder::<$u,$d,$k,$builder,$optimizer>();
        assert_optimizer::<$u,$d,$k,$optimizer>();
        assert_text_file_persistence::<$optimizer>();
        assert_linear_persistence::<$u,BinFilePersistence,$optimizer>();
    }};
}

/// Same as `assert_optimizer_package!` plus the `OptimizerState` check.
macro_rules! assert_stateful_optimizer_package {
    ($u:ty,$d:ty,$k:ty,$builder:ty,$optimizer:ty) => {{
        assert_optimizer_package!($u,$d,$k,$builder,$optimizer);
        assert_optimizer_state::<$u,$d,$optimizer>();
    }};
}

#[test]
fn test_optimizer_impls_for_device_cpu() {
    // SGD has no internal state, so OptimizerState is not checked for it.
    assert_optimizer_package!(f32,DeviceCpu,CpuOptimizer,SGDBuilder<f32,DeviceCpu,IdentityLR>,SGD<f32,DeviceCpu,IdentityLR>);
    assert_stateful_optimizer_package!(f32,DeviceCpu,CpuOptimizer,MomentumSGDBuilder<f32,DeviceCpu,IdentityLR>,MomentumSGD<f32,DeviceCpu,IdentityLR>);
    assert_stateful_optimizer_package!(f32,DeviceCpu,CpuOptimizer,AdagradBuilder<f32,DeviceCpu,IdentityLR>,Adagrad<f32,DeviceCpu,IdentityLR>);
    assert_stateful_optimizer_package!(f32,DeviceCpu,CpuOptimizer,RMSpropBuilder<f32,DeviceCpu,IdentityLR>,RMSprop<f32,DeviceCpu,IdentityLR>);
    assert_stateful_optimizer_package!(f32,DeviceCpu,CpuOptimizer,AdamBuilder<f32,DeviceCpu,IdentityLR>,Adam<f32,DeviceCpu,IdentityLR>);
    assert_stateful_optimizer_package!(f32,DeviceCpu,CpuOptimizer,AdamWBuilder<f32,DeviceCpu,IdentityLR>,AdamW<f32,DeviceCpu,IdentityLR>);
}

#[test]
fn test_optimizer_impls_for_device_simd() {
    // SGD has no internal state, so OptimizerState is not checked for it.
    assert_optimizer_package!(f32,DeviceSimd<AutoSelect>,CpuOptimizer,SGDBuilder<f32,DeviceSimd<AutoSelect>,IdentityLR>,SGD<f32,DeviceSimd<AutoSelect>,IdentityLR>);
    assert_stateful_optimizer_package!(f32,DeviceSimd<AutoSelect>,CpuOptimizer,MomentumSGDBuilder<f32,DeviceSimd<AutoSelect>,IdentityLR>,MomentumSGD<f32,DeviceSimd<AutoSelect>,IdentityLR>);
    assert_stateful_optimizer_package!(f32,DeviceSimd<AutoSelect>,CpuOptimizer,AdagradBuilder<f32,DeviceSimd<AutoSelect>,IdentityLR>,Adagrad<f32,DeviceSimd<AutoSelect>,IdentityLR>);
    assert_stateful_optimizer_package!(f32,DeviceSimd<AutoSelect>,CpuOptimizer,RMSpropBuilder<f32,DeviceSimd<AutoSelect>,IdentityLR>,RMSprop<f32,DeviceSimd<AutoSelect>,IdentityLR>);
    assert_stateful_optimizer_package!(f32,DeviceSimd<AutoSelect>,CpuOptimizer,AdamBuilder<f32,DeviceSimd<AutoSelect>,IdentityLR>,Adam<f32,DeviceSimd<AutoSelect>,IdentityLR>);
    assert_stateful_optimizer_package!(f32,DeviceSimd<AutoSelect>,CpuOptimizer,AdamWBuilder<f32,DeviceSimd<AutoSelect>,IdentityLR>,AdamW<f32,DeviceSimd<AutoSelect>,IdentityLR>);
}

/// The checks are purely type level, so no CUDA device is touched at runtime;
/// only the `cuda` feature (which provides the impls) is required to compile them.
#[cfg(feature = "cuda")]
#[test]
fn test_optimizer_impls_for_device_gpu() {
    // SGD has no internal state, so OptimizerState is not checked for it.
    assert_optimizer_package!(f32,DeviceGpu<MemoryPoolAllocator<DeviceAlloc>>,CudaOptimizer,SGDBuilder<f32,DeviceGpu<MemoryPoolAllocator<DeviceAlloc>>,IdentityLR>,SGD<f32,DeviceGpu<MemoryPoolAllocator<DeviceAlloc>>,IdentityLR>);
    assert_stateful_optimizer_package!(f32,DeviceGpu<MemoryPoolAllocator<DeviceAlloc>>,CudaOptimizer,MomentumSGDBuilder<f32,DeviceGpu<MemoryPoolAllocator<DeviceAlloc>>,IdentityLR>,MomentumSGD<f32,DeviceGpu<MemoryPoolAllocator<DeviceAlloc>>,IdentityLR>);
    assert_stateful_optimizer_package!(f32,DeviceGpu<MemoryPoolAllocator<DeviceAlloc>>,CudaOptimizer,AdagradBuilder<f32,DeviceGpu<MemoryPoolAllocator<DeviceAlloc>>,IdentityLR>,Adagrad<f32,DeviceGpu<MemoryPoolAllocator<DeviceAlloc>>,IdentityLR>);
    assert_stateful_optimizer_package!(f32,DeviceGpu<MemoryPoolAllocator<DeviceAlloc>>,CudaOptimizer,RMSpropBuilder<f32,DeviceGpu<MemoryPoolAllocator<DeviceAlloc>>,IdentityLR>,RMSprop<f32,DeviceGpu<MemoryPoolAllocator<DeviceAlloc>>,IdentityLR>);
    assert_stateful_optimizer_package!(f32,DeviceGpu<MemoryPoolAllocator<DeviceAlloc>>,CudaOptimizer,AdamBuilder<f32,DeviceGpu<MemoryPoolAllocator<DeviceAlloc>>,IdentityLR>,Adam<f32,DeviceGpu<MemoryPoolAllocator<DeviceAlloc>>,IdentityLR>);
    assert_stateful_optimizer_package!(f32,DeviceGpu<MemoryPoolAllocator<DeviceAlloc>>,CudaOptimizer,AdamWBuilder<f32,DeviceGpu<MemoryPoolAllocator<DeviceAlloc>>,IdentityLR>,AdamW<f32,DeviceGpu<MemoryPoolAllocator<DeviceAlloc>>,IdentityLR>);
}
