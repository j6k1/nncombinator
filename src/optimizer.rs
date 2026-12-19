//! Definition and implementation of optimizers to be used during training

use std::marker::PhantomData;
use crate::device::{Device, DeviceCpu, DeviceSimd};
use crate::arr::ShieldSlice;
use crate::error::{ModelLoadError, OptimizerBuildError, PersistenceError, TrainingError};
use crate::scheduler::{Scheduler, IdentityLR};
use std::str::FromStr;
use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, Mul, Sub};
use num_traits::FromPrimitive;
use simdoperator::backend::common::Backend;
#[cfg(feature = "cuda")]
use crate::cuda::{CudaMutPtr, CudaPtr, kernel, Kernel, WriteMemory};
#[cfg(feature = "cuda")]
use crate::cuda::allocator::CudaAllocator;
#[cfg(feature = "cuda")]
use crate::cuda::kernel::optimizer::{AdagradArgs, AdamArgs, AdamWArgs, MomentumSGDArgs, RMSpropArgs, SGDArgs};
#[cfg(feature = "cuda")]
use crate::cuda::ReadMemory;
#[cfg(feature = "cuda")]
use crate::device::{DeviceGpu, DeviceAllocator};
use crate::ope::{One, Sqrt};
use crate::persistence::{Linear, LinearPersistence, Persistence, Specialized, TextFilePersistence, TextPersistence, TextRecord};

pub trait OptimizerKernel {}

pub enum CpuOptimizer {}
pub enum CudaOptimizer {}

impl OptimizerKernel for CpuOptimizer {}
impl OptimizerKernel for CudaOptimizer {}

/// OptimizerBuilder Definition
pub trait OptimizerBuilder<U,D,K>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          D: Device<U>,
          K: OptimizerKernel {
    type Output: Optimizer<U,D,K>;
    /// Create and return an optimizer
    /// # Arguments
    /// * `size` - Total number of weights to be optimized
    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError>;
}
/// Optimizer Definition
pub trait Optimizer<U,D,K>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          D: Device<U>,
          K: OptimizerKernel {
    type InternalType: ?Sized;
    type InternalUpdateType<'a>: ?Sized;
    /// Update Weights
    /// # Arguments
    /// * `e` - error
    /// * `w` - weight
    fn update<'a>(&mut self, e:&'a Self::InternalType, w:Self::InternalUpdateType<'a>) -> Result<(),TrainingError>;
    /// Learning Progress Notification
    /// # Arguments
    /// * `step` - step count
    fn on_step(&mut self, step: usize) -> Result<(),TrainingError>;
    /// Learning Progress Notification
    /// # Arguments
    /// * `frequently_step` - frequently step count
    fn on_frequently_step(&mut self, step: usize, frequently_step: usize) -> Result<(),TrainingError>;
}
/// Optimizer State Definition
pub trait OptimizerState<U,D>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          D: Device<U> {
    /// State type
    type Type;
}
/// SGD Implementation
pub struct SGD<U,D,SD>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          D: Device<U>,
          SD: Scheduler<U> {
    d:PhantomData<D>,
    #[allow(dead_code)]
    size: usize,
    /// Learning rate
    lr:U,
    /// Weight decay
    weight_decay:U,
    /// Learning rate scheduler
    scheduler: SD
}
impl<U,D> SGD<U,D,IdentityLR> where U: Default + Clone + Copy + Debug + Send + Sync + 'static, D: Device<U> {
    /// Create an instance of SGD
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    pub fn new(size: usize,lr:U) -> SGD<U,D,IdentityLR> {
        SGD {
            d:PhantomData::<D>,
            size:size,
            lr:lr,
            weight_decay:U::default(),
            scheduler: IdentityLR
        }
    }
}

impl<U,D,S> SGD<U,D,S> where U: Default + Clone + Copy + Debug + Send + Sync + 'static, D: Device<U>, S: Scheduler<U> {
    /// Create an instance of SGD
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    /// * `weight_decay` - Weight decay
    /// * `scheduler` - Learning rate scheduler
    pub fn with_params(size: usize,lr:U,weight_decay:U,scheduler: S) -> SGD<U,D,S> {
        SGD {
            d:PhantomData::<D>,
            size:size,
            lr:lr,
            weight_decay:weight_decay,
            scheduler
        }
    }
}
impl<U,D,SD> Optimizer<U,D,CpuOptimizer> for SGD<U,D,SD>
    where U: Default + Clone + Copy + Debug +
             Add<Output=U> + Sub<Output=U> + Mul<Output=U> + Send + Sync + 'static,
          D: Device<U>, SD: Scheduler<U> {
    type InternalType = [U];
    type InternalUpdateType<'a> = ShieldSlice<'a,U>;

    #[inline]
    fn update<'a>(&mut self, e: &'a [U], w: Self::InternalUpdateType<'a>) -> Result<(),TrainingError> {
        let mut w = w;
        let a = self.lr;
        let weight_decay = self.weight_decay;

        for (w,&e) in w.iter_mut().zip(e.iter()) {
            *w = *w - a * (e + weight_decay * *w);
        }

        Ok(())
    }

    fn on_step(&mut self, step: usize) -> Result<(),TrainingError> {
        self.lr = self.scheduler.schedule(self.lr, step)?;
        Ok(())
    }

    fn on_frequently_step(&mut self, step: usize, frequently_step: usize) -> Result<(), TrainingError> {
        self.lr = self.scheduler.schedule_frequently(self.lr, step, frequently_step)?;
        Ok(())
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> Optimizer<U,DeviceGpu<A>,CudaOptimizer> for SGD<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static,
          A: CudaAllocator + 'static,
          DeviceGpu<A>: Device<U>,
          for<'a> kernel::optimizer::SGD<'a,U,A>: Kernel<Args=SGDArgs<'a,U,A>>, SD: Scheduler<U> {
    type InternalType = CudaPtr<U,A>;
    type InternalUpdateType<'a> = CudaMutPtr<'a,U,A>;

    #[inline]
    fn update<'a>(&mut self, e: &'a CudaPtr<U,A>, w: CudaMutPtr<'a,U,A>) -> Result<(),TrainingError> {
        let mut w = w;
        let mut args = SGDArgs::new(&mut w,e,self.size,self.lr,self.weight_decay);

        let mut kernel = kernel::optimizer::SGD::<'_,U,A>::new();

        kernel.launch(&mut args)?;

        Ok(())
    }

    fn on_step(&mut self, step: usize) -> Result<(),TrainingError> {
        self.lr = self.scheduler.schedule(self.lr, step)?;
        Ok(())
    }


    fn on_frequently_step(&mut self, step: usize, frequently_step: usize) -> Result<(), TrainingError> {
        self.lr = self.scheduler.schedule_frequently(self.lr, step, frequently_step)?;
        Ok(())
    }
}
impl<U,D,S> Persistence<TextFilePersistence,Specialized> for SGD<U,D,S>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static + FromStr,
          D: Device<U>,
          S: Scheduler<U>,
          ModelLoadError: From<<U as FromStr>::Err> {
    fn load(&mut self, _: &mut TextFilePersistence) -> Result<(), ModelLoadError> {
        Ok(())
    }

    fn save(&mut self, _: &mut TextFilePersistence) -> Result<(), PersistenceError> {
        Ok(())
    }
}
impl<T,U,D,S> Persistence<T,Linear> for SGD<U,D,S>
    where T: LinearPersistence<U>,
          U: Default + Clone + Copy + Debug + Send + Sync + 'static + FromStr,
          D: Device<U>,
          S: Scheduler<U> {
    fn load(&mut self, _: &mut T) -> Result<(), ModelLoadError> {
        Ok(())
    }

    fn save(&mut self, _: &mut T) -> Result<(), PersistenceError> {
        Ok(())
    }
}
/// Implementation of a builder to generate SGD optimizers
pub struct SGDBuilder<U,D,SD>
    where U: Default + Clone + Copy + Debug + Send + Sync + FromPrimitive + 'static,
          D: Device<U>, SD: Scheduler<U> + Clone {
    d:PhantomData<D>,
    /// Learning rate
    lr:U,
    /// Weight decay
    weight_decay:U,
    /// Learning rate scheduler
    scheduler: SD
}
impl<U,D> SGDBuilder<U,D,IdentityLR>
    where U: Default + Clone + Copy + Debug + Send + Sync + FromPrimitive + 'static,
          D: Device<U> + Clone {
    /// Create an instance of SGDBuilder
    /// # Arguments
    /// * `device` - device
    pub fn new(_: &D) -> SGDBuilder<U, D, IdentityLR> {
        SGDBuilder {
            d: PhantomData::<D>,
            lr: U::from_f64(0.001).expect("Error in type conversion from f64."),
            weight_decay: U::default(),
            scheduler: IdentityLR
        }
    }
}
impl<U,D,SD> SGDBuilder<U,D,SD>
    where U: Default + Clone + Copy + Debug + Send + Sync + FromPrimitive + 'static,
          D: Device<U>, SD: Scheduler<U> + Clone {
    /// Replaces the value of field lr in SGDBuilder with the passed value and returns it.
    /// # Arguments
    /// * `lr` - Learning rate
    pub fn lr(self,lr:U) -> SGDBuilder<U,D,SD> {
        SGDBuilder {
            d:PhantomData::<D>,
            lr:lr,
            weight_decay:self.weight_decay,
            scheduler:self.scheduler
        }
    }

    /// Replaces the value of field weight_decay in SGDBuilder with the passed value and returns it.
    /// # Arguments
    /// * `weight_decay` - Weight Decay
    pub fn weight_decay(self,weight_decay:U) -> SGDBuilder<U,D,SD> {
        SGDBuilder {
            d:PhantomData::<D>,
            lr:self.lr,
            weight_decay:weight_decay,
            scheduler:self.scheduler
        }
    }


    /// Replaces the value of field scheduler in SGDBuilder with the passed value and returns it.
    /// # Arguments
    /// * `scheduler` - learning rate scheduler
    pub fn scheduler<S>(self, scheduler: S) -> SGDBuilder<U,D,S>
        where S: Scheduler<U> + Clone {
        SGDBuilder {
            d:PhantomData::<D>,
            lr:self.lr,
            weight_decay:self.weight_decay,
            scheduler
        }
    }
}
impl<U,SD> OptimizerBuilder<U,DeviceCpu,CpuOptimizer> for SGDBuilder<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + Send + Sync + FromPrimitive + 'static,
          DeviceCpu: Device<U>,
          SD: Scheduler<U> + Clone,
          SGD<U,DeviceCpu,SD>: Optimizer<U,DeviceCpu,CpuOptimizer> {
    type Output = SGD<U,DeviceCpu,SD>;

    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError> {
        Ok(SGD::with_params(size,self.lr,self.weight_decay,self.scheduler.clone()))
    }
}
#[cfg(feature = "cuda")]
impl<U,SD,A> OptimizerBuilder<U,DeviceGpu<A>,CudaOptimizer> for SGDBuilder<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + Send + Sync + FromPrimitive + 'static,
          A: CudaAllocator + 'static,
          DeviceGpu<A>: Device<U>,
          SD: Scheduler<U> + Clone,
          SGD<U,DeviceGpu<A>,SD>: Optimizer<U,DeviceGpu<A>,CudaOptimizer> {
    type Output = SGD<U,DeviceGpu<A>,SD>;

    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError> {
        Ok(SGD::with_params(size,self.lr,self.weight_decay,self.scheduler.clone()))
    }
}
impl<U,BE,SD> OptimizerBuilder<U,DeviceSimd<BE>,CpuOptimizer> for SGDBuilder<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + Send + Sync + FromPrimitive + 'static,
          BE: Backend + Clone,
          DeviceSimd<BE>: Device<U>,
          SD: Scheduler<U> + Clone,
          SGD<U,DeviceSimd<BE>,SD>: Optimizer<U,DeviceSimd<BE>,CpuOptimizer> {
    type Output = SGD<U,DeviceSimd<BE>,SD>;

    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError> {
        Ok(SGD::with_params(size,self.lr,self.weight_decay,self.scheduler.clone()))
    }
}
/// MomentumSGD Implementation
pub struct MomentumSGD<U,D,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          D: Device<U>,
          SD: Scheduler<U>,
          Self: OptimizerState<U,D> {
    d:PhantomData<D>,
    #[allow(dead_code)]
    size:usize,
    lr:U,
    mu:U,
    weight_decay:U,
    vt:<Self as OptimizerState<U,D>>::Type,
    scheduler: SD
}
impl<U> MomentumSGD<U,DeviceCpu,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive + Send + Sync + 'static
{
    /// Create an instance of MomentumSGD
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    pub fn new(_: &DeviceCpu, size: usize, lr: U) -> MomentumSGD<U, DeviceCpu, IdentityLR> {
        MomentumSGD {
            d: PhantomData::<DeviceCpu>,
            size: size,
            lr: lr,
            mu: U::from_f64(0.9).expect("Error in type conversion from f64."),
            weight_decay: U::default(),
            vt: vec![U::default(); size].into_boxed_slice(),
            scheduler: IdentityLR
        }
    }
}
impl<U,SD> MomentumSGD<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static, SD: Scheduler<U> + Clone {
    /// Create an instance of MomentumSGD with additional parameters other than the default values
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    /// * `mu` - mu
    /// * `weight_decay` - Weight decay
    ///
    /// note: See the mu and weight_decay sections of the MomentumSGD algorithm formula.
    pub fn with_params(_:&DeviceCpu,size:usize,lr:U,mu:U,weight_decay:U, scheduler: SD) -> MomentumSGD<U,DeviceCpu,SD> {
        MomentumSGD {
            d:PhantomData::<DeviceCpu>,
            size:size,
            lr:lr,
            mu:mu,
            weight_decay:weight_decay,
            vt:vec![U::default();size].into_boxed_slice(),
            scheduler
        }
    }
}
impl<U,BE> MomentumSGD<U,DeviceSimd<BE>,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive + Send + Sync + 'static,
          BE: Backend + Clone {
    /// Create an instance of MomentumSGD
    /// # Arguments
    /// * `device` - device
    /// * `size` - input size
    /// * `lr` - Learning rate
    pub fn new(_:&DeviceSimd<BE>, size: usize, lr: U) -> MomentumSGD<U, DeviceSimd<BE>, IdentityLR> {
        MomentumSGD {
            d: PhantomData::<DeviceSimd<BE>>,
            size: size,
            lr: lr,
            mu: U::from_f64(0.9).expect("Error in type conversion from f64."),
            weight_decay: U::default(),
            vt: vec![U::default();size].into_boxed_slice(),
            scheduler: IdentityLR
        }
    }
}
impl<U,BE,SD> MomentumSGD<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static, SD: Scheduler<U> + Clone,
          BE: Backend + Clone {
    /// Create an instance of MomentumSGD with additional parameters other than the default values
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    /// * `mu` - mu
    /// * `weight_decay` - Weight decay
    ///
    /// note: See the mu and weight_decay sections of the MomentumSGD algorithm formula.
    pub fn with_params(_:&DeviceSimd<BE>,size:usize,lr:U,mu:U,weight_decay:U, scheduler: SD) -> MomentumSGD<U,DeviceSimd<BE>,SD> {
        MomentumSGD {
            d:PhantomData::<DeviceSimd<BE>>,
            size:size,
            lr:lr,
            mu:mu,
            weight_decay:weight_decay,
            vt:vec![U::default();size].into_boxed_slice(),
            scheduler
        }
    }
}
impl<U,D,SD> Optimizer<U,D,CpuOptimizer> for MomentumSGD<U,D,SD>
    where U: Default + Clone + Copy + Debug +
             Add<Output=U> + Sub<Output=U> + Mul<Output=U> + FromPrimitive +
             Send + Sync + 'static, SD: Scheduler<U>,
          D: Device<U>,
          Self: OptimizerState<U,D,Type=Box<[U]>> {
    type InternalType = [U];
    type InternalUpdateType<'a> = ShieldSlice<'a,U>;

    #[inline]
    fn update<'a>(&mut self, e: &[U], w: Self::InternalUpdateType<'a>) -> Result<(),TrainingError> {
        let mut w = w;
        let a = self.lr;
        let mu = self.mu;

        let weight_decay = self.weight_decay;

        for ((w,&e),vt) in w.iter_mut().zip(e.iter()).zip(self.vt.iter_mut()) {
            *vt = mu * *vt - a * (e + weight_decay * *w);
            *w = *w + *vt;
        }

        Ok(())
    }

    fn on_step(&mut self, step: usize) -> Result<(),TrainingError> {
        self.lr = self.scheduler.schedule(self.lr, step)?;
        Ok(())
    }


    fn on_frequently_step(&mut self, step: usize, frequently_step: usize) -> Result<(), TrainingError> {
        self.lr = self.scheduler.schedule_frequently(self.lr, step, frequently_step)?;
        Ok(())
    }
}
#[cfg(feature = "cuda")]
impl<U,A> MomentumSGD<U,DeviceGpu<A>,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          A: CudaAllocator + 'static,
          TextRecord: From<U>,
          DeviceGpu<A>: Device<U>,
          CudaPtr<U,A>: WriteMemory<U> {
    /// Create an instance of MomentumSGD
    /// # Arguments
    /// * `device` - device
    /// * `size` - input size
    /// * `lr` - Learning rate
    pub fn new(device: &DeviceGpu<A>, size: usize, lr: U)
               -> Result<MomentumSGD<U, DeviceGpu<A>, IdentityLR>, OptimizerBuildError> {
        Ok(MomentumSGD {
            d: PhantomData::<DeviceGpu<A>>,
            size: size,
            lr: lr,
            mu: U::from_f64(0.9).expect("Error in type conversion from f64."),
            weight_decay: U::default(),
            vt: CudaPtr::with_initializer(size, device.get_allocator(), Default::default)?,
            scheduler: IdentityLR
        })
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> MomentumSGD<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          A: CudaAllocator + 'static,
          SD: Scheduler<U>,
          TextRecord: From<U>,
          DeviceGpu<A>: Device<U>,
          CudaPtr<U,A>: WriteMemory<U> {
    /// Create an instance of MomentumSGD with additional parameters other than the default values
    /// # Arguments
    /// * `device` - device
    /// * `size` - input size
    /// * `lr` - Learning rate
    /// * `mu` - mu
    /// * `weight_decay` - Weight decay
    ///
    /// note: See the mu and weight_decay sections of the MomentumSGD algorithm formula.
    pub fn with_params(device:&DeviceGpu<A>,size:usize,lr:U,mu:U,weight_decay:U, scheduler: SD)
        -> Result<MomentumSGD<U,DeviceGpu<A>,SD>,OptimizerBuildError> {
        Ok(MomentumSGD {
            d:PhantomData::<DeviceGpu<A>>,
            size:size,
            lr:lr,
            mu:mu,
            weight_decay:weight_decay,
            vt:CudaPtr::with_initializer(size, device.get_allocator(), Default::default)?,
            scheduler
        })
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> Optimizer<U,DeviceGpu<A>,CudaOptimizer> for MomentumSGD<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          A: CudaAllocator + 'static,
          SD: Scheduler<U>,
          TextRecord: From<U>,
          DeviceGpu<A>: Device<U>,
          CudaPtr<U,A>: WriteMemory<U>,
          for<'a> kernel::optimizer::MomentumSGD<'a,U,A>: Kernel<Args=MomentumSGDArgs<'a,U,A>> {
    type InternalType = CudaPtr<U,A>;
    type InternalUpdateType<'a> = CudaMutPtr<'a,U,A>;

    #[inline]
    fn update<'a>(&mut self, e: &CudaPtr<U,A>, w: CudaMutPtr<'a,U,A>) -> Result<(),TrainingError> {
        let mut w = w;
        let mut args = MomentumSGDArgs::new(&mut w,e,self.size,self.lr,self.mu,self.weight_decay,&mut self.vt);

        let mut kernel = kernel::optimizer::MomentumSGD::<'_,U,A>::new();

        kernel.launch(&mut args)?;

        Ok(())
    }

    fn on_step(&mut self, step: usize) -> Result<(),TrainingError> {
        self.lr = self.scheduler.schedule(self.lr, step)?;
        Ok(())
    }


    fn on_frequently_step(&mut self, step: usize, frequently_step: usize) -> Result<(), TrainingError> {
        self.lr = self.scheduler.schedule_frequently(self.lr, step, frequently_step)?;
        Ok(())
    }
}
impl<U,SD> OptimizerState<U,DeviceCpu> for MomentumSGD<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          DeviceCpu: Device<U> {
    type Type = Box<[U]>;
}
impl<U,BE,SD> OptimizerState<U,DeviceSimd<BE>> for MomentumSGD<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          BE: Backend + Clone,
          DeviceSimd<BE>: Device<U> {
    type Type = Box<[U]>;
}
#[cfg(feature = "cuda")]
impl<U,A,SD> OptimizerState<U,DeviceGpu<A>> for MomentumSGD<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          A: CudaAllocator + 'static,
          TextRecord: From<U>,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U> {
    type Type = CudaPtr<U,A>;
}
impl<U,SD> Persistence<TextFilePersistence,Specialized> for MomentumSGD<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static + FromStr,
          SD: Scheduler<U>,
          TextRecord: From<U>,
          ModelLoadError: From<<U as FromStr>::Err> {
    fn save(&mut self, persistence: &mut TextFilePersistence) -> Result<(), PersistenceError> {
        persistence.write_units_start();

        for &vt in self.vt.iter() {
            persistence.write(vt);
        }
        Ok(())
    }

    fn load(&mut self, persistence: &mut TextFilePersistence) -> Result<(), ModelLoadError> {
        for vt in self.vt.iter_mut() {
            *vt = persistence.read()?;
        }
        Ok(())
    }
}
impl<T,U,SD> Persistence<T,Linear> for MomentumSGD<U,DeviceCpu,SD>
    where T: LinearPersistence<U>,
          U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> {
    fn save(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        for &vt in self.vt.iter() {
            persistence.write(vt)?;
        }
        Ok(())
    }

    fn load(&mut self, persistence: &mut T) -> Result<(), ModelLoadError> {
        for vt in self.vt.iter_mut() {
            *vt = persistence.read()?;
        }
        Ok(())
    }
}
impl<U,BE,SD> Persistence<TextFilePersistence,Specialized> for MomentumSGD<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static + FromStr,
          SD: Scheduler<U>,
          BE: Backend + Clone,
          TextRecord: From<U>,
          ModelLoadError: From<<U as FromStr>::Err> {
    fn save(&mut self, persistence: &mut TextFilePersistence) -> Result<(), PersistenceError> {
        persistence.write_units_start();

        for &vt in self.vt.iter() {
            persistence.write(vt);
        }
        Ok(())
    }

    fn load(&mut self, persistence: &mut TextFilePersistence) -> Result<(), ModelLoadError> {
        for vt in self.vt.iter_mut() {
            *vt = persistence.read()?;
        }
        Ok(())
    }
}
impl<T,U,BE,SD> Persistence<T,Linear> for MomentumSGD<U,DeviceSimd<BE>,SD>
    where T: LinearPersistence<U>,
          U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          BE: Backend + Clone {
    fn save(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        for &vt in self.vt.iter() {
            persistence.write(vt)?;
        }
        Ok(())
    }

    fn load(&mut self, persistence: &mut T) -> Result<(), ModelLoadError> {
        for vt in self.vt.iter_mut() {
            *vt = persistence.read()?;
        }
        Ok(())
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> Persistence<TextFilePersistence,Specialized> for MomentumSGD<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static + FromStr,
          A: CudaAllocator + 'static,
          SD: Scheduler<U>,
          TextRecord: From<U>,
          DeviceGpu<A>: Device<U>,
          CudaPtr<U,A>: ReadMemory<U> + WriteMemory<U>,
          ModelLoadError: From<<U as FromStr>::Err> {
    fn save(&mut self, persistence: &mut TextFilePersistence) -> Result<(), PersistenceError> {
        persistence.write_units_start();

        for &vt in self.vt.read_to_vec()?.iter() {
            persistence.write(vt);
        }
        Ok(())
    }

    fn load(&mut self, persistence: &mut TextFilePersistence) -> Result<(), ModelLoadError> {
        let mut vt = vec![U::default();self.size];

        for vt in vt.iter_mut() {
            *vt = persistence.read()?;
        }

        self.vt.memcpy(vt.as_ptr(),self.size)?;

        Ok(())
    }
}
#[cfg(feature = "cuda")]
impl<T,U,A,SD> Persistence<T,Linear> for MomentumSGD<U,DeviceGpu<A>,SD>
    where T: LinearPersistence<U>,
          U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          A: CudaAllocator + 'static,
          SD: Scheduler<U>,
          TextRecord: From<U>,
          DeviceGpu<A>: Device<U>,
          CudaPtr<U,A>: ReadMemory<U> + WriteMemory<U> {
    fn save(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        for &vt in self.vt.read_to_vec()?.iter() {
            persistence.write(vt)?;
        }
        Ok(())
    }

    fn load(&mut self, persistence: &mut T) -> Result<(), ModelLoadError> {
        let mut vt = vec![U::default();self.size];

        for vt in vt.iter_mut() {
            *vt = persistence.read()?;
        }

        self.vt.memcpy(vt.as_ptr(),self.size)?;

        Ok(())
    }
}
/// Implementation of a builder to generate MomentumSGD optimizers
pub struct MomentumSGDBuilder<U,D,SD> where U: Default + Clone + Copy + Debug + Send + Sync + 'static, D: Device<U>, SD: Scheduler<U> + Clone {
    device:D,
    lr:U,
    mu:U,
    weight_decay:U,
    scheduler: SD
}
impl<U,D> MomentumSGDBuilder<U,D,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static, D: Device<U> + Clone {
    /// Create an instance of MomentumSGDBuilder
    /// # Arguments
    /// * `device` - device
    pub fn new(device: &D) -> MomentumSGDBuilder<U, D, IdentityLR> {
        MomentumSGDBuilder {
            device: device.clone(),
            lr: U::from_f64(0.001).expect("Error in type conversion from f64."),
            mu: U::from_f64(0.9).expect("Error in type conversion from f64."),
            weight_decay: U::default(),
            scheduler: IdentityLR
        }
    }
}
impl<U,D,SD> MomentumSGDBuilder<U,D,SD> where U: Default + Clone + Copy + Debug + Send + Sync + 'static, D: Device<U> + Clone, SD: Scheduler<U> + Clone {
    /// Replaces the value of field lr in MomentumSGDBuilder with the passed value and returns it.
    /// # Arguments
    /// * `lr` - Learning rate
    pub fn lr(self,lr:U) -> MomentumSGDBuilder<U,D,SD> {
        MomentumSGDBuilder {
            device:self.device,
            lr:lr,
            mu:self.mu,
            weight_decay:self.weight_decay,
            scheduler:self.scheduler
        }
    }

    /// Replaces the value of field weight_decay in MomentumSGDBuilder with the passed value and returns it.
    /// # Arguments
    /// * `weight_decay` - Learning rate
    pub fn weight_decay(self,weight_decay:U) -> MomentumSGDBuilder<U,D,SD> {
        MomentumSGDBuilder {
            device:self.device,
            lr:self.lr,
            mu:self.mu,
            weight_decay:weight_decay,
            scheduler:self.scheduler
        }
    }

    /// Replaces the value of field mu in MomentumSGDBuilder with the passed value and returns it.
    /// # Arguments
    /// * `mu` - momentum
    pub fn mu(self,mu:U) -> MomentumSGDBuilder<U,D,SD> {
        MomentumSGDBuilder {
            device:self.device,
            lr:self.lr,
            mu:mu,
            weight_decay:self.weight_decay,
            scheduler:self.scheduler
        }
    }

    /// Replaces the value of field scheduler in MomentumSGDBuilder with the passed value and returns it.
    /// # Arguments
    /// * `scheduler` - learning rate scheduler
    pub fn scheduler<S>(self,scheduler:S) -> MomentumSGDBuilder<U,D,S> where S: Scheduler<U> + Clone {
        MomentumSGDBuilder {
            device:self.device,
            lr:self.lr,
            mu:self.mu,
            weight_decay:self.weight_decay,
            scheduler
        }
    }
}
impl<U,SD> OptimizerBuilder<U,DeviceCpu,CpuOptimizer> for MomentumSGDBuilder<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static, SD: Scheduler<U> + Clone,
          MomentumSGD<U,DeviceCpu,SD>: Optimizer<U,DeviceCpu,CpuOptimizer> {
    type Output = MomentumSGD<U,DeviceCpu,SD>;

    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError> {
        Ok(MomentumSGD::<U,DeviceCpu,SD>::with_params(&self.device,size,self.lr,self.mu,self.weight_decay,self.scheduler.clone()))
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> OptimizerBuilder<U,DeviceGpu<A>,CudaOptimizer> for MomentumSGDBuilder<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> + Clone,
          A: CudaAllocator + 'static,
          TextRecord: From<U>,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U>,
          MomentumSGD<U,DeviceGpu<A>,SD>: Optimizer<U,DeviceGpu<A>,CudaOptimizer> {
    type Output = MomentumSGD<U,DeviceGpu<A>,SD>;

    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError> {
        MomentumSGD::<U,DeviceGpu<A>,SD>::with_params(&self.device,size,self.lr,self.mu,self.weight_decay,self.scheduler.clone())
    }
}
impl<U,BE,SD> OptimizerBuilder<U,DeviceSimd<BE>,CpuOptimizer> for MomentumSGDBuilder<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static, SD: Scheduler<U> + Clone,
          BE: Backend + Clone,
          DeviceSimd<BE>: Device<U>,
          MomentumSGD<U,DeviceSimd<BE>,SD>: Optimizer<U,DeviceSimd<BE>,CpuOptimizer> {
    type Output = MomentumSGD<U,DeviceSimd<BE>,SD>;

    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError> {
        Ok(MomentumSGD::<U,DeviceSimd<BE>,SD>::with_params(&self.device,size,self.lr,self.mu,self.weight_decay,self.scheduler.clone()))
    }
}
/// Adagrad Implementation
pub struct Adagrad<U,D,SD>
    where U: Default + Clone + Copy + Debug + Send + Sync + 'static, D: Device<U>, SD: Scheduler<U>,
          Self: OptimizerState<U,D> {
    d:PhantomData<D>,
    #[allow(dead_code)]
    size:usize,
    lr:U,
    gt:<Self as OptimizerState<U,D>>::Type,
    weight_decay:U,
    eps:U,
    scheduler: SD
}
impl<U> Adagrad<U,DeviceCpu,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static {
    /// Create an instance of Adagrad
    /// # Arguments
    /// * `device` - device
    /// * `size` - input size
    pub fn new(device:&DeviceCpu,size:usize) -> Adagrad<U,DeviceCpu,IdentityLR> {
        Adagrad::<U,DeviceCpu,IdentityLR>::with_params(
            device,size,
            U::from_f64(0.01).expect("Error in type conversion from f64."),
            U::default(),
            IdentityLR
        )
    }
}
impl<U,SD> Adagrad<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> + Clone {
    /// Create an instance of Adagrad with additional parameters other than the default values
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    pub fn with_params(_:&DeviceCpu,size:usize,lr:U,weight_decay:U, scheduler: SD) -> Adagrad<U,DeviceCpu,SD> {
        Adagrad {
            d:PhantomData::<DeviceCpu>,
            size:size,
            lr:lr,
            gt:vec![U::default();size].into_boxed_slice(),
            weight_decay: weight_decay,
            eps:U::from_f64(1e-10f64).expect("Error in type conversion from f64."),
            scheduler
        }
    }
}
impl<U,BE> Adagrad<U,DeviceSimd<BE>,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          BE: Backend + Clone {
    /// Create an instance of Adagrad
    /// # Arguments
    /// * `device` - device
    /// * `size` - input size
    pub fn new(device:&DeviceSimd<BE>,size:usize) -> Adagrad<U,DeviceSimd<BE>,IdentityLR> {
        Adagrad::<U,DeviceSimd<BE>,IdentityLR>::with_params(
            device,size,
            U::from_f64(0.01).expect("Error in type conversion from f64."),
            U::default(),
            IdentityLR
        )
    }
}
impl<U,BE,SD> Adagrad<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> + Clone,
          BE: Backend + Clone {
    /// Create an instance of Adagrad with additional parameters other than the default values
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    pub fn with_params(_:&DeviceSimd<BE>,size:usize,lr:U,weight_decay:U, scheduler: SD) -> Adagrad<U,DeviceSimd<BE>,SD> {
        Adagrad {
            d:PhantomData::<DeviceSimd<BE>>,
            size:size,
            lr:lr,
            gt:vec![U::default();size].into_boxed_slice(),
            weight_decay: weight_decay,
            eps:U::from_f64(1e-10f64).expect("Error in type conversion from f64."),
            scheduler
        }
    }
}
impl<U,D,SD> Optimizer<U,D,CpuOptimizer> for Adagrad<U,D,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Add<Output=U> + Sub<Output=U> + Mul<Output=U> + Div<Output=U> + AddAssign + Sqrt +
             Send + Sync + 'static, SD: Scheduler<U>,
          D: Device<U>,
          Self: OptimizerState<U,D,Type=Box<[U]>> {
    type InternalType = [U];
    type InternalUpdateType<'a> = ShieldSlice<'a,U>;

    #[inline]
    fn update<'a>(&mut self, e: &[U], w: Self::InternalUpdateType<'a>) -> Result<(),TrainingError> {
        let mut w = w;
        let a = self.lr;
        let weight_decay = self.weight_decay;

        for ((w,&e),gt) in w.iter_mut().zip(e.iter()).zip(self.gt.iter_mut()) {
            let e = e + weight_decay * *w;

            *gt += e * e;
            *w = *w - a * (e / (gt.sqrt() + self.eps));
        }

        Ok(())
    }

    fn on_step(&mut self, step: usize) -> Result<(),TrainingError> {
        self.lr = self.scheduler.schedule(self.lr, step)?;
        Ok(())
    }


    fn on_frequently_step(&mut self, step: usize, frequently_step: usize) -> Result<(), TrainingError> {
        self.lr = self.scheduler.schedule_frequently(self.lr, step, frequently_step)?;
        Ok(())
    }
}
#[cfg(feature = "cuda")]
impl<U,A> Adagrad<U,DeviceGpu<A>,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          A: CudaAllocator + 'static,
          TextRecord: From<U>,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U> {
    /// Create an instance of Adagrad
    /// # Arguments
    /// * `device` - device
    /// * `size` - input size
    pub fn new(device:&DeviceGpu<A>,size:usize) -> Result<Adagrad<U,DeviceGpu<A>,IdentityLR>,OptimizerBuildError> {
        Adagrad::<U,DeviceGpu<A>,IdentityLR>::with_params(
            device,size,
            U::from_f64(0.01).expect("Error in type conversion from f64."),
            U::default(),
            IdentityLR
        )
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> Adagrad<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          A: CudaAllocator + 'static,
          SD: Scheduler<U>,
          TextRecord: From<U>,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U> {
    /// Create an instance of Adagrad with additional parameters other than the default values
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    pub fn with_params(device:&DeviceGpu<A>,size:usize,lr:U,weight_decay:U, scheduler: SD) -> Result<Adagrad<U,DeviceGpu<A>,SD>,OptimizerBuildError> {
        Ok(Adagrad {
            d:PhantomData::<DeviceGpu<A>>,
            size:size,
            lr:lr,
            gt:CudaPtr::with_initializer(size, device.get_allocator(), Default::default)?,
            weight_decay:weight_decay,
            eps:U::from_f64(1e-10f64).expect("Error in type conversion from f64."),
            scheduler
        })
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> Optimizer<U,DeviceGpu<A>,CudaOptimizer> for Adagrad<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          A: CudaAllocator + 'static,
          SD: Scheduler<U>,
          TextRecord: From<U>,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U>,
          for<'a> kernel::optimizer::Adagrad<'a,U,A>: Kernel<Args=AdagradArgs<'a,U,A>> {
    type InternalType = CudaPtr<U,A>;
    type InternalUpdateType<'a> = CudaMutPtr<'a,U,A>;

    #[inline]
    fn update<'a>(&mut self, e: &'a CudaPtr<U,A>, w: CudaMutPtr<'a,U,A>) -> Result<(),TrainingError> {
        let mut w = w;
        let mut args = AdagradArgs::new(&mut w,e,self.size,self.lr,self.weight_decay,self.eps,&mut self.gt);

        let mut kernel = kernel::optimizer::Adagrad::<'_,U,A>::new();

        kernel.launch(&mut args)?;

        Ok(())
    }

    fn on_step(&mut self, step: usize) -> Result<(),TrainingError> {
        self.lr = self.scheduler.schedule(self.lr, step)?;
        Ok(())
    }


    fn on_frequently_step(&mut self, step: usize, frequently_step: usize) -> Result<(), TrainingError> {
        self.lr = self.scheduler.schedule_frequently(self.lr, step, frequently_step)?;
        Ok(())
    }
}
impl<U,SD> OptimizerState<U,DeviceCpu> for Adagrad<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          DeviceCpu: Device<U> {
    type Type = Box<[U]>;
}
impl<U,BE,SD> OptimizerState<U,DeviceSimd<BE>> for Adagrad<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          BE: Backend + Clone,
          DeviceSimd<BE>: Device<U> {
    type Type = Box<[U]>;
}
#[cfg(feature = "cuda")]
impl<U,A,SD> OptimizerState<U,DeviceGpu<A>> for Adagrad<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          A: CudaAllocator + 'static,
          TextRecord: From<U>,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U> {
    type Type = CudaPtr<U,A>;
}
impl<U,SD> Persistence<TextFilePersistence,Specialized> for Adagrad<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static + FromStr,
          SD: Scheduler<U>,
          TextRecord: From<U>,
          ModelLoadError: From<<U as FromStr>::Err> {
    fn save(&mut self, persistence: &mut TextFilePersistence) -> Result<(), PersistenceError> {
        persistence.write_units_start();

        for &gt in self.gt.iter() {
            persistence.write(gt);
        }
        Ok(())
    }

    fn load(&mut self, persistence: &mut TextFilePersistence) -> Result<(), ModelLoadError> {
        for gt in self.gt.iter_mut() {
            *gt = persistence.read()?;
        }
        Ok(())
    }
}
impl<T,U,SD> Persistence<T,Linear> for Adagrad<U,DeviceCpu,SD>
    where T: LinearPersistence<U>,
          U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> {
    fn save(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        for &gt in self.gt.iter() {
            persistence.write(gt)?;
        }
        Ok(())
    }

    fn load(&mut self, persistence: &mut T) -> Result<(), ModelLoadError> {
        for gt in self.gt.iter_mut() {
            *gt = persistence.read()?;
        }
        Ok(())
    }
}
impl<U,BE,SD> Persistence<TextFilePersistence,Specialized> for Adagrad<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static + FromStr,
          SD: Scheduler<U>,
          BE: Backend + Clone,
          TextRecord: From<U>,
          ModelLoadError: From<<U as FromStr>::Err> {
    fn save(&mut self, persistence: &mut TextFilePersistence) -> Result<(), PersistenceError> {
        persistence.write_units_start();

        for &gt in self.gt.iter() {
            persistence.write(gt);
        }
        Ok(())
    }

    fn load(&mut self, persistence: &mut TextFilePersistence) -> Result<(), ModelLoadError> {
        for gt in self.gt.iter_mut() {
            *gt = persistence.read()?;
        }
        Ok(())
    }
}
impl<T,U,BE,SD> Persistence<T,Linear> for Adagrad<U,DeviceSimd<BE>,SD>
    where T: LinearPersistence<U>,
          U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          BE: Backend + Clone {
    fn save(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        for &gt in self.gt.iter() {
            persistence.write(gt)?;
        }
        Ok(())
    }

    fn load(&mut self, persistence: &mut T) -> Result<(), ModelLoadError> {
        for gt in self.gt.iter_mut() {
            *gt = persistence.read()?;
        }
        Ok(())
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> Persistence<TextFilePersistence,Specialized> for Adagrad<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static + FromStr,
          A: CudaAllocator + 'static,
          SD: Scheduler<U>,
          TextRecord: From<U>,
          DeviceGpu<A>: Device<U>,
          CudaPtr<U,A>: ReadMemory<U> + WriteMemory<U>,
          ModelLoadError: From<<U as FromStr>::Err> {
    fn save(&mut self, persistence: &mut TextFilePersistence) -> Result<(), PersistenceError> {
        persistence.write_units_start();

        for &gt in self.gt.read_to_vec()?.iter() {
            persistence.write(gt);
        }
        Ok(())
    }

    fn load(&mut self, persistence: &mut TextFilePersistence) -> Result<(), ModelLoadError> {
        let mut gt = vec![U::default();self.size];

        for gt in gt.iter_mut() {
            *gt = persistence.read()?;
        }

        self.gt.memcpy(gt.as_ptr(),self.size)?;

        Ok(())
    }
}
#[cfg(feature = "cuda")]
impl<T,U,A,SD> Persistence<T,Linear> for Adagrad<U,DeviceGpu<A>,SD>
    where T: LinearPersistence<U>,
          U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          A: CudaAllocator + 'static,
          SD: Scheduler<U>,
          TextRecord: From<U>,
          DeviceGpu<A>: Device<U>,
          CudaPtr<U,A>: ReadMemory<U> + WriteMemory<U> {
    fn save(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        for &gt in self.gt.read_to_vec()?.iter() {
            persistence.write(gt)?;
        }
        Ok(())
    }

    fn load(&mut self, persistence: &mut T) -> Result<(), ModelLoadError> {
        let mut gt = vec![U::default();self.size];

        for gt in gt.iter_mut() {
            *gt = persistence.read()?;
        }

        self.gt.memcpy(gt.as_ptr(),self.size)?;

        Ok(())
    }
}
/// Implementation of a builder to generate Adagrad optimizers
pub struct AdagradBuilder<U,D,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static, D: Device<U>, SD: Scheduler<U> + Clone {
    lr:U,
    weight_decay:U,
    device:D,
    scheduler: SD
}
impl<U,D> AdagradBuilder<U,D,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          D: Device<U> {
    /// Create an instance of AdagradBuilder
    /// # Arguments
    /// * `device` - device
    pub fn new(device:&D) -> AdagradBuilder<U,D,IdentityLR> {
        AdagradBuilder {
            lr:U::from_f64(0.01).expect("Error in type conversion from f64."),
            weight_decay:U::default(),
            device:device.clone(),
            scheduler: IdentityLR
        }
    }
}
impl<U,D,SD> AdagradBuilder<U,D,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          D: Device<U>,
          SD: Scheduler<U> + Clone {
    /// Replaces the value of field lr in AdagradBuilder with the passed value and returns it.
    /// # Arguments
    /// * `lr` - Learning rate
    pub fn lr(self,lr:U) -> AdagradBuilder<U,D,SD> {
        AdagradBuilder {
            lr:lr,
            weight_decay:self.weight_decay,
            device:self.device,
            scheduler:self.scheduler
        }
    }

    /// Replaces the value of field weight_decay in AdagradBuilder with the passed value and returns it.
    /// # Arguments
    /// * `weight_decay` - Learning rate
    pub fn weight_decay(self,weight_decay:U) -> AdagradBuilder<U,D,SD> {
        AdagradBuilder {
            lr:self.lr,
            weight_decay:weight_decay,
            device:self.device,
            scheduler:self.scheduler
        }
    }


    /// Replaces the value of field scheduler in AdagradBuilder with the passed value and returns it.
    /// # Arguments
    /// * `scheduler` - learning rate scheduler
    pub fn scheduler<S>(self, scheduler: S) -> AdagradBuilder<U,D,S>
        where S: Scheduler<U> + Clone {
        AdagradBuilder {
            lr:self.lr,
            weight_decay:self.weight_decay,
            device:self.device,
            scheduler
        }
    }
}
impl<U,SD> OptimizerBuilder<U,DeviceCpu,CpuOptimizer> for AdagradBuilder<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static, SD: Scheduler<U> + Clone,
          Adagrad<U,DeviceCpu,SD>: Optimizer<U,DeviceCpu,CpuOptimizer> {
    type Output = Adagrad<U,DeviceCpu,SD>;

    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError> {
        Ok(Adagrad::<_,DeviceCpu,SD>::with_params(&self.device,size,self.lr,self.weight_decay,self.scheduler.clone()))
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> OptimizerBuilder<U,DeviceGpu<A>,CudaOptimizer> for AdagradBuilder<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> + Clone,
          A: CudaAllocator + 'static,
          TextRecord: From<U>,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U>,
          Adagrad<U,DeviceGpu<A>,SD>: Optimizer<U,DeviceGpu<A>,CudaOptimizer> {
    type Output = Adagrad<U,DeviceGpu<A>,SD>;

    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError> {
        Adagrad::<_,DeviceGpu<A>,SD>::with_params(&self.device,size,self.lr,self.weight_decay,self.scheduler.clone())
    }
}
impl<U,BE,SD> OptimizerBuilder<U,DeviceSimd<BE>,CpuOptimizer> for AdagradBuilder<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static, SD: Scheduler<U> + Clone,
          BE: Backend + Clone,
          DeviceSimd<BE>: Device<U>,
          Adagrad<U,DeviceSimd<BE>,SD>: Optimizer<U,DeviceSimd<BE>,CpuOptimizer> {
    type Output = Adagrad<U,DeviceSimd<BE>,SD>;

    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError> {
        Ok(Adagrad::<_,DeviceSimd<BE>,SD>::with_params(&self.device,size,self.lr,self.weight_decay,self.scheduler.clone()))
    }
}
/// RMSprop Implementation
pub struct RMSprop<U,D,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          D: Device<U>,
          SD: Scheduler<U>,
          Self: OptimizerState<U,D> {
    d:PhantomData<D>,
    #[allow(dead_code)]
    size:usize,
    lr:U,
    weight_decay:U,
    alpha:U,
    mu:U,
    gt:<Self as OptimizerState<U,D>>::Type,
    bt:<Self as OptimizerState<U,D>>::Type,
    eps:U,
    scheduler: SD
}
impl<U> RMSprop<U,DeviceCpu,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static {
    /// Create an instance of RMSprop
    /// # Arguments
    /// * `size` - input size
    pub fn new(device:&DeviceCpu,size:usize) -> RMSprop<U,DeviceCpu,IdentityLR> {
        Self::with_lr(device,size,U::from_f64(0.0001f64).expect("Error in type conversion from f64."))
    }

    /// Create an instance of RMSprop with Learning rate
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    pub fn with_lr(device:&DeviceCpu,size:usize,lr:U) -> RMSprop<U,DeviceCpu,IdentityLR> {
        RMSprop::<U,DeviceCpu,IdentityLR>::with_params(
            device,size,lr,
            U::default(),
            U::from_f64(0.9f64).expect("Error in type conversion from f64."),
            U::default(),
            IdentityLR,
        )
    }
}
impl<U,SD> RMSprop<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static, SD: Scheduler<U> + Clone {
    /// Create an instance of RMSprop with additional parameters other than the default values
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    /// * `alpha` - alpha
    /// * `mu` - momentum
    pub fn with_params(_:&DeviceCpu,size:usize,lr:U,weight_decay:U,alpha:U,mu:U, scheduler: SD) -> RMSprop<U,DeviceCpu,SD> {
        RMSprop {
            d:PhantomData::<DeviceCpu>,
            size:size,
            lr:lr,
            weight_decay:weight_decay,
            alpha:alpha,
            mu:mu,
            gt:vec![U::default();size].into_boxed_slice(),
            bt:vec![U::default();size].into_boxed_slice(),
            eps:U::from_f64(1e-8f64).expect("Error in type conversion from f64."),
            scheduler
        }
    }
}
impl<U,BE> RMSprop<U,DeviceSimd<BE>,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          BE: Backend + Clone {
    /// Create an instance of RMSprop
    /// # Arguments
    /// * `device` - device
    /// * `size` - input size
    pub fn new(device:&DeviceSimd<BE>,size:usize) -> RMSprop<U,DeviceSimd<BE>,IdentityLR> {
        Self::with_lr(device,size,U::from_f64(0.0001f64).expect("Error in type conversion from f64."))
    }

    /// Create an instance of RMSprop with Learning rate
    /// # Arguments
    /// * `device` - device
    /// * `size` - input size
    /// * `lr` - Learning rate
    pub fn with_lr(device:&DeviceSimd<BE>,size:usize,lr:U) -> RMSprop<U,DeviceSimd<BE>,IdentityLR> {
        RMSprop::<U,DeviceSimd<BE>,IdentityLR>::with_params(
            device,size,lr,
            U::default(),
            U::from_f64(0.9f64).expect("Error in type conversion from f64."),
            U::default(),
            IdentityLR,
        )
    }
}
impl<U,BE,SD> RMSprop<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static, SD: Scheduler<U> + Clone,
          BE: Backend + Clone {
    /// Create an instance of RMSprop with additional parameters other than the default values
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    /// * `alpha` - alpha
    /// * `mu` - momentum
    pub fn with_params(_:&DeviceSimd<BE>,size:usize,lr:U,weight_decay:U,alpha:U,mu:U, scheduler: SD) -> RMSprop<U,DeviceSimd<BE>,SD> {
        RMSprop {
            d:PhantomData::<DeviceSimd<BE>>,
            size:size,
            lr:lr,
            weight_decay:weight_decay,
            alpha:alpha,
            mu:mu,
            gt:vec![U::default();size].into_boxed_slice(),
            bt:vec![U::default();size].into_boxed_slice(),
            eps:U::from_f64(1e-8f64).expect("Error in type conversion from f64."),
            scheduler
        }
    }
}
impl<U,D,SD> Optimizer<U,D,CpuOptimizer> for RMSprop<U,D,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Add<Output=U> + Sub<Output=U> + Mul<Output=U> + Div<Output=U> +
             One + Sqrt +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          D: Device<U>,
          Self: OptimizerState<U,D,Type=Box<[U]>> {
    type InternalType = [U];
    type InternalUpdateType<'a> = ShieldSlice<'a,U>;

    #[inline]
    fn update<'a>(&mut self, e: &'a [U], w: Self::InternalUpdateType<'a>) -> Result<(),TrainingError> {
        let mut w = w;
        let a = self.lr;
        let weight_decay = self.weight_decay;
        let alpha = self.alpha;
        let mu = self.mu;

        for ((w,&e),(gt,bt)) in w.iter_mut().zip(e.iter())
                                                            .zip(self.gt.iter_mut().zip(self.bt.iter_mut())) {
            let e = e + weight_decay * *w;

            *gt = alpha * *gt + (U::one() - alpha) * e * e;
            *bt = mu * *bt + e / (gt.sqrt() + self.eps);

            *w = *w - a * *bt;
        }

        Ok(())
    }

    fn on_step(&mut self, step: usize) -> Result<(),TrainingError> {
        self.lr = self.scheduler.schedule(self.lr, step)?;
        Ok(())
    }


    fn on_frequently_step(&mut self, step: usize, frequently_step: usize) -> Result<(), TrainingError> {
        self.lr = self.scheduler.schedule_frequently(self.lr, step, frequently_step)?;
        Ok(())
    }
}
#[cfg(feature = "cuda")]
impl<U,A> RMSprop<U,DeviceGpu<A>,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          A: CudaAllocator + 'static,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U> {
    /// Create an instance of RMSprop
    /// # Arguments
    /// * `device` - device
    /// * `size` - input size
    pub fn new(device:&DeviceGpu<A>,size:usize)
        -> Result<RMSprop<U,DeviceGpu<A>,IdentityLR>,OptimizerBuildError> {
        Self::with_lr(device,size,U::from_f64(0.0001f64).expect("Error in type conversion from f64."))
    }

    /// Create an instance of RMSprop with Learning rate
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    pub fn with_lr(device:&DeviceGpu<A>,size:usize,lr:U)
        -> Result<RMSprop<U,DeviceGpu<A>,IdentityLR>,OptimizerBuildError> {
        RMSprop::<U,DeviceGpu<A>,IdentityLR>::with_params(
            device,size,
            lr,
            U::default(),
            U::from_f64(0.9f64).expect("Error in type conversion from f64."),
            U::default(),
            IdentityLR
        )
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> RMSprop<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          A: CudaAllocator + 'static,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U> {
    /// Create an instance of RMSprop with additional parameters other than the default values
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    /// * `weight_decay` - Weight Decay
    /// * `alpha` - alpha
    /// * `mu` - mu
    pub fn with_params(device:&DeviceGpu<A>,size:usize,lr:U,weight_decay:U,alpha:U,mu:U, scheduler: SD)
        -> Result<RMSprop<U,DeviceGpu<A>,SD>,OptimizerBuildError> {
        Ok(RMSprop {
            d:PhantomData::<DeviceGpu<A>>,
            size:size,
            lr:lr,
            weight_decay:weight_decay,
            alpha:alpha,
            mu:mu,
            gt:CudaPtr::with_initializer(size, device.get_allocator(), Default::default)?,
            bt:CudaPtr::with_initializer(size, device.get_allocator(), Default::default)?,
            eps:U::from_f64(1e-8f64).expect("Error in type conversion from f64."),
            scheduler
        })
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> Optimizer<U,DeviceGpu<A>,CudaOptimizer> for RMSprop<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          A: CudaAllocator + 'static,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U>,
          for<'a> kernel::optimizer::RMSprop<'a,U,A>: Kernel<Args=RMSpropArgs<'a,U,A>> {
    type InternalType = CudaPtr<U,A>;
    type InternalUpdateType<'a> = CudaMutPtr<'a,U,A>;

    #[inline]
    fn update<'a>(&mut self, e: &'a CudaPtr<U,A>, w: CudaMutPtr<'a,U,A>) -> Result<(),TrainingError> {
        let mut w = w;
        let mut args = RMSpropArgs::new(&mut w,e,self.size,self.lr,self.weight_decay,self.alpha,self.mu,self.eps,&mut self.gt, &mut self.bt);

        let mut kernel = kernel::optimizer::RMSprop::<'_,U,A>::new();

        kernel.launch(&mut args)?;

        Ok(())
    }

    fn on_step(&mut self, step: usize) -> Result<(),TrainingError> {
        self.lr = self.scheduler.schedule(self.lr, step)?;
        Ok(())
    }


    fn on_frequently_step(&mut self, step: usize, frequently_step: usize) -> Result<(), TrainingError> {
        self.lr = self.scheduler.schedule_frequently(self.lr, step, frequently_step)?;
        Ok(())
    }
}
impl<U,SD> OptimizerState<U,DeviceCpu> for RMSprop<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          DeviceCpu: Device<U> {
    type Type = Box<[U]>;
}
impl<U,BE,SD> OptimizerState<U,DeviceSimd<BE>> for RMSprop<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          BE: Backend + Clone,
          DeviceSimd<BE>: Device<U> {
    type Type = Box<[U]>;
}
#[cfg(feature = "cuda")]
impl<U,A,SD> OptimizerState<U,DeviceGpu<A>> for RMSprop<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          A: CudaAllocator + 'static,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U> {
    type Type = CudaPtr<U,A>;
}
impl<U,SD> Persistence<TextFilePersistence,Specialized> for RMSprop<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static + FromStr,
          SD: Scheduler<U>,
          TextRecord: From<U>,
          ModelLoadError: From<<U as FromStr>::Err> {
    fn save(&mut self, persistence: &mut TextFilePersistence) -> Result<(), PersistenceError> {
        persistence.write_units_start();

        for &gt in self.gt.iter() {
            persistence.write(gt);
        }

        persistence.write_units_start();

        for &bt in self.bt.iter() {
            persistence.write(bt);
        }
        Ok(())
    }

    fn load(&mut self, persistence: &mut TextFilePersistence) -> Result<(), ModelLoadError> {
        for gt in self.gt.iter_mut() {
            *gt = persistence.read()?;
        }

        for bt in self.bt.iter_mut() {
            *bt = persistence.read()?;
        }
        Ok(())
    }
}
impl<T,U,SD> Persistence<T,Linear> for RMSprop<U,DeviceCpu,SD>
    where T: LinearPersistence<U>,
          U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> {
    fn save(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        for &gt in self.gt.iter() {
            persistence.write(gt)?;
        }

        for &bt in self.bt.iter() {
            persistence.write(bt)?;
        }
        Ok(())
    }

    fn load(&mut self, persistence: &mut T) -> Result<(), ModelLoadError> {
        for gt in self.gt.iter_mut() {
            *gt = persistence.read()?;
        }

        for bt in self.bt.iter_mut() {
            *bt = persistence.read()?;
        }
        Ok(())
    }
}
impl<U,BE,SD> Persistence<TextFilePersistence,Specialized> for RMSprop<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static + FromStr,
          SD: Scheduler<U>,
          BE: Backend + Clone,
          TextRecord: From<U>,
          ModelLoadError: From<<U as FromStr>::Err> {
    fn save(&mut self, persistence: &mut TextFilePersistence) -> Result<(), PersistenceError> {
        persistence.write_units_start();

        for &gt in self.gt.iter() {
            persistence.write(gt);
        }

        persistence.write_units_start();

        for &bt in self.bt.iter() {
            persistence.write(bt);
        }
        Ok(())
    }

    fn load(&mut self, persistence: &mut TextFilePersistence) -> Result<(), ModelLoadError> {
        for gt in self.gt.iter_mut() {
            *gt = persistence.read()?;
        }

        for bt in self.bt.iter_mut() {
            *bt = persistence.read()?;
        }
        Ok(())
    }
}
impl<T,U,BE,SD> Persistence<T,Linear> for RMSprop<U,DeviceSimd<BE>,SD>
    where T: LinearPersistence<U>,
          U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          BE: Backend + Clone {
    fn save(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        for &gt in self.gt.iter() {
            persistence.write(gt)?;
        }

        for &bt in self.bt.iter() {
            persistence.write(bt)?;
        }
        Ok(())
    }

    fn load(&mut self, persistence: &mut T) -> Result<(), ModelLoadError> {
        for gt in self.gt.iter_mut() {
            *gt = persistence.read()?;
        }

        for bt in self.bt.iter_mut() {
            *bt = persistence.read()?;
        }
        Ok(())
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> Persistence<TextFilePersistence,Specialized> for RMSprop<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static + FromStr,
          A: CudaAllocator + 'static,
          SD: Scheduler<U>,
          TextRecord: From<U>,
          DeviceGpu<A>: Device<U>,
          CudaPtr<U,A>: ReadMemory<U> + WriteMemory<U>,
          ModelLoadError: From<<U as FromStr>::Err> {
    fn save(&mut self, persistence: &mut TextFilePersistence) -> Result<(), PersistenceError> {
        persistence.write_units_start();

        for &gt in self.gt.read_to_vec()?.iter() {
            persistence.write(gt);
        }

        persistence.write_units_start();

        for &bt in self.bt.read_to_vec()?.iter() {
            persistence.write(bt);
        }
        Ok(())
    }

    fn load(&mut self, persistence: &mut TextFilePersistence) -> Result<(), ModelLoadError> {
        let mut gt = vec![U::default();self.size];

        for gt in gt.iter_mut() {
            *gt = persistence.read()?;
        }

        self.gt.memcpy(gt.as_ptr(),self.size)?;

        let mut bt = vec![U::default();self.size];

        for bt in bt.iter_mut() {
            *bt = persistence.read()?;
        }

        self.bt.memcpy(bt.as_ptr(),self.size)?;

        Ok(())
    }
}
#[cfg(feature = "cuda")]
impl<T,U,A,SD> Persistence<T,Linear> for RMSprop<U,DeviceGpu<A>,SD>
    where T: LinearPersistence<U>,
          U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          A: CudaAllocator + 'static,
          SD: Scheduler<U>,
          DeviceGpu<A>: Device<U>,
          CudaPtr<U,A>: ReadMemory<U> + WriteMemory<U> {
    fn save(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        for &gt in self.gt.read_to_vec()?.iter() {
            persistence.write(gt)?;
        }

        for &bt in self.bt.read_to_vec()?.iter() {
            persistence.write(bt)?;
        }
        Ok(())
    }

    fn load(&mut self, persistence: &mut T) -> Result<(), ModelLoadError> {
        let mut gt = vec![U::default();self.size];

        for gt in gt.iter_mut() {
            *gt = persistence.read()?;
        }

        self.gt.memcpy(gt.as_ptr(),self.size)?;

        let mut bt = vec![U::default();self.size];

        for bt in bt.iter_mut() {
            *bt = persistence.read()?;
        }

        self.bt.memcpy(bt.as_ptr(),self.size)?;

        Ok(())
    }
}
/// Implementation of a builder to generate RMSprop optimizers
pub struct RMSpropBuilder<U,D,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          D: Device<U>,
          SD: Scheduler<U> + Clone {
    lr:U,
    weight_decay:U,
    alpha:U,
    mu:U,
    device:D,
    scheduler: SD
}
impl<U,D> RMSpropBuilder<U,D,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          D: Device<U> {
    /// Create an instance of RMSpropBuilder with additional parameters other than the default values
    /// # Arguments
    /// * `device` - device
    pub fn new(device:&D) -> RMSpropBuilder<U,D,IdentityLR> {
        RMSpropBuilder {
            lr:U::from_f64(0.0001f64).expect("Error in type conversion from f64."),
            weight_decay:U::default(),
            alpha:U::from_f64(0.9f64).expect("Error in type conversion from f64."),
            mu:U::default(),
            device:device.clone(),
            scheduler: IdentityLR
        }
    }
}
impl<U,D,SD> RMSpropBuilder<U,D,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          D: Device<U>,
          SD: Scheduler<U> + Clone {
    /// Replaces the value of field lr in RMSpropBuilder with the passed value and returns it.
    /// # Arguments
    /// * `lr` - Learning rate
    pub fn lr(self,lr:U) -> RMSpropBuilder<U,D,SD> {
        RMSpropBuilder {
            device:self.device,
            lr:lr,
            weight_decay:self.weight_decay,
            alpha:self.alpha,
            mu:self.mu,
            scheduler:self.scheduler
        }
    }

    /// Replaces the value of field weight_decay in MomentumSGDBuilder with the passed value and returns it.
    /// # Arguments
    /// * `weight_decay` - Learning rate
    pub fn weight_decay(self,weight_decay:U) -> RMSpropBuilder<U,D,SD> {
        RMSpropBuilder {
            device:self.device,
            lr:self.lr,
            weight_decay:weight_decay,
            alpha:self.alpha,
            mu:self.mu,
            scheduler:self.scheduler
        }
    }

    /// Replaces the value of field alpha in RMSpropBuilder with the passed value and returns it.
    /// # Arguments
    /// * `alpha` - alpha
    pub fn alpha(self,alpha:U) -> RMSpropBuilder<U,D,SD> {
        RMSpropBuilder {
            device:self.device,
            lr:self.lr,
            weight_decay:self.weight_decay,
            alpha:alpha,
            mu:self.mu,
            scheduler:self.scheduler
        }
    }

    /// Replaces the value of field mu in RMSpropBuilder with the passed value and returns it.
    /// # Arguments
    /// * `mu` - momentum
    pub fn mu(self,mu:U) -> RMSpropBuilder<U,D,SD> {
        RMSpropBuilder {
            device:self.device,
            lr:self.lr,
            weight_decay:self.weight_decay,
            alpha:self.alpha,
            mu:mu,
            scheduler:self.scheduler
        }
    }


    /// Replaces the value of field scheduler in RMSpropBuilder with the passed value and returns it.
    /// # Arguments
    /// * `scheduler` - learning rate scheduler
    pub fn scheduler<S>(self, scheduler: S) -> RMSpropBuilder<U,D,S>
        where S: Scheduler<U> + Clone {
        RMSpropBuilder {
            device:self.device,
            lr:self.lr,
            weight_decay:self.weight_decay,
            alpha:self.alpha,
            mu:self.mu,
            scheduler
        }
    }
}
impl<U,SD> OptimizerBuilder<U,DeviceCpu,CpuOptimizer> for RMSpropBuilder<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> + Clone,
          RMSprop<U,DeviceCpu,SD>: Optimizer<U,DeviceCpu,CpuOptimizer> {
    type Output = RMSprop<U,DeviceCpu,SD>;

    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError> {
        Ok(RMSprop::<_,DeviceCpu,SD>::with_params(&self.device,size,self.lr,self.weight_decay,self.alpha,self.mu,self.scheduler.clone()))
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> OptimizerBuilder<U,DeviceGpu<A>,CudaOptimizer> for RMSpropBuilder<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> + Clone,
          A: CudaAllocator + 'static,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U>,
          RMSprop<U,DeviceGpu<A>,SD>: Optimizer<U,DeviceGpu<A>,CudaOptimizer> {
    type Output = RMSprop<U,DeviceGpu<A>,SD>;

    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError> {
        RMSprop::<_,DeviceGpu<A>,SD>::with_params(&self.device,size,self.lr,self.weight_decay,self.alpha,self.mu,self.scheduler.clone())
    }
}
impl<U,BE,SD> OptimizerBuilder<U,DeviceSimd<BE>,CpuOptimizer> for RMSpropBuilder<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static, SD: Scheduler<U> + Clone,
          BE: Backend + Clone,
          DeviceSimd<BE>: Device<U>,
          RMSprop<U,DeviceSimd<BE>,SD>: Optimizer<U,DeviceSimd<BE>,CpuOptimizer> {
    type Output = RMSprop<U,DeviceSimd<BE>,SD>;

    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError> {
        Ok(RMSprop::<_,DeviceSimd<BE>,SD>::with_params(&self.device,size,self.lr,self.weight_decay,self.alpha,self.mu,self.scheduler.clone()))
    }
}
/// Adam Implementation
pub struct Adam<U,D,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          D: Device<U>,
          SD: Scheduler<U>,
          Self: OptimizerState<U,D> {
    d:PhantomData<D>,
    #[allow(dead_code)]
    size:usize,
    lr:U,
    weight_decay:U,
    mt:<Self as OptimizerState<U,D>>::Type,
    vt:<Self as OptimizerState<U,D>>::Type,
    b1:U,
    b2:U,
    b1t:U,
    b2t:U,
    eps:U,
    scheduler: SD
}
impl<U> Adam<U,DeviceCpu,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static {
    /// Create an instance of Adam
    /// # Arguments
    /// * `size` - input size
    pub fn new(device:&DeviceCpu,size:usize) -> Adam<U,DeviceCpu,IdentityLR> {
        Self::with_lr(device,size,U::from_f64(0.001f64).expect("Error in type conversion from f64."))
    }

    /// Create an instance of Adam with Learning rate
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    pub fn with_lr(device:&DeviceCpu,size:usize,lr:U) -> Adam<U,DeviceCpu,IdentityLR> {
        Adam::<U,DeviceCpu,IdentityLR>::with_params(device,size,
                          lr,
                          U::default(),
                          U::from_f64(0.9f64).expect("Error in type conversion from f64."),
                          U::from_f64(0.999f64).expect("Error in type conversion from f64."),
                          IdentityLR)
    }
}
impl<U,SD> Adam<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> + Clone {
    /// Create an instance of Adam with additional parameters other than the default values
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    /// * `b1` - beta1
    /// * `b2` - beta2
    pub fn with_params(_:&DeviceCpu,size:usize,lr:U,weight_decay:U,b1:U,b2:U, scheduler: SD) -> Adam<U,DeviceCpu,SD> {
        Adam {
            d:PhantomData::<DeviceCpu>,
            size:size,
            lr:lr,
            weight_decay:weight_decay,
            mt:vec![U::default();size].into_boxed_slice(),
            vt:vec![U::default();size].into_boxed_slice(),
            b1:b1,
            b2:b2,
            b1t:b1,
            b2t:b2,
            eps:U::from_f64(1e-8f64).expect("Error in type conversion from f64."),
            scheduler
        }
    }
}
impl<U,BE> Adam<U,DeviceSimd<BE>,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          BE: Backend + Clone {
    /// Create an instance of Adam
    /// # Arguments
    /// * `device` - device
    /// * `size` - input size
    pub fn new(device:&DeviceSimd<BE>,size:usize) -> Adam<U,DeviceSimd<BE>,IdentityLR> {
        Self::with_lr(device,size,U::from_f64(0.001f64).expect("Error in type conversion from f64."))
    }

    /// Create an instance of Adam with Learning rate
    /// # Arguments
    /// * `device` - device
    /// * `size` - input size
    /// * `lr` - Learning rate
    pub fn with_lr(device:&DeviceSimd<BE>,size:usize,lr:U) -> Adam<U,DeviceSimd<BE>,IdentityLR> {
        Adam::<U,DeviceSimd<BE>,IdentityLR>::with_params(device,size,
                                                      lr,
                                                      U::default(),
                                                      U::from_f64(0.9f64).expect("Error in type conversion from f64."),
                                                      U::from_f64(0.999f64).expect("Error in type conversion from f64."),
                                                      IdentityLR)
    }
}
impl<U,BE,SD> Adam<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> + Clone,
          BE: Backend + Clone {
    /// Create an instance of Adam with additional parameters other than the default values
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    /// * `b1` - beta1
    /// * `b2` - beta2
    pub fn with_params(_:&DeviceSimd<BE>,size:usize,lr:U,weight_decay:U,b1:U,b2:U, scheduler: SD) -> Adam<U,DeviceSimd<BE>,SD> {
        Adam {
            d:PhantomData::<DeviceSimd<BE>>,
            size:size,
            lr:lr,
            weight_decay:weight_decay,
            mt:vec![U::default();size].into_boxed_slice(),
            vt:vec![U::default();size].into_boxed_slice(),
            b1:b1,
            b2:b2,
            b1t:b1,
            b2t:b2,
            eps:U::from_f64(1e-8f64).expect("Error in type conversion from f64."),
            scheduler
        }
    }
}
impl<U,D,SD> Optimizer<U,D,CpuOptimizer> for Adam<U,D,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Add<Output=U> + Sub<Output=U> + Mul<Output=U> + Div<Output=U> +
             One + Sqrt +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          D: Device<U>,
          Self: OptimizerState<U,D,Type=Box<[U]>> {
    type InternalType = [U];
    type InternalUpdateType<'a> = ShieldSlice<'a,U>;

    #[inline]
    fn update<'a>(&mut self, e: &'a [U], w: Self::InternalUpdateType<'a>) -> Result<(),TrainingError> {
        let mut w = w;
        let a = self.lr;
        let weight_decay = self.weight_decay;
        let b1 = self.b1;
        let b2 = self.b2;
        let b1t = self.b1t;
        let b2t = self.b2t;

        for ((w,&e),(mt,vt)) in w.iter_mut().zip(e.iter()).zip(self.mt.iter_mut().zip(self.vt.iter_mut())) {
            let e = e + weight_decay * *w;

            *mt = b1 * *mt + (U::one() - self.b1) * e;
            *vt = b2 * *vt + (U::one() - self.b2) * e * e;

            *w = *w - a * (*mt / (U::one() - b1t)) / ((*vt / (U::one() - b2t)) + self.eps).sqrt();
        }

        self.b1t = b1t * b1;
        self.b2t = b2t * b2;

        Ok(())
    }

    fn on_step(&mut self, step: usize) -> Result<(),TrainingError> {
        self.lr = self.scheduler.schedule(self.lr, step)?;
        Ok(())
    }


    fn on_frequently_step(&mut self, step: usize, frequently_step: usize) -> Result<(), TrainingError> {
        self.lr = self.scheduler.schedule_frequently(self.lr, step, frequently_step)?;
        Ok(())
    }
}
#[cfg(feature = "cuda")]
impl<U,A> Adam<U,DeviceGpu<A>,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          A: CudaAllocator + 'static,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U> {
    /// Create an instance of Adam
    /// # Arguments
    /// * `device` - device
    /// * `size` - input size
    pub fn new(device:&DeviceGpu<A>,size:usize) -> Result<Adam<U,DeviceGpu<A>,IdentityLR>,OptimizerBuildError> {
        Self::with_lr(device,size,U::from_f64(0.001f64).expect("Error in type conversion from f64."))
    }

    /// Create an instance of Adam with Learning rate
    /// # Arguments
    /// * `device` - device
    /// * `size` - input size
    /// * `lr` - Learning rate
    pub fn with_lr(device:&DeviceGpu<A>,size:usize,lr:U) ->Result<Adam<U,DeviceGpu<A>,IdentityLR>,OptimizerBuildError> {
        Adam::<U,DeviceGpu<A>,IdentityLR>::with_params(device,size,lr,
                          U::default(),
                          U::from_f64(0.9f64).expect("Error in type conversion from f64."),
                          U::from_f64(0.999f64).expect("Error in type conversion from f64."),
                          IdentityLR
        )
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> Adam<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          A: CudaAllocator + 'static,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U> {
    /// Create an instance of Adam with additional parameters other than the default values
    /// # Arguments
    /// * `device` - device
    /// * `size` - input size
    /// * `lr` - Learning rate
    /// * `b1` - beta1
    /// * `b2` - beta2
    pub fn with_params(device:&DeviceGpu<A>,size:usize,lr:U,weight_decay:U,b1:U,b2:U, scheduler: SD) ->Result<Adam<U,DeviceGpu<A>,SD>,OptimizerBuildError> {
        Ok(Adam {
            d:PhantomData::<DeviceGpu<A>>,
            size:size,
            lr:lr,
            weight_decay:weight_decay,
            mt:CudaPtr::with_initializer(size, device.get_allocator(), Default::default)?,
            vt:CudaPtr::with_initializer(size, device.get_allocator(), Default::default)?,
            b1:b1,
            b2:b2,
            b1t:b1,
            b2t:b2,
            eps:U::from_f64(1e-8f64).expect("Error in type conversion from f64."),
            scheduler
        })
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> Optimizer<U,DeviceGpu<A>,CudaOptimizer> for Adam<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Add<Output=U> + Sub<Output=U> + Mul<Output=U> + Div<Output=U> +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          A: CudaAllocator + 'static,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U>,
          for<'a> kernel::optimizer::Adam<'a,U,A>: Kernel<Args=AdamArgs<'a,U,A>> {
    type InternalType = CudaPtr<U,A>;
    type InternalUpdateType<'a> = CudaMutPtr<'a,U,A>;

    #[inline]
    fn update<'a>(&mut self, e: &'a CudaPtr<U,A>, w: CudaMutPtr<'a,U,A>) -> Result<(),TrainingError> {
        let mut w = w;
        let mut args = AdamArgs::new(&mut w,e,self.size,self.lr,self.weight_decay,self.eps,
                                                 &mut self.mt,&mut self.vt,
                                                 self.b1,self.b2,self.b1t,self.b2t);

        let mut kernel = kernel::optimizer::Adam::<'_,U,A>::new();

        kernel.launch(&mut args)?;

        self.b1t = self.b1t * self.b1;
        self.b2t = self.b2t * self.b2;

        Ok(())
    }

    fn on_step(&mut self, step: usize) -> Result<(),TrainingError> {
        self.lr = self.scheduler.schedule(self.lr, step)?;
        Ok(())
    }


    fn on_frequently_step(&mut self, step: usize, frequently_step: usize) -> Result<(), TrainingError> {
        self.lr = self.scheduler.schedule_frequently(self.lr, step, frequently_step)?;
        Ok(())
    }
}
impl<U,SD> OptimizerState<U,DeviceCpu> for Adam<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          DeviceCpu: Device<U> {
    type Type = Box<[U]>;
}
impl<U,BE,SD> OptimizerState<U,DeviceSimd<BE>> for Adam<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          BE: Backend + Clone,
          DeviceSimd<BE>: Device<U> {
    type Type = Box<[U]>;
}
#[cfg(feature = "cuda")]
impl<U,A,SD> OptimizerState<U,DeviceGpu<A>> for Adam<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          A: CudaAllocator + 'static,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U> {
    type Type = CudaPtr<U,A>;
}
impl<U,SD> Persistence<TextFilePersistence,Specialized> for Adam<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static + FromStr,
          SD: Scheduler<U>,
          TextRecord: From<U>,
          ModelLoadError: From<<U as FromStr>::Err> {
    fn save(&mut self, persistence: &mut TextFilePersistence) -> Result<(), PersistenceError> {
        persistence.write_units_start();

        for &mt in self.mt.iter() {
            persistence.write(mt);
        }

        persistence.write_units_start();

        for &vt in self.vt.iter() {
            persistence.write(vt);
        }

        persistence.write_units_start();

        persistence.write(self.b1t);

        persistence.write_units_start();

        persistence.write(self.b2t);

        Ok(())
    }

    fn load(&mut self, persistence: &mut TextFilePersistence) -> Result<(), ModelLoadError> {
        for mt in self.mt.iter_mut() {
            *mt = persistence.read()?;
        }

        for vt in self.vt.iter_mut() {
            *vt = persistence.read()?;
        }

        self.b1t = persistence.read()?;
        self.b2t = persistence.read()?;

        Ok(())
    }
}
impl<T,U,SD> Persistence<T,Linear> for Adam<U,DeviceCpu,SD>
    where T: LinearPersistence<U>,
          U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> {
    fn save(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        for &mt in self.mt.iter() {
            persistence.write(mt)?;
        }

        for &vt in self.vt.iter() {
            persistence.write(vt)?;
        }

        persistence.write(self.b1t)?;
        persistence.write(self.b2t)?;

        Ok(())
    }

    fn load(&mut self, persistence: &mut T) -> Result<(), ModelLoadError> {
        for mt in self.mt.iter_mut() {
            *mt = persistence.read()?;
        }

        for vt in self.vt.iter_mut() {
            *vt = persistence.read()?;
        }

        self.b1t = persistence.read()?;
        self.b2t = persistence.read()?;

        Ok(())
    }
}
impl<U,BE,SD> Persistence<TextFilePersistence,Specialized> for Adam<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static + FromStr,
          SD: Scheduler<U>,
          BE: Backend + Clone,
          TextRecord: From<U>,
          ModelLoadError: From<<U as FromStr>::Err> {
    fn save(&mut self, persistence: &mut TextFilePersistence) -> Result<(), PersistenceError> {
        persistence.write_units_start();

        for &mt in self.mt.iter() {
            persistence.write(mt);
        }

        persistence.write_units_start();

        for &vt in self.vt.iter() {
            persistence.write(vt);
        }

        persistence.write_units_start();

        persistence.write(self.b1t);

        persistence.write_units_start();

        persistence.write(self.b2t);

        Ok(())
    }

    fn load(&mut self, persistence: &mut TextFilePersistence) -> Result<(), ModelLoadError> {
        for mt in self.mt.iter_mut() {
            *mt = persistence.read()?;
        }

        for vt in self.vt.iter_mut() {
            *vt = persistence.read()?;
        }

        self.b1t = persistence.read()?;
        self.b2t = persistence.read()?;

        Ok(())
    }
}
impl<T,U,BE,SD> Persistence<T,Linear> for Adam<U,DeviceSimd<BE>,SD>
    where T: LinearPersistence<U>,
          U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          BE: Backend + Clone {
    fn save(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        for &mt in self.mt.iter() {
            persistence.write(mt)?;
        }

        for &vt in self.vt.iter() {
            persistence.write(vt)?;
        }

        persistence.write(self.b1t)?;
        persistence.write(self.b2t)?;

        Ok(())
    }

    fn load(&mut self, persistence: &mut T) -> Result<(), ModelLoadError> {
        for mt in self.mt.iter_mut() {
            *mt = persistence.read()?;
        }

        for vt in self.vt.iter_mut() {
            *vt = persistence.read()?;
        }

        self.b1t = persistence.read()?;
        self.b2t = persistence.read()?;

        Ok(())
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> Persistence<TextFilePersistence,Specialized> for Adam<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static + FromStr,
          A: CudaAllocator + 'static,
          SD: Scheduler<U>,
          TextRecord: From<U>,
          DeviceGpu<A>: Device<U>,
          CudaPtr<U,A>: ReadMemory<U> + WriteMemory<U>,
          ModelLoadError: From<<U as FromStr>::Err> {
    fn save(&mut self, persistence: &mut TextFilePersistence) -> Result<(), PersistenceError> {
        persistence.write_units_start();

        for &mt in self.mt.read_to_vec()?.iter() {
            persistence.write(mt);
        }

        persistence.write_units_start();

        for &vt in self.vt.read_to_vec()?.iter() {
            persistence.write(vt);
        }

        persistence.write_units_start();

        persistence.write(self.b1t);

        persistence.write_units_start();

        persistence.write(self.b2t);

        Ok(())
    }

    fn load(&mut self, persistence: &mut TextFilePersistence) -> Result<(), ModelLoadError> {
        let mut mt = vec![U::default();self.size];

        for mt in mt.iter_mut() {
            *mt = persistence.read()?;
        }

        self.mt.memcpy(mt.as_ptr(),self.size)?;

        let mut vt = vec![U::default();self.size];

        for vt in vt.iter_mut() {
            *vt = persistence.read()?;
        }

        self.vt.memcpy(vt.as_ptr(),self.size)?;

        self.b1t = persistence.read()?;
        self.b2t = persistence.read()?;

        Ok(())
    }
}
#[cfg(feature = "cuda")]
impl<T,U,A,SD> Persistence<T,Linear> for Adam<U,DeviceGpu<A>,SD>
    where T: LinearPersistence<U>,
          U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          A: CudaAllocator + 'static,
          SD: Scheduler<U>,
          DeviceGpu<A>: Device<U>,
          CudaPtr<U,A>: ReadMemory<U> + WriteMemory<U> {
    fn save(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        for &mt in self.mt.read_to_vec()?.iter() {
            persistence.write(mt)?;
        }

        for &vt in self.vt.read_to_vec()?.iter() {
            persistence.write(vt)?;
        }

        persistence.write(self.b1t)?;
        persistence.write(self.b2t)?;

        Ok(())
    }

    fn load(&mut self, persistence: &mut T) -> Result<(), ModelLoadError> {
        let mut mt = vec![U::default();self.size];

        for mt in mt.iter_mut() {
            *mt = persistence.read()?;
        }

        self.mt.memcpy(mt.as_ptr(),self.size)?;

        let mut vt = vec![U::default();self.size];

        for vt in vt.iter_mut() {
            *vt = persistence.read()?;
        }

        self.vt.memcpy(vt.as_ptr(),self.size)?;

        self.b1t = persistence.read()?;
        self.b2t = persistence.read()?;

        Ok(())
    }
}
/// Implementation of a builder to generate Adam optimizers
pub struct AdamBuilder<U,D,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          D: Device<U>,
          SD: Scheduler<U> + Clone {
    lr:U,
    weight_decay:U,
    b1:U,
    b2:U,
    device:D,
    scheduler: SD
}
impl<U,D> AdamBuilder<U,D,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          D: Device<U> {
    /// Create an instance of AdamBuilder with additional parameters other than the default values
    /// # Arguments
    /// * `device` - device
    pub fn new(device:&D) -> AdamBuilder<U,D,IdentityLR> {
        AdamBuilder {
            lr:U::from_f64(0.001f64).expect("Error in type conversion from f64."),
            weight_decay:U::default(),
            b1:U::from_f64(0.9f64).expect("Error in type conversion from f64."),
            b2:U::from_f64(0.999f64).expect("Error in type conversion from f64."),
            device:device.clone(),
            scheduler: IdentityLR
        }
    }
}
impl<U,D,SD> AdamBuilder<U,D,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          D: Device<U>,
          SD: Scheduler<U> + Clone {
    /// Replaces the value of field lr in AdamBuilder with the passed value and returns it.
    /// # Arguments
    /// * `lr` - Learning rate
    pub fn lr(self,lr:U) -> AdamBuilder<U,D,SD> {
        AdamBuilder {
            device:self.device,
            lr:lr,
            weight_decay:self.weight_decay,
            b1:self.b1,
            b2:self.b2,
            scheduler:self.scheduler
        }
    }

    /// Replaces the value of field weight_decay in AdamBuilder with the passed value and returns it.
    /// # Arguments
    /// * `weight_decay` - Learning rate
    pub fn weight_decay(self,weight_decay:U) -> AdamBuilder<U,D,SD> {
        AdamBuilder {
            device:self.device,
            lr:self.lr,
            weight_decay:weight_decay,
            b1:self.b1,
            b2:self.b2,
            scheduler:self.scheduler
        }
    }

    /// Replaces the value of field b1 in AdamBuilder with the passed value and returns it.
    /// # Arguments
    /// * `b1` - b1
    pub fn b1(self,b1:U) -> AdamBuilder<U,D,SD> {
        AdamBuilder {
            device:self.device,
            lr:self.lr,
            weight_decay:self.weight_decay,
            b1:b1,
            b2:self.b2,
            scheduler:self.scheduler
        }
    }

    /// Replaces the value of field b2 in AdamBuilder with the passed value and returns it.
    /// # Arguments
    /// * `b2` - b2
    pub fn b2(self,b2:U) -> AdamBuilder<U,D,SD> {
        AdamBuilder {
            device:self.device,
            lr:self.lr,
            weight_decay:self.weight_decay,
            b1:self.b1,
            b2:b2,
            scheduler:self.scheduler
        }
    }


    /// Replaces the value of field scheduler in AdamBuilder with the passed value and returns it.
    /// # Arguments
    /// * `scheduler` - learning rate scheduler
    pub fn scheduler<S>(self, scheduler: S) -> AdamBuilder<U,D,S>
        where S: Scheduler<U> + Clone {
        AdamBuilder {
            device:self.device,
            lr:self.lr,
            weight_decay:self.weight_decay,
            b1:self.b1,
            b2:self.b2,
            scheduler
        }
    }
}
impl<U,SD> OptimizerBuilder<U,DeviceCpu,CpuOptimizer> for AdamBuilder<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> + Clone,
          Adam<U,DeviceCpu,SD>: Optimizer<U,DeviceCpu,CpuOptimizer> {
    type Output = Adam<U,DeviceCpu,SD>;

    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError> {
        Ok(Adam::<_,DeviceCpu,SD>::with_params(&self.device,size,self.lr,self.weight_decay,self.b1,self.b2,self.scheduler.clone()))
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> OptimizerBuilder<U,DeviceGpu<A>,CudaOptimizer> for AdamBuilder<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> + Clone,
          A: CudaAllocator + 'static,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U>,
          Adam<U,DeviceGpu<A>,SD>: Optimizer<U,DeviceGpu<A>,CudaOptimizer> {
    type Output = Adam<U,DeviceGpu<A>,SD>;

    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError> {
        Adam::<_,DeviceGpu<A>,SD>::with_params(&self.device,size,self.lr,self.weight_decay,self.b1,self.b2,self.scheduler.clone())
    }
}
impl<U,BE,SD> OptimizerBuilder<U,DeviceSimd<BE>,CpuOptimizer> for AdamBuilder<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static, SD: Scheduler<U> + Clone,
          BE: Backend + Clone,
          DeviceSimd<BE>: Device<U>,
          Adam<U,DeviceSimd<BE>,SD>: Optimizer<U,DeviceSimd<BE>,CpuOptimizer> {
    type Output = Adam<U,DeviceSimd<BE>,SD>;

    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError> {
        Ok(Adam::<_,DeviceSimd<BE>,SD>::with_params(&self.device,size,self.lr,self.weight_decay,self.b1,self.b2,self.scheduler.clone()))
    }
}
/// AdamW Implementation
pub struct AdamW<U,D,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          D: Device<U>,
          SD: Scheduler<U>,
          Self: OptimizerState<U,D> {
    d:PhantomData<D>,
    #[allow(dead_code)]
    size:usize,
    lr:U,
    weight_decay:U,
    mt:<Self as OptimizerState<U,D>>::Type,
    vt:<Self as OptimizerState<U,D>>::Type,
    b1:U,
    b2:U,
    b1t:U,
    b2t:U,
    eps:U,
    scheduler: SD
}
impl<U> AdamW<U,DeviceCpu,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static {
    /// Create an instance of AdamW
    /// # Arguments
    /// * `size` - input size
    pub fn new(device:&DeviceCpu,size:usize) -> AdamW<U,DeviceCpu,IdentityLR> {
        Self::with_lr(device,size,U::from_f64(0.001f64).expect("Error in type conversion from f64."))
    }

    /// Create an instance of AdamW with Learning rate
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    pub fn with_lr(device:&DeviceCpu,size:usize,lr:U) -> AdamW<U,DeviceCpu,IdentityLR> {
        AdamW::<U,DeviceCpu,IdentityLR>::with_params(device,size,
                                             lr,
                                             U::default(),
                                             U::from_f64(0.9f64).expect("Error in type conversion from f64."),
                                             U::from_f64(0.999f64).expect("Error in type conversion from f64."),
                                             IdentityLR)
    }
}
impl<U,SD> AdamW<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> + Clone {
    /// Create an instance of AdamW with additional parameters other than the default values
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    /// * `b1` - beta1
    /// * `b2` - beta2
    pub fn with_params(_:&DeviceCpu,size:usize,lr:U,weight_decay:U,b1:U,b2:U, scheduler: SD) -> AdamW<U,DeviceCpu,SD> {
        AdamW {
            d:PhantomData::<DeviceCpu>,
            size:size,
            lr:lr,
            weight_decay:weight_decay,
            mt:vec![U::default();size].into_boxed_slice(),
            vt:vec![U::default();size].into_boxed_slice(),
            b1:b1,
            b2:b2,
            b1t:b1,
            b2t:b2,
            eps:U::from_f64(1e-8f64).expect("Error in type conversion from f64."),
            scheduler
        }
    }
}
impl<U,D,SD> Optimizer<U,D,CpuOptimizer> for AdamW<U,D,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Add<Output=U> + Sub<Output=U> + Mul<Output=U> + Div<Output=U> +
             One + Sqrt +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          D: Device<U>,
          Self: OptimizerState<U,D,Type=Box<[U]>> {
    type InternalType = [U];
    type InternalUpdateType<'a> = ShieldSlice<'a,U>;

    #[inline]
    fn update<'a>(&mut self, e: &'a [U], w: Self::InternalUpdateType<'a>) -> Result<(),TrainingError> {
        let mut w = w;
        let a = self.lr;
        let weight_decay = self.weight_decay;
        let b1 = self.b1;
        let b2 = self.b2;
        let b1t = self.b1t;
        let b2t = self.b2t;

        for ((w,&e),(mt,vt)) in w.iter_mut().zip(e.iter()).zip(self.mt.iter_mut().zip(self.vt.iter_mut())) {
            *w = *w - weight_decay * *w;

            *mt = b1 * *mt + (U::one() - self.b1) * e;
            *vt = b2 * *vt + (U::one() - self.b2) * e * e;

            *w = *w - a * (*mt / (U::one() - b1t)) / ((*vt / (U::one() - b2t)) + self.eps).sqrt();
        }

        self.b1t = b1t * b1;
        self.b2t = b2t * b2;

        Ok(())
    }

    fn on_step(&mut self, step: usize) -> Result<(),TrainingError> {
        self.lr = self.scheduler.schedule(self.lr, step)?;
        Ok(())
    }


    fn on_frequently_step(&mut self, step: usize, frequently_step: usize) -> Result<(), TrainingError> {
        self.lr = self.scheduler.schedule_frequently(self.lr, step, frequently_step)?;
        Ok(())
    }
}
impl<U,BE> AdamW<U,DeviceSimd<BE>,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          BE: Backend + Clone {
    /// Create an instance of AdamW
    /// # Arguments
    /// * `size` - input size
    pub fn new(device:&DeviceSimd<BE>,size:usize) -> AdamW<U,DeviceSimd<BE>,IdentityLR> {
        Self::with_lr(device,size,U::from_f64(0.001f64).expect("Error in type conversion from f64."))
    }

    /// Create an instance of AdamW with Learning rate
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    pub fn with_lr(device:&DeviceSimd<BE>,size:usize,lr:U) -> AdamW<U,DeviceSimd<BE>,IdentityLR> {
        AdamW::<U,DeviceSimd<BE>,IdentityLR>::with_params(device,size,
                                                      lr,
                                                      U::default(),
                                                      U::from_f64(0.9f64).expect("Error in type conversion from f64."),
                                                      U::from_f64(0.999f64).expect("Error in type conversion from f64."),
                                                      IdentityLR)
    }
}
impl<U,BE,SD> AdamW<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> + Clone,
          BE: Backend + Clone {
    /// Create an instance of AdamW with additional parameters other than the default values
    /// # Arguments
    /// * `size` - input size
    /// * `lr` - Learning rate
    /// * `b1` - beta1
    /// * `b2` - beta2
    pub fn with_params(_:&DeviceSimd<BE>,size:usize,lr:U,weight_decay:U,b1:U,b2:U, scheduler: SD) -> AdamW<U,DeviceSimd<BE>,SD> {
        AdamW {
            d:PhantomData::<DeviceSimd<BE>>,
            size:size,
            lr:lr,
            weight_decay:weight_decay,
            mt:vec![U::default();size].into_boxed_slice(),
            vt:vec![U::default();size].into_boxed_slice(),
            b1:b1,
            b2:b2,
            b1t:b1,
            b2t:b2,
            eps:U::from_f64(1e-8f64).expect("Error in type conversion from f64."),
            scheduler
        }
    }
}
#[cfg(feature = "cuda")]
impl<U,A> AdamW<U,DeviceGpu<A>,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          A: CudaAllocator + 'static,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U> {
    /// Create an instance of AdamW
    /// # Arguments
    /// * `device` - device
    /// * `size` - input size
    pub fn new(device:&DeviceGpu<A>,size:usize) -> Result<AdamW<U,DeviceGpu<A>,IdentityLR>,OptimizerBuildError> {
        Self::with_lr(device,size,U::from_f64(0.001f64).expect("Error in type conversion from f64."))
    }

    /// Create an instance of AdamW with Learning rate
    /// # Arguments
    /// * `device` - device
    /// * `size` - input size
    /// * `lr` - Learning rate
    pub fn with_lr(device:&DeviceGpu<A>,size:usize,lr:U) ->Result<AdamW<U,DeviceGpu<A>,IdentityLR>,OptimizerBuildError> {
        AdamW::<U,DeviceGpu<A>,IdentityLR>::with_params(device,size,lr,
                                               U::default(),
                                               U::from_f64(0.9f64).expect("Error in type conversion from f64."),
                                               U::from_f64(0.999f64).expect("Error in type conversion from f64."),
                                               IdentityLR
        )
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> AdamW<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          A: CudaAllocator + 'static,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U> {
    /// Create an instance of AdamW with additional parameters other than the default values
    /// # Arguments
    /// * `device` - device
    /// * `size` - input size
    /// * `lr` - Learning rate
    /// * `b1` - beta1
    /// * `b2` - beta2
    pub fn with_params(device:&DeviceGpu<A>,size:usize,lr:U,weight_decay:U,b1:U,b2:U, scheduler: SD) ->Result<AdamW<U,DeviceGpu<A>,SD>,OptimizerBuildError> {
        Ok(AdamW {
            d:PhantomData::<DeviceGpu<A>>,
            size:size,
            lr:lr,
            weight_decay:weight_decay,
            mt:CudaPtr::with_initializer(size, device.get_allocator(), Default::default)?,
            vt:CudaPtr::with_initializer(size, device.get_allocator(), Default::default)?,
            b1:b1,
            b2:b2,
            b1t:b1,
            b2t:b2,
            eps:U::from_f64(1e-8f64).expect("Error in type conversion from f64."),
            scheduler
        })
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> Optimizer<U,DeviceGpu<A>,CudaOptimizer> for AdamW<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Add<Output=U> + Sub<Output=U> + Mul<Output=U> + Div<Output=U> +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          A: CudaAllocator + 'static,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U>,
          for<'a> kernel::optimizer::AdamW<'a,U,A>: Kernel<Args=AdamWArgs<'a,U,A>> {
    type InternalType = CudaPtr<U,A>;
    type InternalUpdateType<'a> = CudaMutPtr<'a,U,A>;

    #[inline]
    fn update<'a>(&mut self, e: &'a CudaPtr<U,A>, w: CudaMutPtr<'a,U,A>) -> Result<(),TrainingError> {
        let mut w = w;
        let mut args = AdamWArgs::new(&mut w,e,self.size,self.lr,self.weight_decay,self.eps,
                                     &mut self.mt,&mut self.vt,
                                     self.b1,self.b2,self.b1t,self.b2t);

        let mut kernel = kernel::optimizer::AdamW::<'_,U,A>::new();

        kernel.launch(&mut args)?;

        self.b1t = self.b1t * self.b1;
        self.b2t = self.b2t * self.b2;

        Ok(())
    }

    fn on_step(&mut self, step: usize) -> Result<(),TrainingError> {
        self.lr = self.scheduler.schedule(self.lr, step)?;
        Ok(())
    }


    fn on_frequently_step(&mut self, step: usize, frequently_step: usize) -> Result<(), TrainingError> {
        self.lr = self.scheduler.schedule_frequently(self.lr, step, frequently_step)?;
        Ok(())
    }
}
impl<U,SD> OptimizerState<U,DeviceCpu> for AdamW<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          DeviceCpu: Device<U> {
    type Type = Box<[U]>;
}
impl<U,BE,SD> OptimizerState<U,DeviceSimd<BE>> for AdamW<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          BE: Backend + Clone,
          DeviceSimd<BE>: Device<U> {
    type Type = Box<[U]>;
}
#[cfg(feature = "cuda")]
impl<U,A,SD> OptimizerState<U,DeviceGpu<A>> for AdamW<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U>,
          A: CudaAllocator + 'static,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U> {
    type Type = CudaPtr<U,A>;
}
impl<U,SD> Persistence<TextFilePersistence,Specialized> for AdamW<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static + FromStr,
          SD: Scheduler<U>,
          TextRecord: From<U>,
          ModelLoadError: From<<U as FromStr>::Err> {
    fn save(&mut self, persistence: &mut TextFilePersistence) -> Result<(), PersistenceError> {
        persistence.write_units_start();

        for &mt in self.mt.iter() {
            persistence.write(mt);
        }

        persistence.write_units_start();

        for &vt in self.vt.iter() {
            persistence.write(vt);
        }

        persistence.write_units_start();

        persistence.write(self.b1t);

        persistence.write_units_start();

        persistence.write(self.b2t);

        Ok(())
    }

    fn load(&mut self, persistence: &mut TextFilePersistence) -> Result<(), ModelLoadError> {
        for mt in self.mt.iter_mut() {
            *mt = persistence.read()?;
        }

        for vt in self.vt.iter_mut() {
            *vt = persistence.read()?;
        }

        self.b1t = persistence.read()?;
        self.b2t = persistence.read()?;

        Ok(())
    }
}
impl<T,U,SD> Persistence<T,Linear> for AdamW<U,DeviceCpu,SD>
    where T: LinearPersistence<U>,
          U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> {
    fn save(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        for &mt in self.mt.iter() {
            persistence.write(mt)?;
        }

        for &vt in self.vt.iter() {
            persistence.write(vt)?;
        }

        persistence.write(self.b1t)?;
        persistence.write(self.b2t)?;

        Ok(())
    }

    fn load(&mut self, persistence: &mut T) -> Result<(), ModelLoadError> {
        for mt in self.mt.iter_mut() {
            *mt = persistence.read()?;
        }

        for vt in self.vt.iter_mut() {
            *vt = persistence.read()?;
        }

        self.b1t = persistence.read()?;
        self.b2t = persistence.read()?;

        Ok(())
    }
}
impl<U,BE,SD> Persistence<TextFilePersistence,Specialized> for AdamW<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static + FromStr,
          SD: Scheduler<U>,
          BE: Backend + Clone,
          TextRecord: From<U>,
          ModelLoadError: From<<U as FromStr>::Err> {
    fn save(&mut self, persistence: &mut TextFilePersistence) -> Result<(), PersistenceError> {
        persistence.write_units_start();

        for &mt in self.mt.iter() {
            persistence.write(mt);
        }

        persistence.write_units_start();

        for &vt in self.vt.iter() {
            persistence.write(vt);
        }

        persistence.write_units_start();

        persistence.write(self.b1t);

        persistence.write_units_start();

        persistence.write(self.b2t);

        Ok(())
    }

    fn load(&mut self, persistence: &mut TextFilePersistence) -> Result<(), ModelLoadError> {
        for mt in self.mt.iter_mut() {
            *mt = persistence.read()?;
        }

        for vt in self.vt.iter_mut() {
            *vt = persistence.read()?;
        }

        self.b1t = persistence.read()?;
        self.b2t = persistence.read()?;

        Ok(())
    }
}
impl<T,U,BE,SD> Persistence<T,Linear> for AdamW<U,DeviceSimd<BE>,SD>
    where T: LinearPersistence<U>,
          U: Default + Clone + Copy + Debug + FromPrimitive +
          Send + Sync + 'static,
          SD: Scheduler<U>,
          BE: Backend + Clone {
    fn save(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        for &mt in self.mt.iter() {
            persistence.write(mt)?;
        }

        for &vt in self.vt.iter() {
            persistence.write(vt)?;
        }

        persistence.write(self.b1t)?;
        persistence.write(self.b2t)?;

        Ok(())
    }

    fn load(&mut self, persistence: &mut T) -> Result<(), ModelLoadError> {
        for mt in self.mt.iter_mut() {
            *mt = persistence.read()?;
        }

        for vt in self.vt.iter_mut() {
            *vt = persistence.read()?;
        }

        self.b1t = persistence.read()?;
        self.b2t = persistence.read()?;

        Ok(())
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> Persistence<TextFilePersistence,Specialized> for AdamW<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static + FromStr,
          A: CudaAllocator + 'static,
          SD: Scheduler<U>,
          DeviceGpu<A>: Device<U>,
          CudaPtr<U,A>: ReadMemory<U> + WriteMemory<U>,
          TextRecord: From<U>,
          ModelLoadError: From<<U as FromStr>::Err> {
    fn save(&mut self, persistence: &mut TextFilePersistence) -> Result<(), PersistenceError> {
        persistence.write_units_start();

        for &mt in self.mt.read_to_vec()?.iter() {
            persistence.write(mt);
        }

        persistence.write_units_start();

        for &vt in self.vt.read_to_vec()?.iter() {
            persistence.write(vt);
        }

        persistence.write_units_start();

        persistence.write(self.b1t);

        persistence.write_units_start();

        persistence.write(self.b2t);

        Ok(())
    }

    fn load(&mut self, persistence: &mut TextFilePersistence) -> Result<(), ModelLoadError> {
        let mut mt = vec![U::default();self.size];

        for mt in mt.iter_mut() {
            *mt = persistence.read()?;
        }

        self.mt.memcpy(mt.as_ptr(),self.size)?;

        let mut vt = vec![U::default();self.size];

        for vt in vt.iter_mut() {
            *vt = persistence.read()?;
        }

        self.vt.memcpy(vt.as_ptr(),self.size)?;

        self.b1t = persistence.read()?;
        self.b2t = persistence.read()?;

        Ok(())
    }
}
#[cfg(feature = "cuda")]
impl<T,U,A,SD> Persistence<T,Linear> for AdamW<U,DeviceGpu<A>,SD>
    where T: LinearPersistence<U>,
          U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          A: CudaAllocator + 'static,
          SD: Scheduler<U>,
          DeviceGpu<A>: Device<U>,
          CudaPtr<U,A>: ReadMemory<U> + WriteMemory<U> {
    fn save(&mut self, persistence: &mut T) -> Result<(), PersistenceError> {
        for &mt in self.mt.read_to_vec()?.iter() {
            persistence.write(mt)?;
        }

        for &vt in self.vt.read_to_vec()?.iter() {
            persistence.write(vt)?;
        }

        persistence.write(self.b1t)?;
        persistence.write(self.b2t)?;

        Ok(())
    }

    fn load(&mut self, persistence: &mut T) -> Result<(), ModelLoadError> {
        let mut mt = vec![U::default();self.size];

        for mt in mt.iter_mut() {
            *mt = persistence.read()?;
        }

        self.mt.memcpy(mt.as_ptr(),self.size)?;

        let mut vt = vec![U::default();self.size];

        for vt in vt.iter_mut() {
            *vt = persistence.read()?;
        }

        self.vt.memcpy(vt.as_ptr(),self.size)?;

        self.b1t = persistence.read()?;
        self.b2t = persistence.read()?;

        Ok(())
    }
}
/// Implementation of a builder to generate AdamW optimizers
pub struct AdamWBuilder<U,D,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +Send + Sync + 'static,
          D: Device<U>,
          SD: Scheduler<U> + Clone {
    lr:U,
    weight_decay:U,
    b1:U,
    b2:U,
    device:D,
    scheduler: SD
}
impl<U,D> AdamWBuilder<U,D,IdentityLR>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          D: Device<U> {
    /// Create an instance of AdamWBuilder with additional parameters other than the default values
    /// # Arguments
    /// * `device` - device
    pub fn new(device:&D) -> AdamWBuilder<U,D,IdentityLR> {
        AdamWBuilder {
            lr:U::from_f64(0.001f64).expect("Error in type conversion from f64."),
            weight_decay:U::default(),
            b1:U::from_f64(0.9f64).expect("Error in type conversion from f64."),
            b2:U::from_f64(0.999f64).expect("Error in type conversion from f64."),
            device:device.clone(),
            scheduler: IdentityLR
        }
    }
}
impl<U,D,SD> AdamWBuilder<U,D,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          D: Device<U>,
          SD: Scheduler<U> + Clone {
    /// Replaces the value of field lr in AdamWBuilder with the passed value and returns it.
    /// # Arguments
    /// * `lr` - Learning rate
    pub fn lr(self,lr:U) -> AdamWBuilder<U,D,SD> {
        AdamWBuilder {
            device:self.device,
            lr:lr,
            weight_decay:self.weight_decay,
            b1:self.b1,
            b2:self.b2,
            scheduler:self.scheduler
        }
    }

    /// Replaces the value of field weight_decay in AdamWBuilder with the passed value and returns it.
    /// # Arguments
    /// * `weight_decay` - Learning rate
    pub fn weight_decay(self,weight_decay:U) -> AdamWBuilder<U,D,SD> {
        AdamWBuilder {
            device:self.device,
            lr:self.lr,
            weight_decay:weight_decay,
            b1:self.b1,
            b2:self.b2,
            scheduler:self.scheduler
        }
    }

    /// Replaces the value of field b1 in AdamWBuilder with the passed value and returns it.
    /// # Arguments
    /// * `b1` - b1
    pub fn b1(self,b1:U) -> AdamWBuilder<U,D,SD> {
        AdamWBuilder {
            device:self.device,
            lr:self.lr,
            weight_decay:self.weight_decay,
            b1:b1,
            b2:self.b2,
            scheduler:self.scheduler
        }
    }

    /// Replaces the value of field b2 in AdamWBuilder with the passed value and returns it.
    /// # Arguments
    /// * `b2` - b2
    pub fn b2(self,b2:U) -> AdamWBuilder<U,D,SD> {
        AdamWBuilder {
            device:self.device,
            lr:self.lr,
            weight_decay:self.weight_decay,
            b1:self.b1,
            b2:b2,
            scheduler:self.scheduler
        }
    }


    /// Replaces the value of field scheduler in AdamWBuilder with the passed value and returns it.
    /// # Arguments
    /// * `scheduler` - learning rate scheduler
    pub fn scheduler<S>(self, scheduler: S) -> AdamWBuilder<U,D,S>
        where S: Scheduler<U> + Clone {
        AdamWBuilder {
            device:self.device,
            lr:self.lr,
            weight_decay:self.weight_decay,
            b1:self.b1,
            b2:self.b2,
            scheduler
        }
    }
}
impl<U,SD> OptimizerBuilder<U,DeviceCpu,CpuOptimizer> for AdamWBuilder<U,DeviceCpu,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> + Clone,
          AdamW<U,DeviceCpu,SD>: Optimizer<U,DeviceCpu,CpuOptimizer> {
    type Output = AdamW<U,DeviceCpu,SD>;

    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError> {
        Ok(AdamW::<_,DeviceCpu,SD>::with_params(&self.device,size,self.lr,self.weight_decay,self.b1,self.b2,self.scheduler.clone()))
    }
}
#[cfg(feature = "cuda")]
impl<U,A,SD> OptimizerBuilder<U,DeviceGpu<A>,CudaOptimizer> for AdamWBuilder<U,DeviceGpu<A>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> + Clone,
          A: CudaAllocator + 'static,
          CudaPtr<U,A>: WriteMemory<U>,
          DeviceGpu<A>: Device<U>,
          AdamW<U,DeviceGpu<A>,SD>: Optimizer<U,DeviceGpu<A>,CudaOptimizer> {
    type Output = AdamW<U,DeviceGpu<A>,SD>;

    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError> {
        AdamW::<_,DeviceGpu<A>,SD>::with_params(&self.device,size,self.lr,self.weight_decay,self.b1,self.b2,self.scheduler.clone())
    }
}
impl<U,BE,SD> OptimizerBuilder<U,DeviceSimd<BE>,CpuOptimizer> for AdamWBuilder<U,DeviceSimd<BE>,SD>
    where U: Default + Clone + Copy + Debug + FromPrimitive +
             Send + Sync + 'static,
          SD: Scheduler<U> + Clone,
          BE: Backend + Clone,
          DeviceSimd<BE>: Device<U>,
          AdamW<U,DeviceSimd<BE>,SD>: Optimizer<U,DeviceSimd<BE>,CpuOptimizer> {
    type Output = AdamW<U,DeviceSimd<BE>,SD>;

    fn build(&self,size:usize) -> Result<Self::Output,OptimizerBuildError> {
        Ok(AdamW::<_,DeviceSimd<BE>,SD>::with_params(&self.device,size,self.lr,self.weight_decay,self.b1,self.b2,self.scheduler.clone()))
    }
}


