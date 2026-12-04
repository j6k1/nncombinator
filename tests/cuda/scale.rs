extern crate nncombinator;

use nncombinator::cuda::{AsCudaMutPtr, CudaTensor1dPtr, CudaVec, ReadMemory, WriteMemory};
use nncombinator::cuda::allocator::{DeviceAlloc, MemoryPoolAllocator};
use nncombinator::device::scale::DeviceScale;
use nncombinator::device::DeviceGpu;
use crate::common::SHARED_MEMORY_POOL;

type A = MemoryPoolAllocator<DeviceAlloc>;

fn assert_f32_bits_eq(expected:&[f32], actual:&[f32]) -> usize {
    expected.iter().zip(actual.iter())
        .filter(|(&e,&g)| e.to_bits() != g.to_bits())
        .count()
}

#[test]
fn test_device_gpu_scale_matches_cpu() {
    // odd length (partial final block) and a scale that is not a power of two, so every
    // multiplication / division exercises real round-to-nearest.
    const NS: usize = 997;
    const BATCH: usize = 4;

    let alloc:&A = &SHARED_MEMORY_POOL;

    let device_gpu = DeviceGpu::<A>::new(alloc).unwrap();

    let source: Vec<f32> = (0..NS * BATCH).map(|i| {
        let seed = (i as u32).wrapping_mul(2654435761);
        ((seed >> 8) as f32) / 8388608.0 - 1.5
    }).collect();

    let scale: f32 = 0.371_093_75;

    let mut d_input = CudaTensor1dPtr::<f32,A,NS>::new(alloc).unwrap();
    d_input.memcpy(source[..NS].as_ptr(), NS).unwrap();

    let scaling_out = <DeviceGpu<A> as DeviceScale<f32,CudaTensor1dPtr<f32,A,NS>,NS>>
        ::scaling(&device_gpu,scale,&d_input).unwrap();

    let gpu_scale = scaling_out.read_to_vec().unwrap();
    let expected_scale: Vec<f32> = source[..NS].iter().map(|&x| x * scale).collect();
    assert_eq!(0,assert_f32_bits_eq(&expected_scale,&gpu_scale),"gpu scaling mismatch");

    let inv_out = <DeviceGpu<A> as DeviceScale<f32,CudaTensor1dPtr<f32,A,NS>,NS>>
        ::inverse_scaling(&device_gpu,scale,&d_input).unwrap();

    let gpu_inv = inv_out.read_to_vec().unwrap();
    let expected_inv: Vec<f32> = source[..NS].iter().map(|&x| x / scale).collect();
    assert_eq!(0,assert_f32_bits_eq(&expected_inv,&gpu_inv),"gpu inverse scaling mismatch");

    // identity must be a bit exact device-to-device clone.
    let id_out = <DeviceGpu<A> as DeviceScale<f32,CudaTensor1dPtr<f32,A,NS>,NS>>
        ::identity(&device_gpu,&d_input).unwrap();

    let gpu_id = id_out.read_to_vec().unwrap();
    assert_eq!(0,assert_f32_bits_eq(&source[..NS],&gpu_id),"gpu identity mismatch");

    // batch variants over the whole CudaVec buffer.
    let mut d_batch = CudaVec::<f32,CudaTensor1dPtr<f32,A,NS>,A>::new(BATCH,alloc).unwrap();
    {
        let mut ptr = d_batch.as_cuda_mut_ptr();
        ptr.memcpy(source.as_ptr(),source.len()).unwrap();
    }

    let batch_out = <DeviceGpu<A> as DeviceScale<f32,CudaTensor1dPtr<f32,A,NS>,NS>>
        ::batch_scaling(&device_gpu,scale,&d_batch).unwrap();

    let gpu_batch = batch_out.read_to_vec().unwrap();
    let expected_batch: Vec<f32> = source.iter().map(|&x| x * scale).collect();
    assert_eq!(0,assert_f32_bits_eq(&expected_batch,&gpu_batch),"gpu batch scaling mismatch");

    let batch_inv = <DeviceGpu<A> as DeviceScale<f32,CudaTensor1dPtr<f32,A,NS>,NS>>
        ::batch_inverse_scaling(&device_gpu,scale,&d_batch).unwrap();

    let gpu_batch_inv = batch_inv.read_to_vec().unwrap();
    let expected_batch_inv: Vec<f32> = source.iter().map(|&x| x / scale).collect();
    assert_eq!(0,assert_f32_bits_eq(&expected_batch_inv,&gpu_batch_inv),"gpu batch inverse scaling mismatch");

    let batch_id = <DeviceGpu<A> as DeviceScale<f32,CudaTensor1dPtr<f32,A,NS>,NS>>
        ::batch_identity(&device_gpu,&d_batch).unwrap();

    let gpu_batch_id = batch_id.read_to_vec().unwrap();
    assert_eq!(0,assert_f32_bits_eq(&source,&gpu_batch_id),"gpu batch identity mismatch");

    println!("device gpu scale f32: N={} x {} scaling/inverse/identity bit exact",NS,BATCH);
}

#[test]
fn test_device_gpu_scale_double_matches_cpu() {
    const NS: usize = 513;

    let alloc:&A = &SHARED_MEMORY_POOL;

    let device_gpu = DeviceGpu::<A>::new(alloc).unwrap();

    let source: Vec<f64> = (0..NS).map(|i| {
        let seed = (i as u64).wrapping_mul(6364136223846793005);
        ((seed >> 21) as f64) / 2097152.0 - 1.5
    }).collect();

    let scale: f64 = 0.093_710_937_5;

    let mut d_input = CudaTensor1dPtr::<f64,A,NS>::new(alloc).unwrap();
    d_input.memcpy(source.as_ptr(), NS).unwrap();

    let scaling_out = <DeviceGpu<A> as DeviceScale<f64,CudaTensor1dPtr<f64,A,NS>,NS>>
        ::scaling(&device_gpu,scale,&d_input).unwrap();

    let gpu_scale = scaling_out.read_to_vec().unwrap();
    let mismatch = source.iter().zip(gpu_scale.iter())
        .filter(|(&x,&g)| (x * scale).to_bits() != g.to_bits())
        .count();
    assert_eq!(0,mismatch,"gpu f64 scaling bit mismatch");

    let inv_out = <DeviceGpu<A> as DeviceScale<f64,CudaTensor1dPtr<f64,A,NS>,NS>>
        ::inverse_scaling(&device_gpu,scale,&d_input).unwrap();

    let gpu_inv = inv_out.read_to_vec().unwrap();
    let mismatch = source.iter().zip(gpu_inv.iter())
        .filter(|(&x,&g)| (x / scale).to_bits() != g.to_bits())
        .count();
    assert_eq!(0,mismatch,"gpu f64 inverse scaling bit mismatch");

    println!("device gpu scale f64: N={} scaling/inverse bit exact",NS);
}
