extern crate nncombinator;

use nncombinator::cuda::{AsCudaMutPtr, CudaTensor1dPtr, CudaVec, ReadMemory, WriteMemory};
use nncombinator::cuda::allocator::{DeviceAlloc, MemoryPoolAllocator};
use nncombinator::device::bridge::DeviceBridge;
use nncombinator::device::DeviceGpu;
use crate::common::SHARED_MEMORY_POOL;

type A = MemoryPoolAllocator<DeviceAlloc>;

fn assert_f32_bits_eq(expected:&[f32], actual:&[f32]) -> usize {
    expected.iter().zip(actual.iter())
        .filter(|(&e,&g)| e.to_bits() != g.to_bits())
        .count()
}

#[test]
fn test_device_gpu_bridge_i8_f32_matches_cpu() {
    // Plan A boundary: i8 flows between layers, the bridge widens to f32 on forward and
    // returns through a round-half-away + symmetric clamp cast on backward. Scaling is never
    // part of the bridge. The source pattern covers both int8 edges (-128 / 127).
    const NB: usize = 601;
    const BATCH: usize = 5;

    let alloc:&A = &SHARED_MEMORY_POOL;

    let device_gpu = DeviceGpu::<A>::new(alloc).unwrap();

    let source: Vec<i8> = (0..NB).map(|i| (((i * 37) % 256 - 128) as i32) as i8).collect();

    let mut d_i8 = CudaTensor1dPtr::<i8,A,NB>::new(alloc).unwrap();
    d_i8.memcpy(source.as_ptr(), NB).unwrap();

    let d_f32 = <DeviceGpu<A> as DeviceBridge<f32,i8,CudaTensor1dPtr<i8,A,NB>,CudaTensor1dPtr<f32,A,NB>>>
        ::bridge_forward(&device_gpu,&d_i8).unwrap();

    let gpu_out = d_f32.read_to_vec().unwrap();
    let expected: Vec<f32> = source.iter().map(|&q| q as f32).collect();
    assert_eq!(0,assert_f32_bits_eq(&expected,&gpu_out),"bridge i8->f32 forward bit mismatch");

    // exact widening then round+clamp must return the original bytes (identity through the pair),
    // EXCEPT for -128: the clamp is symmetric to +-W::max_value() exactly like the CPU reference,
    // so requantizing can never recreate the asymmetric negative edge and it collapses to -127.
    let d_back = <DeviceGpu<A> as DeviceBridge<f32,i8,CudaTensor1dPtr<i8,A,NB>,CudaTensor1dPtr<f32,A,NB>>>
        ::bridge_backward(&device_gpu,&d_f32).unwrap();

    let gpu_back = d_back.read_to_vec().unwrap();
    let expected_back: Vec<i8> = source.iter().map(|&q| q.clamp(-127,127)).collect();
    assert_eq!(expected_back,gpu_back,"bridge i8->f32 backward roundtrip mismatch");

    // backward over values that actually need rounding and clamping on the way back to int8.
    let wide: Vec<f32> = (0..NB).map(|i| {
        let base = ((i % 64) as f32) * 4.0 - 127.5;
        let jitter = match i % 3 {
            0 => 0.0,
            1 => 0.25,
            _ => -0.75,
        };
        let spike = if i % 89 == 0 {
            500.0
        } else if i % 89 == 44 {
            -500.0
        } else {
            0.0
        };
        base + jitter + spike
    }).collect();

    let mut d_wide = CudaTensor1dPtr::<f32,A,NB>::new(alloc).unwrap();
    d_wide.memcpy(wide.as_ptr(), NB).unwrap();

    let d_q = <DeviceGpu<A> as DeviceBridge<f32,i8,CudaTensor1dPtr<i8,A,NB>,CudaTensor1dPtr<f32,A,NB>>>
        ::bridge_backward(&device_gpu,&d_wide).unwrap();

    let gpu_q = d_q.read_to_vec().unwrap();
    let expected_q: Vec<i8> = wide.iter().map(|&v| v.round().clamp(-127.0,127.0) as i8).collect();
    assert_eq!(expected_q,gpu_q,"bridge f32->i8 backward cast mismatch");

    // batch direction over the whole CudaVec buffer (contiguous [BATCH][NB]).
    let source_b: Vec<i8> = (0..NB * BATCH).map(|i| (((i * 101) % 256 - 128) as i32) as i8).collect();

    let mut d_batch = CudaVec::<i8,CudaTensor1dPtr<i8,A,NB>,A>::new(BATCH,alloc).unwrap();
    {
        let mut ptr = d_batch.as_cuda_mut_ptr();
        ptr.memcpy(source_b.as_ptr(),source_b.len()).unwrap();
    }

    let d_f32b = <DeviceGpu<A> as DeviceBridge<f32,i8,CudaTensor1dPtr<i8,A,NB>,CudaTensor1dPtr<f32,A,NB>>>
        ::batch_bridge_forward(&device_gpu,&d_batch).unwrap();

    let gpu_b = d_f32b.read_to_vec().unwrap();
    let expected_b: Vec<f32> = source_b.iter().map(|&q| q as f32).collect();
    assert_eq!(0,assert_f32_bits_eq(&expected_b,&gpu_b),"bridge batch i8->f32 forward bit mismatch");

    println!("device gpu bridge i8<->f32: N={} x {} exact (widening + round/clamp backward)",NB,BATCH);
}

#[test]
fn test_device_gpu_bridge_mirror_f32_i8_matches_cpu() {
    // Mirror pair: PI = f32 tensor, CI = i8 tensor. forward narrows (round-half-away + clamp),
    // backward widens exactly.
    const NB: usize = 419;

    let alloc:&A = &SHARED_MEMORY_POOL;

    let device_gpu = DeviceGpu::<A>::new(alloc).unwrap();

    let wide: Vec<f32> = (0..NB).map(|i| {
        let base = ((i % 64) as f32) * 4.0 - 127.5;
        let spike = if i % 97 == 0 {
            900.0
        } else if i % 97 == 48 {
            -900.0
        } else {
            0.0
        };
        base + spike
    }).collect();

    let mut d_f32 = CudaTensor1dPtr::<f32,A,NB>::new(alloc).unwrap();
    d_f32.memcpy(wide.as_ptr(), NB).unwrap();

    let d_i8 = <DeviceGpu<A> as DeviceBridge<f32,f32,CudaTensor1dPtr<f32,A,NB>,CudaTensor1dPtr<i8,A,NB>>>
        ::bridge_forward(&device_gpu,&d_f32).unwrap();

    let gpu_q = d_i8.read_to_vec().unwrap();
    let expected_q: Vec<i8> = wide.iter().map(|&v| v.round().clamp(-127.0,127.0) as i8).collect();
    assert_eq!(expected_q,gpu_q,"mirror bridge f32->i8 forward cast mismatch");

    let d_back = <DeviceGpu<A> as DeviceBridge<f32,f32,CudaTensor1dPtr<f32,A,NB>,CudaTensor1dPtr<i8,A,NB>>>
        ::bridge_backward(&device_gpu,&d_i8).unwrap();

    let gpu_back = d_back.read_to_vec().unwrap();
    let expected: Vec<f32> = expected_q.iter().map(|&q| q as f32).collect();
    assert_eq!(0,assert_f32_bits_eq(&expected,&gpu_back),"mirror bridge i8->f32 backward bit mismatch");

    println!("device gpu bridge mirror f32<->i8: N={} exact",NB);
}

#[test]
fn test_device_gpu_bridge_int16_f32_matches_cpu() {
    // int16 boundary with clamp limit 32767; source pattern covers both int16 edges.
    const NB: usize = 1027;

    let alloc:&A = &SHARED_MEMORY_POOL;

    let device_gpu = DeviceGpu::<A>::new(alloc).unwrap();

    let source: Vec<i16> = (0..NB).map(|i| {
        (((i * 4919) % 65536) as i32 - 32768) as i16
    }).collect();

    let mut d_i16 = CudaTensor1dPtr::<i16,A,NB>::new(alloc).unwrap();
    d_i16.memcpy(source.as_ptr(), NB).unwrap();

    let d_f32 = <DeviceGpu<A> as DeviceBridge<f32,i8,CudaTensor1dPtr<i16,A,NB>,CudaTensor1dPtr<f32,A,NB>>>
        ::bridge_forward(&device_gpu,&d_i16).unwrap();

    let gpu_out = d_f32.read_to_vec().unwrap();
    let expected: Vec<f32> = source.iter().map(|&q| q as f32).collect();
    assert_eq!(0,assert_f32_bits_eq(&expected,&gpu_out),"bridge i16->f32 forward bit mismatch");

    // backward with values beyond the int16 range and half-way fractions.
    let wide: Vec<f32> = (0..NB).map(|i| {
        let base = ((i % 512) as f32) * 128.0 - 32767.5;
        let spike = if i % 97 == 0 {
            12000.0
        } else if i % 97 == 48 {
            -12000.5
        } else {
            0.0
        };
        base + spike
    }).collect();

    let mut d_wide = CudaTensor1dPtr::<f32,A,NB>::new(alloc).unwrap();
    d_wide.memcpy(wide.as_ptr(), NB).unwrap();

    let d_q = <DeviceGpu<A> as DeviceBridge<f32,i8,CudaTensor1dPtr<i16,A,NB>,CudaTensor1dPtr<f32,A,NB>>>
        ::bridge_backward(&device_gpu,&d_wide).unwrap();

    let gpu_q = d_q.read_to_vec().unwrap();
    let expected_q: Vec<i16> = wide.iter().map(|&v| v.round().clamp(-32767.0,32767.0) as i16).collect();
    assert_eq!(expected_q,gpu_q,"bridge f32->i16 backward cast mismatch");

    println!("device gpu bridge i16<->f32: N={} exact (widening + round/clamp backward)",NB);
}
