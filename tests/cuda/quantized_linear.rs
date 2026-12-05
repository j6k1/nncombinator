extern crate nncombinator;

use nncombinator::arr::{Arr, Arr2, ColumnMajorArr2};
use nncombinator::cuda::{AsCudaMutPtr, CudaTensor1dPtr, CudaTensor2dPtr, CudaVec, ReadMemory, WriteMemory};
use nncombinator::cuda::allocator::{DeviceAlloc, MemoryPoolAllocator};
use nncombinator::device::linear::{DeviceQuantizedLinear, DeviceQuantizedLinearEvaluation, DeviceQuantizedLinearQuantization};
use nncombinator::device::{DeviceCpu, DeviceGpu};
use nncombinator::mem::AsRawSlice;
use crate::common::SHARED_MEMORY_POOL;

type A = MemoryPoolAllocator<DeviceAlloc>;

const NI: usize = 32;
const NO: usize = 97;
const BATCH: usize = 6;

fn weight(i:usize,o:usize) -> f32 {
    ((((i * 31 + o * 17) % 29) as f32) - 14.0) * 0.11
}

fn bias(o:usize) -> f32 {
    (((o * 13) % 7) as f32 - 3.0) * 0.4
}

// deterministic, sign-incoherent int8 activations (|qin| <= 64)
fn quantized_input(i:usize) -> i8 {
    let t = ((i * 11) % 9) as i32 - 4;
    let s = if ((i * 37) / 9) % 2 == 0 { 1 } else { -1 };

    (t * s * 4) as i8
}

/// host port of the CPU quantization() formula, qunits kept ROW-major here
fn quant_reference(units:&[f32], bias:&[f32], input_scale:f32, input_max:f32) -> (f32,usize,f32,f32,Vec<i8>,Vec<i8>) {
    let w_max = units.iter().fold(0.0f32, |acc,&w| acc.max(w.abs()));

    let scale = w_max / i8::MAX as f32;

    let qunits: Vec<i8> = units.iter()
        .map(|&w| (w / scale).round().clamp(-i8::MAX as f32,i8::MAX as f32) as i8)
        .collect();

    let qbias: Vec<i8> = bias.iter()
        .map(|&b| (b / scale).round().clamp(-i8::MAX as f32,i8::MAX as f32) as i8)
        .collect();

    let mut raw_next_input_max = 0.0f32;

    for o in 0..NO {
        let ws = (0..NI).fold(0.0f32, |acc,i| acc + qunits[i * NO + o].abs() as f32) / (NI as f32).sqrt();

        let o_raw = ws * input_max + qbias[o].abs() as f32;

        if o_raw > raw_next_input_max {
            raw_next_input_max = o_raw;
        }
    }

    let shift = (raw_next_input_max / i8::MAX as f32).max(1.0).log2().ceil() as usize;

    let next_input_max = raw_next_input_max / (1usize << shift) as f32;

    let scale = input_scale / scale / (1usize << shift) as f32;

    (1. / scale,shift,scale,next_input_max,qunits,qbias)
}

fn forward_reference(qin:&[i8], qunits_row:&[i8], qbias:&[i8], shift:usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(NO);

    for o in 0..NO {
        let mut acc:i32 = 0;

        for i in 0..NI {
            acc += qin[i] as i32 * qunits_row[i * NO + o] as i32;
        }

        acc += qbias[o] as i32;

        let shifted = acc >> shift;

        assert!(shifted >= -127 && shifted <= 127,
                "test data overflow: out[{}] = {} exceeds the int8 range (shift={})",o,shifted,shift);

        out.push(shifted as i8);
    }

    out
}

/// generalized host port of quantization() for arbitrary dims (used by the large-magnitude case)
fn quant_reference_g(units:&[f32], bias:&[f32], input_scale:f32, input_max:f32, ni:usize, no:usize) -> (f32,usize,f32,f32,Vec<i8>,Vec<i8>) {
    let w_max = units.iter().fold(0.0f32, |acc,&w| acc.max(w.abs()));

    let scale = w_max / i8::MAX as f32;

    let qunits: Vec<i8> = units.iter()
        .map(|&w| (w / scale).round().clamp(-i8::MAX as f32,i8::MAX as f32) as i8)
        .collect();

    let qbias: Vec<i8> = bias.iter()
        .map(|&b| (b / scale).round().clamp(-i8::MAX as f32,i8::MAX as f32) as i8)
        .collect();

    let mut raw_next_input_max = 0.0f32;

    for o in 0..no {
        let ws = (0..ni).fold(0.0f32, |acc,i| acc + qunits[i * no + o].abs() as f32) / (ni as f32).sqrt();

        let o_raw = ws * input_max + qbias[o].abs() as f32;

        if o_raw > raw_next_input_max {
            raw_next_input_max = o_raw;
        }
    }

    let shift = (raw_next_input_max / i8::MAX as f32).max(1.0).log2().ceil() as usize;

    let next_input_max = raw_next_input_max / (1usize << shift) as f32;

    let scale = input_scale / scale / (1usize << shift) as f32;

    (1. / scale,shift,scale,next_input_max,qunits,qbias)
}

/// saturating reference forward (the kernel clamps to [-128,127] instead of wrapping) for dims beyond the consts above
fn forward_reference_g(qin:&[i8], qunits_row:&[i8], qbias:&[i8], shift:usize, ni:usize, no:usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(no);

    for o in 0..no {
        let mut acc:i32 = 0;

        for i in 0..ni {
            acc += qin[i] as i32 * qunits_row[i * no + o] as i32;
        }

        acc += qbias[o] as i32;

        let shifted = acc >> shift;

        out.push(shifted.clamp(-128,127) as i8);
    }

    out
}

#[test]
fn test_device_gpu_quantized_linear_quantization_matches_cpu() {
    // device-level trait check: one cooperative launch + host-side formula completion must equal
    // DeviceCpu::quantization bit for bit (the CPU returns qunits column-major, GPU keeps rows).
    let alloc:&A = &SHARED_MEMORY_POOL;

    let cpu = DeviceCpu::new().unwrap();
    let device_gpu = DeviceGpu::<A>::new(alloc).unwrap();

    let units: Vec<f32> = (0..NI * NO).map(|k| weight(k / NO,k % NO)).collect();
    let bias: Vec<f32> = (0..NO).map(bias).collect();

    let input_scale = 0.5f32;
    // synthetic prediction bound: large enough that the quantization formula picks a shift
    // under which all forward outputs of this data set provably fit into int8 (see sim)
    let input_max = 64.0f32;

    let mut d_units = CudaTensor2dPtr::<f32,A,NI,NO>::new(alloc).unwrap();
    d_units.memcpy(units.as_ptr(),NI * NO).unwrap();

    let mut d_bias = CudaTensor1dPtr::<f32,A,NO>::new(alloc).unwrap();
    d_bias.memcpy(bias.as_ptr(),NO).unwrap();

    let (inv_scale_g,shift_g,scale_g,nim_g,qunits_g,qbias_g) =
        <DeviceGpu<A> as DeviceQuantizedLinearQuantization<i8,i8,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,CudaTensor1dPtr<i8,A,NI>,NI,NO>>
            ::quantization(&device_gpu,&d_units,&d_bias,input_scale,input_max).unwrap();

    // reference 1: the real DeviceCpu implementation of the same trait
    let units_arr = Arr2::<f32,NI,NO>::try_from(units.clone()).unwrap();
    let bias_arr = Arr::<f32,NO>::try_from(bias.clone()).unwrap();

    let (inv_scale_c,shift_c,scale_c,nim_c,qunits_c,qbias_c) =
        <DeviceCpu as DeviceQuantizedLinearQuantization<i8,i8,Arr2<f32,NI,NO>,Arr<f32,NO>,Arr<i8,NI>,NI,NO>>
            ::quantization(&cpu,&units_arr,&bias_arr,input_scale,input_max).unwrap();

    assert_eq!(inv_scale_c.to_bits(),inv_scale_g.to_bits(),"quantization inverse scale bit mismatch");
    assert_eq!(shift_c,shift_g,"quantization shift mismatch");
    assert_eq!(scale_c.to_bits(),scale_g.to_bits(),"quantization scale bit mismatch");
    assert_eq!(nim_c.to_bits(),nim_g.to_bits(),"quantization next_input_max bit mismatch");

    // reference 2: independent host port of the formula (also pins the row-major layout)
    let (inv_scale_r,shift_r,scale_r,nim_r,qunits_r,qbias_r) = quant_reference(&units,&bias,input_scale,input_max);

    assert_eq!(inv_scale_r.to_bits(),inv_scale_g.to_bits(),"quantization inverse scale (host port) bit mismatch");
    assert_eq!(shift_r,shift_g,"quantization shift (host port) mismatch");
    assert_eq!(scale_r.to_bits(),scale_g.to_bits(),"quantization scale (host port) bit mismatch");
    assert_eq!(nim_r.to_bits(),nim_g.to_bits(),"quantization next_input_max (host port) bit mismatch");

    let gpu_qunits = qunits_g.read_to_vec().unwrap();
    let gpu_qbias = qbias_g.read_to_vec().unwrap();

    // CPU qunits are ColumnMajorArr2: cpu_raw[o * NI + i] == row_major[i * NO + o] == gpu_raw[i * NO + o]
    let mut transposed = Vec::with_capacity(NI * NO);

    for i in 0..NI {
        for o in 0..NO {
            transposed.push(qunits_c.as_raw_slice()[o * NI + i]);
        }
    }

    assert_eq!(qunits_r,transposed,"cpu column-major vs host port (sanity)");

    assert_eq!(transposed,gpu_qunits,"quantized units (GPU row-major) mismatch vs CPU");
    assert_eq!(qunits_r,gpu_qunits,"quantized units (GPU) mismatch vs host port");
    assert_eq!(qbias_c.as_raw_slice().to_vec(),gpu_qbias,"quantized bias mismatch");
    assert_eq!(qbias_r,gpu_qbias,"quantized bias mismatch vs host port");

    println!("device gpu quantization: {}x{} inv={} shift={} scale={} next_input_max={} exact",
             NI,NO,inv_scale_g,shift_g,scale_g,nim_g);
}

#[test]
fn test_device_gpu_quantized_linear_forward_matches_cpu() {
    // quantize on the GPU, then run the int8 WMMA forward through the Evaluation trait;
    // must match DeviceCpu::forward_linear byte for byte (data kept in range so the kernel's
    // saturation and the CPU `as` cast coincide).
    let alloc:&A = &SHARED_MEMORY_POOL;

    let cpu = DeviceCpu::new().unwrap();
    let device_gpu = DeviceGpu::<A>::new(alloc).unwrap();

    let units: Vec<f32> = (0..NI * NO).map(|k| weight(k / NO,k % NO)).collect();
    let bias: Vec<f32> = (0..NO).map(bias).collect();

    let mut d_units = CudaTensor2dPtr::<f32,A,NI,NO>::new(alloc).unwrap();
    d_units.memcpy(units.as_ptr(),NI * NO).unwrap();

    let mut d_bias = CudaTensor1dPtr::<f32,A,NO>::new(alloc).unwrap();
    d_bias.memcpy(bias.as_ptr(),NO).unwrap();

    let (_,shift,_,_,qunits,qbias) =
        <DeviceGpu<A> as DeviceQuantizedLinearQuantization<i8,i8,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,CudaTensor1dPtr<i8,A,NI>,NI,NO>>
            ::quantization(&device_gpu,&d_units,&d_bias,0.5,64.0).unwrap();

    let qunits_row = qunits.read_to_vec().unwrap();
    let qbias_vec = qbias.read_to_vec().unwrap();

    // quantized activations for both devices (identical byte source)
    let in_ref: Vec<i8> = (0..NI).map(quantized_input).collect();

    let expected = forward_reference(&in_ref,&qunits_row,&qbias_vec,shift);

    // CPU reference through the real trait implementation
    let qunits_arr = Arr2::<i8,NI,NO>::try_from(qunits_row.clone()).unwrap();
    let qunits_col: ColumnMajorArr2<i8,NI,NO> = qunits_arr.to_column_major();
    let qbias_arr = Arr::<i8,NO>::try_from(qbias_vec.clone()).unwrap();
    let in_arr = Arr::<i8,NI>::try_from(in_ref.clone()).unwrap();

    let out_cpu = <DeviceCpu as DeviceQuantizedLinearEvaluation<i8,i8,ColumnMajorArr2<i8,NI,NO>,Arr<i8,NO>,Arr<i8,NI>,NI,NO>>
        ::forward_linear(&cpu,shift,&qbias_arr,&qunits_col,&in_arr).unwrap();

    assert_eq!(expected,out_cpu.as_raw_slice().to_vec(),"CPU trait forward vs host port mismatch (sanity)");

    // GPU forward through the Evaluation trait
    let mut d_in = CudaTensor1dPtr::<i8,A,NI>::new(alloc).unwrap();
    d_in.memcpy(in_ref.as_ptr(),NI).unwrap();

    let out_gpu = <DeviceGpu<A> as DeviceQuantizedLinearEvaluation<i8,i8,CudaTensor2dPtr<i8,A,NI,NO>,CudaTensor1dPtr<i8,A,NO>,CudaTensor1dPtr<i8,A,NI>,NI,NO>>
        ::forward_linear(&device_gpu,shift,&qbias,&qunits,&d_in).unwrap();

    assert_eq!(expected,out_gpu.read_to_vec().unwrap(),"GPU quantized forward mismatch vs CPU reference");

    println!("device gpu quantized forward: {}x{} shift={} exact (int8 WMMA vs cpu)",NI,NO,shift);
}

#[test]
fn test_device_gpu_quantized_linear_batch_forward_matches_cpu() {
    // mini-batch int8 forward through the DeviceQuantizedLinear umbrella trait.
    let alloc:&A = &SHARED_MEMORY_POOL;

    let device_gpu = DeviceGpu::<A>::new(alloc).unwrap();

    let units: Vec<f32> = (0..NI * NO).map(|k| weight(k / NO,k % NO)).collect();
    let bias: Vec<f32> = (0..NO).map(bias).collect();

    let mut d_units = CudaTensor2dPtr::<f32,A,NI,NO>::new(alloc).unwrap();
    d_units.memcpy(units.as_ptr(),NI * NO).unwrap();

    let mut d_bias = CudaTensor1dPtr::<f32,A,NO>::new(alloc).unwrap();
    d_bias.memcpy(bias.as_ptr(),NO).unwrap();

    let (_,shift,_,_,qunits,qbias) =
        <DeviceGpu<A> as DeviceQuantizedLinearQuantization<i8,i8,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,CudaTensor1dPtr<i8,A,NI>,NI,NO>>
            ::quantization(&device_gpu,&d_units,&d_bias,0.5,64.0).unwrap();

    let qunits_row = qunits.read_to_vec().unwrap();
    let qbias_vec = qbias.read_to_vec().unwrap();

    // every batch row is a different slice of the input pattern (shifted start keeps rows distinct)
    let mut batch_ref = Vec::with_capacity(NI * BATCH);

    for b in 0..BATCH {
        for i in 0..NI {
            batch_ref.push(quantized_input((i + b * 5) % NI));
        }
    }

    let mut expected = Vec::with_capacity(NO * BATCH);

    for b in 0..BATCH {
        expected.extend_from_slice(&forward_reference(&batch_ref[b * NI..(b + 1) * NI],&qunits_row,&qbias_vec,shift));
    }

    let mut d_batch = CudaVec::<i8,CudaTensor1dPtr<i8,A,NI>,A>::new(BATCH,alloc).unwrap();
    {
        let mut ptr = d_batch.as_cuda_mut_ptr();
        ptr.memcpy(batch_ref.as_ptr(),batch_ref.len()).unwrap();
    }

    let out_gpu = <DeviceGpu<A> as DeviceQuantizedLinear<i8,i8,CudaTensor2dPtr<f32,A,NI,NO>,CudaTensor1dPtr<f32,A,NO>,CudaTensor1dPtr<i8,A,NI>,NI,NO>>
        ::batch_forward_linear(&device_gpu,shift,&qbias,&qunits,&d_batch).unwrap();

    assert_eq!(expected,out_gpu.read_to_vec().unwrap(),"GPU quantized batch forward mismatch vs CPU reference");

    println!("device gpu quantized batch forward: {} rows x {}x{} shift={} exact",BATCH,NI,NO,shift);
}

#[test]
fn test_device_gpu_quantized_linear_batch_forward_e2e_magnitudes() {
    // same data regime as the end-to-end training net (inputs around +-100 in i8, weights
    // ~N(0,sqrt(2/64)), 32 rows): verifies quantization(), batch WMMA forward and saturation
    // at those magnitudes agree with an independent saturating host port.
    const NI2: usize = 64;
    const NO2: usize = 48;
    const B2: usize = 32;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545F4914F6CDD1D)
        }
        fn signed(&mut self, span: i32) -> i32 {
            (self.next() % ((span * 2 + 1) as u64)) as i32 - span
        }
    }

    let alloc:&A = &SHARED_MEMORY_POOL;

    let device_gpu = DeviceGpu::<A>::new(alloc).unwrap();

    let mut rng = Lcg(0xB592_9B71_BB8C_DF63);

    // weights ~ +-0.18 like N(0, sqrt(2/64)); bias zero (matches the E2E init closure)
    let units: Vec<f32> = (0..NI2 * NO2).map(|_| rng.signed(180) as f32 / 1000.0).collect();
    let bias: Vec<f32> = vec![0.0;NO2];

    // class-mean-like dense inputs: per-row base pattern in +-100 plus +-14 noise, clamped to i8
    let mut batch_ref = Vec::with_capacity(NI2 * B2);

    for _b in 0..B2 {
        let base: Vec<i32> = (0..NI2).map(|_| rng.signed(100)).collect();
        for j in 0..NI2 {
            batch_ref.push((base[j] + rng.signed(14)).clamp(-127,127) as i8);
        }
    }

    let mut d_units = CudaTensor2dPtr::<f32,A,NI2,NO2>::new(alloc).unwrap();
    d_units.memcpy(units.as_ptr(),NI2 * NO2).unwrap();

    let mut d_bias = CudaTensor1dPtr::<f32,A,NO2>::new(alloc).unwrap();
    d_bias.memcpy(bias.as_ptr(),NO2).unwrap();

    // same input_scale/input_max the QuantizedInputLayer feeds (scale 1.0, M=127)
    let (_,shift,scale,nim,qunits,qbias) =
        <DeviceGpu<A> as DeviceQuantizedLinearQuantization<i8,i8,CudaTensor2dPtr<f32,A,NI2,NO2>,CudaTensor1dPtr<f32,A,NO2>,CudaTensor1dPtr<i8,A,NI2>,NI2,NO2>>
            ::quantization(&device_gpu,&d_units,&d_bias,1.0,127.0).unwrap();

    let qunits_row = qunits.read_to_vec().unwrap();
    let qbias_vec = qbias.read_to_vec().unwrap();

    let (shift_r,scale_r,nim_r,qunits_r,qbias_r) = {
        let (i,sh,sc,nm,q,qb) = quant_reference_g(&units,&bias,1.0,127.0,NI2,NO2);
        let _ = i;
        (sh,sc,nm,q,qb)
    };

    assert_eq!(shift_r,shift,"quantization shift mismatch at e2e magnitudes");
    assert_eq!(scale_r.to_bits(),scale.to_bits(),"quantization scale mismatch at e2e magnitudes");
    assert_eq!(nim_r.to_bits(),nim.to_bits(),"next_input_max mismatch at e2e magnitudes");
    assert_eq!(qunits_r,qunits_row,"qunits mismatch at e2e magnitudes");

    let mut expected = Vec::with_capacity(NO2 * B2);

    for b in 0..B2 {
        expected.extend_from_slice(&forward_reference_g(&batch_ref[b * NI2..(b + 1) * NI2],&qunits_row,&qbias_vec,shift,NI2,NO2));
    }

    let mut d_batch = CudaVec::<i8,CudaTensor1dPtr<i8,A,NI2>,A>::new(B2,alloc).unwrap();
    {
        let mut ptr = d_batch.as_cuda_mut_ptr();
        ptr.memcpy(batch_ref.as_ptr(),batch_ref.len()).unwrap();
    }

    let out_gpu = <DeviceGpu<A> as DeviceQuantizedLinear<i8,i8,CudaTensor2dPtr<f32,A,NI2,NO2>,CudaTensor1dPtr<f32,A,NO2>,CudaTensor1dPtr<i8,A,NI2>,NI2,NO2>>
        ::batch_forward_linear(&device_gpu,shift,&qbias,&qunits,&d_batch).unwrap();

    let got = out_gpu.read_to_vec().unwrap();

    let zeros = got.iter().filter(|&&v| v == 0).count();
    let sat = got.iter().filter(|&&v| v == 127 || v == -128).count();

    println!("e2e magnitude batch forward: {} rows x {}x{} shift={} scale={scale} zeros={zeros} saturated={}",B2,NI2,NO2,shift,sat);

    assert_eq!(expected,got,"GPU quantized batch forward mismatch vs saturating host port at e2e magnitudes");
}
