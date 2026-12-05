extern crate nncombinator;
extern crate rand;

use nncombinator::arr::{Arr, Arr2, IntoConverter, SerializedVec};
use nncombinator::cuda::{CudaTensor1dPtr, CudaTensor1dPtrView, CudaTensor2dPtr, CudaVec, CudaVecView, ReadMemory, WriteMemory, Kernel, AsCudaMutPtr, AsCudaView};
use nncombinator::cuda::allocator::{DeviceAlloc, MemoryPoolAllocator};
use nncombinator::cuda::kernel::device::{ForwardLinearBatch, ForwardLinearBatchArgs, BackwardLinearBatch, BackwardLinearBatchArgs, LinearGradientBatch, LinearGradientBatchArgs, ReduceLinearBatchArgs, ReduceLinearBatch, ForwardQuantizedLinearBatch, ForwardQuantizedLinearBatchArgs, ForwardQuantizedLinear, ForwardQuantizedLinearArgs};
use nncombinator::cuda::kernel::quantization::{DequantizingScalar, DequantizingScalarArgs, QuantizingLinearLayer, QuantizingLinearLayerArgs, QuantizingScalar, QuantizingScalarArgs};
use nncombinator::cuda::kernel::activation::{ActivationBackwardArgs, ActivationBatchBackwardArgs, ActivationBatchForwardArgs, ActivationForwardArgs, ReLuBackward, ReLuBatchBackward, ReLuBatchForward, ReLuForward};
use nncombinator::cuda::CooperativeKernel;
use nncombinator::device::{DeviceCpu, DeviceReduce};
use rand::Rng;
use nncombinator::device::linear::DeviceLinear;
use crate::common::SHARED_MEMORY_POOL;
use crate::common::gen_inputs;
use crate::common::approx_eq_slice;
use crate::common::upload_inputs_to_device;
use std::convert::TryFrom;
use nncombinator::layer::BatchSize;

const NI: usize = 500;
const NO: usize = 600;
const BATCH: usize = 400;

type A = MemoryPoolAllocator<DeviceAlloc>;

#[test]
fn test_kernel_forward_linear_batch_matches_cpu() {
    let device = DeviceCpu::new().unwrap();

    let (bias,units,inputs) = gen_inputs();

    // CPU result
    let cpu_out = device.batch_forward_linear(&bias,&units,&inputs).unwrap();

    // GPU kernel
    let alloc: &A = &SHARED_MEMORY_POOL;

    let (d_bias,d_units,d_inputs) = upload_inputs_to_device::<A>(alloc,&bias,&units,&inputs);

    // Prepare output buffer (zero-init required)
    let d_output = CudaVec::<f64,CudaTensor1dPtr<f64,A,NO>,A>::new(BATCH,alloc).unwrap();

    // Build args
    let d_inputs = &d_inputs;
    let conv = d_inputs.as_cuda_view().into_converter();
    let input_view = CudaVecView::<f64,CudaTensor1dPtrView<f64,NI>>::try_from(conv).unwrap();
    let mut args = ForwardLinearBatchArgs::<'_,f64,A,NI,NO>::new(&input_view,&d_units,&d_bias,d_output,BATCH);

    let mut kernel = ForwardLinearBatch::<'_,f64,A,NI,NO>::new();
    kernel.launch(&mut args).unwrap();

    let gpu_out = args.output.read_to_vec_with_size(BATCH * NO).unwrap();

    // Flatten CPU output
    let mut cpu_flat: Vec<f64> = Vec::with_capacity(BATCH * NO);

    for b in cpu_out.iter() {
        for &v in b.iter() {
            cpu_flat.push(v);
        }
    }

    approx_eq_slice(&gpu_out,&cpu_flat,15e-3);
}

#[test]
fn test_kernel_backward_linear_batch_matches_cpu() {
    let device = DeviceCpu::new().unwrap();

    let mut rng = rand::thread_rng();

    // units and loss (input to backward is BatchOutput i.e.,batch of Arr<NO>)
    let mut units = Arr2::<f64,NI,NO>::new();
    for i in 0..NI { for j in 0..NO { units[(i,j)] = rng.gen::<f64>(); } }

    let mut loss_host: Vec<Arr<f64,NO>> = Vec::with_capacity(BATCH);
    for _ in 0..BATCH {
        let mut v = Arr::<f64,NO>::new();
        for x in v.iter_mut() { *x = rng.gen::<f64>(); }
        loss_host.push(v);
    }
    let loss = SerializedVec::<f64,Arr<f64,NO>>::from(loss_host);

    // CPU result
    let cpu_out = device.batch_backward_linear(&units,&loss).unwrap();

    // GPU kernel setup
    let alloc: &A = &SHARED_MEMORY_POOL;

    // Upload units
    let mut flat_units: Vec<f64> = Vec::with_capacity(NI * NO);
    for i in 0..NI { for j in 0..NO { flat_units.push(units[(i,j)]); } }
    let mut d_units = CudaTensor2dPtr::<f64,A,NI,NO>::new(alloc).unwrap();
    d_units.memcpy(flat_units.as_ptr(),flat_units.len()).unwrap();

    // Upload loss batch as device CudaVec<NO>
    let mut flat_loss: Vec<f64> = Vec::with_capacity(BATCH * NO);
    for b in loss.iter() {
        for &v in b.iter() { flat_loss.push(v); }
    }
    let mut d_loss = CudaVec::<f64,CudaTensor1dPtr<f64,A,NO>,A>::new(BATCH,alloc).unwrap();
    { let mut p = d_loss.as_cuda_mut_ptr(); p.memcpy(flat_loss.as_ptr(),flat_loss.len()).unwrap(); }

    // Output buffer (zero-init required)
    let d_output = CudaVec::<f64,CudaTensor1dPtr<f64,A,NI>,A>::new(BATCH,alloc).unwrap();

    // Build args
    let loss_view = CudaVecView::<f64,CudaTensor1dPtrView<f64,NO>>::try_from(&d_loss).unwrap();
    let mut args = BackwardLinearBatchArgs::<'_,f64,A,NI,NO>::new(&loss_view,&d_units,d_output,BATCH);

    let mut kernel = BackwardLinearBatch::<'_,f64,A,NI,NO>::new();
    kernel.launch(&mut args).unwrap();

    let gpu_out = args.output.read_to_vec_with_size(BATCH * NI).unwrap();

    // Flatten CPU output
    let mut cpu_flat: Vec<f64> = Vec::with_capacity(BATCH * NI);

    for b in cpu_out.iter() {
        for &v in b.iter() {
            cpu_flat.push(v);
        }
    }

    approx_eq_slice(&gpu_out,&cpu_flat,15e-3);
}

#[test]
fn test_kernel_linear_gradient_batch_matches_cpu() {
    let device = DeviceCpu::new().unwrap();

    let mut rng = rand::thread_rng();

    // inputs and loss
    let mut inputs_host: Vec<Arr<f64,NI>> = Vec::with_capacity(BATCH);
    for _ in 0..BATCH {
        let mut v = Arr::<f64,NI>::new();
        for x in v.iter_mut() { *x = rng.gen::<f64>(); }
        inputs_host.push(v);
    }
    let inputs = SerializedVec::<f64,Arr<f64,NI>>::from(inputs_host);

    let mut loss_host: Vec<Arr<f64,NO>> = Vec::with_capacity(BATCH);
    for _ in 0..BATCH {
        let mut v = Arr::<f64,NO>::new();
        for x in v.iter_mut() { *x = rng.gen::<f64>(); }
        loss_host.push(v);
    }
    let loss = SerializedVec::<f64,Arr<f64,NO>>::from(loss_host);

    // CPU result (weight gradient)
    let cpu_grad = device.batch_backward_weight_gradient(&inputs,&loss).unwrap();

    // GPU kernel setup
    let alloc: &A = &SHARED_MEMORY_POOL;

    // Upload inputs batch
    let mut flat_inputs: Vec<f64> = Vec::with_capacity(BATCH * NI);
    for b in inputs.iter() {
        for &v in b.iter() { flat_inputs.push(v); }
    }
    let mut d_inputs = CudaVec::<f64,CudaTensor1dPtr<f64,A,NI>,A>::new(BATCH,alloc).unwrap();
    { let mut p = d_inputs.as_cuda_mut_ptr(); p.memcpy(flat_inputs.as_ptr(),flat_inputs.len()).unwrap(); }

    // Upload loss batch
    let mut flat_loss: Vec<f64> = Vec::with_capacity(BATCH * NO);
    for b in loss.iter() {
        for &v in b.iter() { flat_loss.push(v); }
    }
    let mut d_loss = CudaVec::<f64,CudaTensor1dPtr<f64,A,NO>,A>::new(BATCH,alloc).unwrap();
    { let mut p = d_loss.as_cuda_mut_ptr(); p.memcpy(flat_loss.as_ptr(),flat_loss.len()).unwrap(); }

    // Output buffer (zero-init required)
    let d_output = CudaTensor2dPtr::<f64,A,NI,NO>::with_initializer(alloc,|| 0.0f64).unwrap();

    // Build args
    let d_inputs = &d_inputs;
    let input_view_conv = d_inputs.as_cuda_view().into_converter();
    let input_view = CudaVecView::<f64,CudaTensor1dPtrView<f64,NI>>::try_from(input_view_conv).unwrap();
    let loss_view = CudaVecView::<f64,CudaTensor1dPtrView<f64,NO>>::try_from(&d_loss).unwrap();
    let mut args = LinearGradientBatchArgs::<'_,f64,A,NI,NO>::new(&loss_view,&input_view,d_output,BATCH);

    let mut kernel = LinearGradientBatch::<'_,f64,A,NI,NO>::new();
    kernel.launch(&mut args).unwrap();

    let gpu_out = args.output.read_to_vec_with_size(NI * NO).unwrap();

    let mut cpu_flat: Vec<f64> = Vec::with_capacity(BATCH * NO);
    for i in cpu_grad.iter() {
        for &v in i.iter() { cpu_flat.push(v); }
    }

    approx_eq_slice(&gpu_out,&cpu_flat,15e-3);
}
#[test]
fn test_kernel_reduce_linear_batch_matches_cpu() {
    let device = DeviceCpu::new().unwrap();

    let mut rng = rand::thread_rng();

    let input = (0..1200).map(|_| {
        let mut v = Arr::<f64,1000>::new();

        for v in v.iter_mut() {
            *v = rng.gen::<f64>();
        }

        v
    }).collect::<Vec<_>>();

    let input = SerializedVec::<f64,Arr<f64,1000>>::from(input);

    let cpu_out:Arr<f64,1000> = device.reduce(&input).unwrap();

    let input = &input;

    let allocator:&A = &SHARED_MEMORY_POOL;

    let mut input_ptr = CudaVec::<f64,CudaTensor1dPtr<f64,A,1000>,A>::new(input.size(),allocator).unwrap();

    input_ptr.memcpy(input.as_ptr(),input.size() * 1000).unwrap();

    let input_ptr = &input_ptr;

    let input_ptr = input_ptr.as_cuda_view();

    let output_ptr = CudaTensor1dPtr::<f64,A,1000>::new(allocator).unwrap();

    let mut args = ReduceLinearBatchArgs::new(&input_ptr,output_ptr,1000,input.size());

    let mut kernel = ReduceLinearBatch::<f64,A,1000>::new();

    kernel.launch(&mut args).unwrap();

    let gpu_out = args.output.read_to_vec().unwrap();

    let mut cpu_flat: Vec<f64> = Vec::with_capacity(1200 * 1000);

    for &i in cpu_out.iter() {
        cpu_flat.push(i);
    }

    approx_eq_slice(&gpu_out,&cpu_flat,2e-4);
}

/// Reference implementation of the quantized int8 forward linear kernel:
/// out[b][o] = saturate((bias[o] + sum_k in[b][k] * units[k][o]) >> shift) into [-128, 127],
/// using arithmetic right shift, exactly like `forward_linear_batch_int8` in src/kernel.cu.
fn quantized_reference(input:&[i8],units:&[i8],bias:&[i8],batch:usize,ilen:usize,olen:usize,shift:u32) -> Vec<i8> {
    let mut out = vec![0i8; batch * olen];
    for b in 0..batch {
        for o in 0..olen {
            let mut acc:i32 = bias[o] as i32;
            for k in 0..ilen {
                acc += input[b * ilen + k] as i32 * units[k * olen + o] as i32;
            }
            acc >>= shift;
            out[b * olen + o] = if acc > 127 {
                127
            } else if acc < -128 {
                -128
            } else {
                acc as i8
            };
        }
    }
    out
}

#[test]
fn test_kernel_forward_quantized_linear_batch_matches_cpu() {
    // Sizes deliberately cross the kernel's 16x16 tile boundaries in all three
    // dimensions (batch=20, input_len=20 puts the folded bias column inside the
    // second k-tile, output_len=32) and shift=6 makes many accumulators exceed
    // the int8 range so the saturating clamp path is exercised.
    const QNI: usize = 20;
    const QNO: usize = 32;
    const QBATCH: usize = 20;
    const SHIFT: usize = 6;

    let input_flat: Vec<i8> = (0..QBATCH * QNI).map(|i| {
        let b = i / QNI;
        let k = i % QNI;
        (((b * 7 + k * 5) % 201) as i32 - 100) as i8
    }).collect();

    let units_flat: Vec<i8> = (0..QNI * QNO).map(|i| {
        let k = i / QNO;
        let o = i % QNO;
        (((k * 3 + o * 11) % 193) as i32 - 96) as i8
    }).collect();

    // Bias values are deliberately far outside the int8 range before clamping:
    // the kernel folds bias into the weight tile, so they must saturate identically.
    let bias_flat: Vec<i8> = (0..QNO).map(|o| {
        let v = ((o as i32 * 101) % 4001) - 2000;
        if v > 127 { 127 } else if v < -128 { -128 } else { v as i8 }
    }).collect();

    let alloc:&A = &SHARED_MEMORY_POOL;

    let mut d_bias = CudaTensor1dPtr::<i8,A,QNO>::new(alloc).unwrap();
    d_bias.memcpy(bias_flat.as_ptr(),QNO).unwrap();

    let mut d_units = CudaTensor2dPtr::<i8,A,QNI,QNO>::new(alloc).unwrap();
    d_units.memcpy(units_flat.as_ptr(),units_flat.len()).unwrap();

    let mut d_inputs = CudaVec::<i8,CudaTensor1dPtr<i8,A,QNI>,A>::new(QBATCH,alloc).unwrap();
    {
        let mut ptr = d_inputs.as_cuda_mut_ptr();
        ptr.memcpy(input_flat.as_ptr(),input_flat.len()).unwrap();
    }

    let d_inputs = &d_inputs;
    let conv = d_inputs.as_cuda_view().into_converter();
    let input_view = CudaVecView::<i8,CudaTensor1dPtrView<i8,QNI>>::try_from(conv).unwrap();

    let d_output = CudaVec::<i8,CudaTensor1dPtr<i8,A,QNO>,A>::new(QBATCH,alloc).unwrap();

    let mut args = ForwardQuantizedLinearBatchArgs::<'_,i8,A,QNI,QNO>::new(&input_view,&d_units,&d_bias,d_output,QBATCH,SHIFT);

    let mut kernel = ForwardQuantizedLinearBatch::<'_,i8,A,QNI,QNO>::new();

    kernel.launch(&mut args).unwrap();

    let gpu_out = args.output.read_to_vec_with_size(QBATCH * QNO).unwrap();

    let expected = quantized_reference(&input_flat,&units_flat,&bias_flat,QBATCH,QNI,QNO,SHIFT as u32);

    // Integer arithmetic: the comparison is exact, no tolerance needed.
    assert_eq!(expected,gpu_out,"quantized batch forward mismatch");

    let saturated = gpu_out.iter().filter(|&&v| v == 127 || v == -128).count();
    println!("forward_quantized_linear_batch: {}x{}x{} shift={} match, {} of {} outputs saturated",
             QBATCH,QNI,QNO,SHIFT,saturated,gpu_out.len());
}

#[test]
fn test_kernel_forward_quantized_linear_matches_cpu() {
    // Single-sample (non-batch) path: a single 16x16 tile with input_len=5 < TILE_SIZE.
    // The row is chosen so that shift=0 saturates two outputs positive and one negative,
    // while shift=4 leaves all four inside the int8 range.
    const QNIS: usize = 5;
    const QNOS: usize = 4;

    let input_flat: Vec<i8> = vec![127, 100, -128, 7, 50];

    // units are row-major with leading dimension QNOS (units[k][o] at k * QNOS + o)
    let units_flat: Vec<i8> = vec![
        2,-1, 3, 1,
        4, 0, 1,-2,
        -5, 7, 2, 0,
        1, 1, 1, 1,
        -6, 3,-4, 9
    ];

    let bias_flat: Vec<i8> = vec![127, -128, -128, 127];

    let alloc:&A = &SHARED_MEMORY_POOL;

    let mut d_bias = CudaTensor1dPtr::<i8,A,QNOS>::new(alloc).unwrap();
    d_bias.memcpy(bias_flat.as_ptr(),QNOS).unwrap();

    let mut d_units = CudaTensor2dPtr::<i8,A,QNIS,QNOS>::new(alloc).unwrap();
    d_units.memcpy(units_flat.as_ptr(),units_flat.len()).unwrap();

    let mut d_input = CudaTensor1dPtr::<i8,A,QNIS>::new(alloc).unwrap();
    d_input.memcpy(input_flat.as_ptr(),input_flat.len()).unwrap();

    let input_view = CudaTensor1dPtrView::<i8,QNIS>::from(&d_input);

    for shift in [0usize,4].iter() {
        let d_output = CudaTensor1dPtr::<i8,A,QNOS>::new(alloc).unwrap();

        let mut args = ForwardQuantizedLinearArgs::<'_,i8,A,QNIS,QNOS>::new(&input_view,&d_units,&d_bias,d_output,*shift);

        let mut kernel = ForwardQuantizedLinear::<'_,i8,A,QNIS,QNOS>::new();

        kernel.launch(&mut args).unwrap();

        let gpu_out = args.output.read_to_vec().unwrap();

        let expected = quantized_reference(&input_flat,&units_flat,&bias_flat,1,QNIS,QNOS,*shift as u32);

        assert_eq!(expected,gpu_out,"quantized non-batch forward mismatch at shift={}",shift);

        println!("forward_quantized_linear: {}x{} shift={} match out={:?}",QNIS,QNOS,shift,gpu_out);
    }
}

#[test]
fn test_kernel_quantizing_scalar_int8_matches_cpu() {
    // The scaled inputs deliberately contain half-way fractions of both signs (the .5 base),
    // off-by-quarter values and spikes beyond the int8 range so rounding direction and the
    // symmetric clamp are both exercised. N is not a multiple of the 256 thread block.
    const NQ: usize = 1031;

    let alloc:&A = &SHARED_MEMORY_POOL;

    let scaled: Vec<f32> = (0..NQ).map(|i| {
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

    let expected: Vec<i8> = scaled.iter()
        .map(|&v| v.round().clamp(-127.0,127.0) as i8)
        .collect();

    let mut d_scaled = CudaTensor1dPtr::<f32,A,NQ>::new(alloc).unwrap();
    d_scaled.memcpy(scaled.as_ptr(),NQ).unwrap();

    let d_quantized = CudaTensor1dPtr::<i8,A,NQ>::new(alloc).unwrap();

    let mut args = QuantizingScalarArgs::<'_,f32,i8,A,NQ>::new(&d_scaled,d_quantized,127.0);

    let mut kernel = QuantizingScalar::<'_,f32,i8,A,NQ>::new();

    kernel.launch(&mut args).unwrap();

    let gpu_out = args.output.read_to_vec().unwrap();

    assert_eq!(expected,gpu_out,"quantizing scalar int8 mismatch");

    // Dequantization is an exact widening: every value must come back as (q as f32) bit for bit.
    let expected_dequant: Vec<f32> = expected.iter().map(|&q| q as f32).collect();

    let d_dequantized = CudaTensor1dPtr::<f32,A,NQ>::new(alloc).unwrap();

    let mut deargs = DequantizingScalarArgs::<'_,i8,f32,A,NQ>::new(&args.output,d_dequantized);

    let mut dekernel = DequantizingScalar::<'_,i8,f32,A,NQ>::new();

    dekernel.launch(&mut deargs).unwrap();

    let gpu_deq = deargs.output.read_to_vec().unwrap();

    let mismatch = expected_dequant.iter().zip(gpu_deq.iter())
        .filter(|(&e,&g)| e.to_bits() != g.to_bits())
        .count();
    assert_eq!(0,mismatch,"dequantizing scalar int8 bit mismatch");

    println!("quantizing/dequantizing scalar int8: N={} exact match, {} clamped",NQ,
             expected.iter().filter(|&&q| q == 127 || q == -127).count());
}

#[test]
fn test_kernel_quantizing_scalar_int16_matches_cpu() {
    // Same structure as the int8 case with values spanning beyond +-32767 and half-way fractions.
    const NQ: usize = 2054;

    let alloc:&A = &SHARED_MEMORY_POOL;

    let scaled: Vec<f32> = (0..NQ).map(|i| {
        let base = ((i % 512) as f32) * 128.0 - 32767.5;
        let jitter = if i % 2 == 1 { 0.25 } else { 0.0 };
        let spike = if i % 97 == 0 {
            12000.0
        } else if i % 97 == 48 {
            -12000.5
        } else {
            0.0
        };
        base + jitter + spike
    }).collect();

    let expected: Vec<i16> = scaled.iter()
        .map(|&v| v.round().clamp(-32767.0,32767.0) as i16)
        .collect();

    let mut d_scaled = CudaTensor1dPtr::<f32,A,NQ>::new(alloc).unwrap();
    d_scaled.memcpy(scaled.as_ptr(),NQ).unwrap();

    let d_quantized = CudaTensor1dPtr::<i16,A,NQ>::new(alloc).unwrap();

    let mut args = QuantizingScalarArgs::<'_,f32,i16,A,NQ>::new(&d_scaled,d_quantized,32767.0);

    let mut kernel = QuantizingScalar::<'_,f32,i16,A,NQ>::new();

    kernel.launch(&mut args).unwrap();

    let gpu_out = args.output.read_to_vec().unwrap();

    assert_eq!(expected,gpu_out,"quantizing scalar int16 mismatch");

    let expected_dequant: Vec<f32> = expected.iter().map(|&q| q as f32).collect();

    let d_dequantized = CudaTensor1dPtr::<f32,A,NQ>::new(alloc).unwrap();

    let mut deargs = DequantizingScalarArgs::<'_,i16,f32,A,NQ>::new(&args.output,d_dequantized);

    let mut dekernel = DequantizingScalar::<'_,i16,f32,A,NQ>::new();

    dekernel.launch(&mut deargs).unwrap();

    let gpu_deq = deargs.output.read_to_vec().unwrap();

    let mismatch = expected_dequant.iter().zip(gpu_deq.iter())
        .filter(|(&e,&g)| e.to_bits() != g.to_bits())
        .count();
    assert_eq!(0,mismatch,"dequantizing scalar int16 bit mismatch");

    println!("quantizing/dequantizing scalar int16: N={} exact match, {} clamped",NQ,
             expected.iter().filter(|&&q| q == 32767 || q == -32767).count());
}

/// CPU port of the fused layer quantization statistics (the reference formula from
/// DeviceQuantizedLinearQuantization::quantization in src/device/linear.rs, stopping before the
/// host-side shift/scale completion). units is row-major [NI][NO].
fn layer_quant_reference<const NI:usize,const NO:usize>(units:&[f32],bias:&[f32],input_max:f32) -> (f32,f32,Vec<i8>,Vec<i8>) {
    let w_max = units.iter().fold(0.0f32,|acc,&w| acc.max(w.abs()));

    let scale = w_max / 127.0;

    let qunits: Vec<i8> = units.iter()
        .map(|&w| (w / scale).round().clamp(-127.0,127.0) as i8)
        .collect();
    let qbias: Vec<i8> = bias.iter()
        .map(|&b| (b / scale).round().clamp(-127.0,127.0) as i8)
        .collect();

    let mut raw_next_input_max = 0.0f32;

    for o in 0..NO {
        let ws: f32 = (0..NI).fold(0.0f32,|acc,k| acc + qunits[k * NO + o].abs() as f32) / (NI as f32).sqrt();

        let cand = ws * input_max + qbias[o].abs() as f32;

        if cand > raw_next_input_max {
            raw_next_input_max = cand;
        }
    }

    (w_max,raw_next_input_max,qunits,qbias)
}

fn quantizing_linear_layer_case<const NI:usize,const NO:usize>() {
    let alloc:&A = &SHARED_MEMORY_POOL;

    // Arbitrary binary fractions in [-1.5, 3.5] (never power-of-two friendly values), so every
    // division by scale lands on a real round-to-nearest case. Bias amplitudes exceed the int8
    // clamp after scaling to also cover the saturation path of qbias.
    let units_flat: Vec<f32> = (0..NI * NO).map(|i| {
        let seed = (i as u32).wrapping_mul(2654435761);
        ((seed >> 8) as f32) / 8388608.0 - 1.5
    }).collect();

    let bias_flat: Vec<f32> = (0..NO).map(|o| {
        let seed = (o as u32 + 7919).wrapping_mul(40503);
        (((seed >> 16) ^ 0x8000) as f32 - 32768.0) / 2048.0
    }).collect();

    let input_max: f32 = 3.710_937_5;

    let (w_max_exp,raw_exp,qunits_exp,qbias_exp) = layer_quant_reference::<NI,NO>(&units_flat,&bias_flat,input_max);

    let mut d_units = CudaTensor2dPtr::<f32,A,NI,NO>::new(alloc).unwrap();
    d_units.memcpy(units_flat.as_ptr(),units_flat.len()).unwrap();

    let mut d_bias = CudaTensor1dPtr::<f32,A,NO>::new(alloc).unwrap();
    d_bias.memcpy(bias_flat.as_ptr(),NO).unwrap();

    let d_qunits = CudaTensor2dPtr::<i8,A,NI,NO>::new(alloc).unwrap();
    let d_qbias = CudaTensor1dPtr::<i8,A,NO>::new(alloc).unwrap();
    let scratch = CudaTensor1dPtr::<f32,A,4>::new(alloc).unwrap();
    let stats = CudaTensor1dPtr::<f32,A,4>::new(alloc).unwrap();

    let mut args = QuantizingLinearLayerArgs::<'_,f32,i8,A,NI,NO>::new(&d_units,&d_bias,d_qunits,d_qbias,scratch,stats,input_max,127.0).unwrap();

    let mut kernel = QuantizingLinearLayer::<'_,f32,i8,A,NI,NO>::new();

    kernel.launch(&mut args).unwrap();

    let gpu_qunits = args.qunits.read_to_vec().unwrap();
    let gpu_qbias = args.qbias.read_to_vec().unwrap();
    let gpu_stats = args.stats.read_to_vec().unwrap();

    assert_eq!(qunits_exp,gpu_qunits,"quantizing linear layer qunits mismatch ({}x{})",NI,NO);
    assert_eq!(qbias_exp,gpu_qbias,"quantizing linear layer qbias mismatch ({}x{})",NI,NO);
    assert_eq!(w_max_exp.to_bits(),gpu_stats[0].to_bits(),"quantizing linear layer w_max bit mismatch ({}x{})",NI,NO);
    assert_eq!(raw_exp.to_bits(),gpu_stats[1].to_bits(),"quantizing linear layer raw_next_input_max bit mismatch ({}x{})",NI,NO);

    // The kernel self-resets its scratch slots on exit: reusing the same args object must produce
    // identical results (this keeps every requantization at exactly one launch).
    kernel.launch(&mut args).unwrap();

    let gpu_qunits2 = args.qunits.read_to_vec().unwrap();
    let gpu_stats2 = args.stats.read_to_vec().unwrap();

    assert_eq!(gpu_qunits,gpu_qunits2,"quantizing linear layer second-run qunits mismatch ({}x{})",NI,NO);
    assert_eq!(gpu_stats[0].to_bits(),gpu_stats2[0].to_bits(),"quantizing linear layer second-run w_max mismatch ({}x{})",NI,NO);
    assert_eq!(gpu_stats[1].to_bits(),gpu_stats2[1].to_bits(),"quantizing linear layer second-run raw_next_input_max mismatch ({}x{})",NI,NO);

    println!("quantizing_linear_layer: {}x{} exact match w_max={:?} raw_next_input_max={:?}",NI,NO,w_max_exp,raw_exp);
}

#[test]
fn test_kernel_quantizing_linear_layer_matches_cpu() {
    // 17x29 leaves partial blocks in every phase (fewer than one element per thread), while
    // 512x640 forces many grid-stride iterations through the fixed 8 x 256 cooperative grid.
    quantizing_linear_layer_case::<17,29>();
    quantizing_linear_layer_case::<512,640>();
}

#[test]
fn test_kernel_relu_int8_forward_matches_cpu() {
    // single tensor: N=1031 crosses the 1024 thread block boundary; the pattern walks the whole
    // [-128, 127] range so zero, both signs and both extremes are exercised.
    const NR: usize = 1031;

    let alloc:&A = &SHARED_MEMORY_POOL;

    let data: Vec<i8> = (0..NR).map(|i| (((i * 37) % 256) as i32 - 128) as i8).collect();
    let expected: Vec<i8> = data.iter().map(|&v| if v > 0 { v } else { 0 }).collect();

    let mut d_in = CudaTensor1dPtr::<i8,A,NR>::new(alloc).unwrap();
    d_in.memcpy(data.as_ptr(),NR).unwrap();

    let input_view = CudaTensor1dPtrView::<i8,NR>::from(&d_in);

    let output = CudaTensor1dPtr::<i8,A,NR>::new(alloc).unwrap();

    let mut args = ActivationForwardArgs::<'_,i8,A,NR>::new(&input_view, output);

    let mut kernel = ReLuForward::<'_,i8,A,NR>::new();

    kernel.launch(&mut args).unwrap();

    assert_eq!(expected,args.output.read_to_vec().unwrap(),"relu int8 single forward mismatch");

    // mini-batch: rows use different phases, N=257 leaves partial blocks in both grid dimensions.
    const NR2: usize = 257;
    const BATCH_R: usize = 5;

    let flat: Vec<i8> = (0..BATCH_R * NR2)
        .map(|k| {
            let b = k / NR2;
            (((k + b * 61) * 43 % 256) as i32 - 128) as i8
        }).collect();

    let expected_batch: Vec<i8> = flat.iter().map(|&v| if v > 0 { v } else { 0 }).collect();

    let mut d_flat = CudaVec::<i8,CudaTensor1dPtr<i8,A,NR2>,A>::new(BATCH_R,alloc).unwrap();
    { let mut p = d_flat.as_cuda_mut_ptr(); p.memcpy(flat.as_ptr(),flat.len()).unwrap(); }

    let input_batch_view = CudaVecView::<i8,CudaTensor1dPtrView<i8,NR2>>::try_from(&d_flat).unwrap();

    let output_batch = CudaVec::<i8,CudaTensor1dPtr<i8,A,NR2>,A>::new(BATCH_R,alloc).unwrap();

    let mut args = ActivationBatchForwardArgs::<'_,i8,A,NR2>::new(&input_batch_view, output_batch, BATCH_R);

    let mut kernel = ReLuBatchForward::<'_,i8,A,NR2>::new();

    kernel.launch(&mut args).unwrap();

    assert_eq!(expected_batch,args.output.read_to_vec().unwrap(),"relu int8 batch forward mismatch");

    println!("relu_int8 forward: single {} + batch {}x{} exact",NR,BATCH_R,NR2);
}

#[test]
fn test_kernel_relu_int8_backward_matches_cpu() {
    // derive is a pure mask on o (u is accepted but unused by the kernel), so loss bytes must
    // pass through exactly where o > 0 and vanish elsewhere.
    const NR: usize = 517;

    let alloc:&A = &SHARED_MEMORY_POOL;

    let o_data: Vec<i8> = (0..NR).map(|i| (((i * 97) % 256) as i32 - 128) as i8).collect();
    let loss_data: Vec<i8> = (0..NR).map(|i| (((i * 29) % 197) as i32 - 98) as i8).collect();
    let expected: Vec<i8> = o_data.iter().zip(loss_data.iter())
        .map(|(&o,&l)| if o > 0 { l } else { 0 }).collect();

    let mut d_o = CudaTensor1dPtr::<i8,A,NR>::new(alloc).unwrap();
    d_o.memcpy(o_data.as_ptr(),NR).unwrap();

    // u is not read by relu_backward; feed a copy of o to keep the argument list valid.
    let mut d_u = CudaTensor1dPtr::<i8,A,NR>::new(alloc).unwrap();
    d_u.memcpy(o_data.as_ptr(),NR).unwrap();

    let mut d_loss = CudaTensor1dPtr::<i8,A,NR>::new(alloc).unwrap();
    d_loss.memcpy(loss_data.as_ptr(),NR).unwrap();

    let o_view = CudaTensor1dPtrView::<i8,NR>::from(&d_o);
    let u_view = CudaTensor1dPtrView::<i8,NR>::from(&d_u);
    let loss_view = CudaTensor1dPtrView::<i8,NR>::from(&d_loss);

    let output = CudaTensor1dPtr::<i8,A,NR>::new(alloc).unwrap();

    let mut args = ActivationBackwardArgs::<'_,i8,A,NR>::new(&o_view,&u_view,&loss_view, output);

    let mut kernel = ReLuBackward::<'_,i8,A,NR>::new();

    kernel.launch(&mut args).unwrap();

    assert_eq!(expected,args.output.read_to_vec().unwrap(),"relu int8 single backward mismatch");

    // mini-batch mirror of the same mask semantics.
    const NR2: usize = 613;
    const BATCH_R: usize = 7;

    let o_flat: Vec<i8> = (0..BATCH_R * NR2).map(|k| (((k * 59) % 256) as i32 - 128) as i8).collect();
    let loss_flat: Vec<i8> = (0..BATCH_R * NR2).map(|k| (((k * 71) % 251) as i32 - 125) as i8).collect();

    let expected_batch: Vec<i8> = o_flat.iter().zip(loss_flat.iter())
        .map(|(&o,&l)| if o > 0 { l } else { 0 }).collect();

    let mut d_o_batch = CudaVec::<i8,CudaTensor1dPtr<i8,A,NR2>,A>::new(BATCH_R,alloc).unwrap();
    { let mut p = d_o_batch.as_cuda_mut_ptr(); p.memcpy(o_flat.as_ptr(),o_flat.len()).unwrap(); }

    let mut d_u_batch = CudaVec::<i8,CudaTensor1dPtr<i8,A,NR2>,A>::new(BATCH_R,alloc).unwrap();
    { let mut p = d_u_batch.as_cuda_mut_ptr(); p.memcpy(o_flat.as_ptr(),o_flat.len()).unwrap(); }

    let mut d_loss_batch = CudaVec::<i8,CudaTensor1dPtr<i8,A,NR2>,A>::new(BATCH_R,alloc).unwrap();
    { let mut p = d_loss_batch.as_cuda_mut_ptr(); p.memcpy(loss_flat.as_ptr(),loss_flat.len()).unwrap(); }

    let o_batch_view = CudaVecView::<i8,CudaTensor1dPtrView<i8,NR2>>::try_from(&d_o_batch).unwrap();

    let u_batch_view = CudaVecView::<i8,CudaTensor1dPtrView<i8,NR2>>::try_from(&d_u_batch).unwrap();

    let loss_batch_view = CudaVecView::<i8,CudaTensor1dPtrView<i8,NR2>>::try_from(&d_loss_batch).unwrap();

    let output_batch = CudaVec::<i8,CudaTensor1dPtr<i8,A,NR2>,A>::new(BATCH_R,alloc).unwrap();

    let mut args = ActivationBatchBackwardArgs::<'_,i8,A,NR2>::new(&o_batch_view,&u_batch_view,&loss_batch_view, output_batch, BATCH_R);

    let mut kernel = ReLuBatchBackward::<'_,i8,A,NR2>::new();

    kernel.launch(&mut args).unwrap();

    assert_eq!(expected_batch,args.output.read_to_vec().unwrap(),"relu int8 batch backward mismatch");

    println!("relu_int8 backward: single {} + batch {}x{} exact",NR,BATCH_R,NR2);
}