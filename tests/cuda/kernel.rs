extern crate nncombinator;
extern crate rand;

use nncombinator::arr::{Arr, Arr2, IntoConverter, SerializedVec};
use nncombinator::cuda::{CudaTensor1dPtr, CudaTensor1dPtrView, CudaTensor2dPtr, CudaVec, CudaVecView, ReadMemory, WriteMemory, Kernel, AsCudaMutPtr, AsCudaView};
use nncombinator::cuda::allocator::{DeviceAlloc, MemoryPoolAllocator};
use nncombinator::cuda::kernel::device::{ForwardLinearBatch, ForwardLinearBatchArgs, BackwardLinearBatch, BackwardLinearBatchArgs, LinearGradientBatch, LinearGradientBatchArgs, ReduceLinearBatchArgs, ReduceLinearBatch, ForwardQuantizedLinearBatch, ForwardQuantizedLinearBatchArgs, ForwardQuantizedLinear, ForwardQuantizedLinearArgs};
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