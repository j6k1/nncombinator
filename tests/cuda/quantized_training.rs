extern crate nncombinator;

use rand::prelude::{Distribution, SeedableRng};
use rand_distr::Normal;
use rand_xorshift::XorShiftRng;
use nncombinator::activation::{ReLuBuilder, SoftMaxBuilder};
use nncombinator::arr::Arr;
use nncombinator::cuda::allocator::{DeviceAlloc, MemoryPoolAllocator};
use nncombinator::cuda::CudaTensor1dPtr;
use nncombinator::device::DeviceGpu;
use nncombinator::layer::activation::ActivationLayer;
use nncombinator::layer::input::QuantizedInputLayer;
use nncombinator::layer::linear::QuantizedLinearLayerBuilder;
use nncombinator::layer::output::LinearOutputLayer;
use nncombinator::layer::quantization::DequantizeLayerBuilder;
use nncombinator::layer::{AddLayer, BatchTrain, ForwardAll};
use nncombinator::lossfunction::CrossEntropyMulticlass;
use nncombinator::optimizer::AdamWBuilder;
use crate::common::SHARED_MEMORY_POOL;

const NI: usize = 64;
const H1: usize = 48;
const NO: usize = 10;
const CLASSES: usize = 4;
const PER_CLASS: usize = 24;
const BATCH: usize = 32;

/// deterministic LCG so both the data and the class means are stable across runs
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    /// uniform in [-span, span] inclusive
    fn signed(&mut self, span: i32) -> i32 {
        (self.next() % ((span * 2 + 1) as u64)) as i32 - span
    }
}

fn class_data(seed: u64) -> (Vec<Arr<i8,NI>>, Vec<usize>) {
    let mut rng = Rng(seed);

    let means: Vec<Vec<i32>> = (0..CLASSES).map(|_| {
        (0..NI).map(|_| rng.signed(100)).collect()
    }).collect();

    let mut inputs = Vec::with_capacity(CLASSES * PER_CLASS);
    let mut labels = Vec::with_capacity(CLASSES * PER_CLASS);

    for c in 0..CLASSES {
        for _ in 0..PER_CLASS {
            let mut input = Arr::<i8,NI>::new();

            for (it,&m) in input.iter_mut().zip(means[c].iter()) {
                let v = m + rng.signed(14);
                *it = v.clamp(-127,127) as i8;
            }

            inputs.push(input);
            labels.push(c);
        }
    }

    (inputs,labels)
}

#[test]
fn test_gpu_quantized_training_end_to_end() {
    // proves the whole quantized chain runs on DeviceGpu: QuantizedInputLayer (H2D of i8),
    // two QuantizedLinearLayers (WMMA forward + single-block requantization per batch), an i8
    // ReLu activation layer, Dequantize -> SoftMax -> output in f32, with the existing f32
    // AdamW optimizer. Learning a 4-class separable pattern is asserted loosely because the
    // cuBLAS reduction order differs from the CPU reference at the bit level.
    let memory_pool = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::new(memory_pool).unwrap();

    let mut rnd = XorShiftRng::from_seed([7u8;16]);

    let n1 = Normal::<f32>::new(0.0, (2f32/(NI as f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/(H1 as f32)).sqrt()).unwrap();

    let net: QuantizedInputLayer<i8,Arr<i8,NI>,_,_,127,NI> = QuantizedInputLayer::new(&device).unwrap();

    let optimizer_builder = AdamWBuilder::new(&device).lr(0.005).weight_decay(0.00001);

    let mut net = net.add_layer(|l| {
        QuantizedLinearLayerBuilder::<i8,i8,NI,H1>::new().build(l,&device,
            || n1.sample(&mut rnd), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        QuantizedLinearLayerBuilder::<i8,i8,H1,NO>::new().build(l,&device,
            || n2.sample(&mut rnd), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        DequantizeLayerBuilder::<f32,CudaTensor1dPtr<f32,MemoryPoolAllocator<DeviceAlloc>,NO>>::new().build(l, &device).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let (inputs,labels) = class_data(0x9E37_79B9_7F4A_7C15);

    // a fixed permutation drives the mini-batches deterministically
    let mut order: Vec<usize> = (0..inputs.len()).collect();

    for k in (1..order.len()).rev() {
        let j = (k as u64).wrapping_mul(0x9E3779B1) as usize % (k + 1);
        order.swap(k,j);
    }

    let lossf = CrossEntropyMulticlass::new();

    println!("initial sample0 logits = {:?}", net.forward_all(inputs[0].clone()).unwrap().iter().cloned().collect::<Vec<f32>>());

    let mut first_loss: Option<f32> = None;
    let mut last_loss = f32::MAX;

    for step in 0..25 {
        let batch_idx = &order[(step * BATCH) % order.len()..((step * BATCH) % order.len() + BATCH).min(order.len())];

        // wrap around when the shuffled stream is exhausted so every step sees a full batch
        let mut batch_inputs: Vec<Arr<i8,NI>> = Vec::with_capacity(BATCH);
        let mut batch_expected: Vec<Arr<f32,NO>> = Vec::with_capacity(BATCH);

        for n in 0..BATCH {
            let idx = batch_idx[n % batch_idx.len()];

            batch_inputs.push(inputs[idx].clone());

            let mut expected = Arr::<f32,NO>::new();
            expected[labels[idx]] = 1.0;
            batch_expected.push(expected);
        }

        let loss = net.batch_train(batch_expected.into(), batch_inputs.into(), &lossf).unwrap();

        assert!(loss.is_finite(),"gpu quantized training produced a non-finite loss at step {}",step);

        if step == 0 {
            first_loss = Some(loss);
        }

        last_loss = loss;

        if step < 2 {
            println!("after step {} sample0 logits = {:?}",step,net.forward_all(inputs[0].clone()).unwrap().iter().cloned().collect::<Vec<f32>>());
        }

        println!("gpu quantized training step {} batch loss = {}",step,loss);
    }

    let mut correct = 0;

    for (input,&label) in inputs.iter().zip(labels.iter()) {
        let out = net.forward_all(input.clone()).unwrap();

        let pred = out.iter().enumerate().fold((0usize, f32::MIN), |acc,(n,&t)| if t > acc.1 { (n,t) } else { acc }).0;

        if pred == label {
            correct += 1;
        }
    }

    let accuracy = correct as f64 / inputs.len() as f64;

    println!("gpu quantized training final accuracy = {} ({}/{})",accuracy,correct,inputs.len());

    assert!(last_loss < first_loss.unwrap(),"loss did not decrease ({} -> {})",first_loss.unwrap(),last_loss);
    // chance is 0.25 for this dataset; a working int8 pipeline learns far above it
    assert!(accuracy >= 0.6,"gpu quantized net failed to learn: accuracy {}",accuracy);
}
