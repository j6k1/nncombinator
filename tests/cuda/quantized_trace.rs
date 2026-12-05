extern crate nncombinator;

use rand::prelude::{Distribution, SeedableRng};
use rand_distr::Normal;
use rand_xorshift::XorShiftRng;
use nncombinator::activation::{ReLuBuilder, SoftMaxBuilder};
use nncombinator::arr::Arr;
use nncombinator::cuda::allocator::{DeviceAlloc, MemoryPoolAllocator};
use nncombinator::cuda::{CudaTensor1dPtr, CudaTensor2dPtr, ReadMemory, WriteMemory};
use nncombinator::device::linear::DeviceQuantizedLinearQuantization;
use nncombinator::device::DeviceGpu;
use nncombinator::layer::activation::ActivationLayer;
use nncombinator::layer::input::QuantizedInputLayer;
use nncombinator::layer::linear::QuantizedLinearLayerBuilder;
use nncombinator::layer::output::LinearOutputLayer;
use nncombinator::layer::quantization::DequantizeLayerBuilder;
use nncombinator::layer::{AddLayer, BatchTrain, ForwardAll};
use nncombinator::lossfunction::CrossEntropyMulticlass;
use nncombinator::mem::AsRawSlice;
use nncombinator::optimizer::AdamWBuilder;
use crate::common::SHARED_MEMORY_POOL;

type A = MemoryPoolAllocator<DeviceAlloc>;

const NI: usize = 64;
const H1: usize = 48;
const NO: usize = 10;
const CLASSES: usize = 4;
const PER_CLASS: usize = 24;

/// deterministic LCG so the data matches the end-to-end training test
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    fn signed(&mut self, span:i32) -> i32 {
        (self.next() % ((span * 2 + 1) as u64)) as i32 - span
    }
}

fn class_data(seed:u64) -> Vec<Arr<i8,NI>> {
    let mut rng = Rng(seed);

    let means: Vec<Vec<i32>> = (0..CLASSES).map(|_| {
        (0..NI).map(|_| rng.signed(100)).collect()
    }).collect();

    let mut inputs = Vec::with_capacity(CLASSES * PER_CLASS);

    for c in 0..CLASSES {
        for _ in 0..PER_CLASS {
            let mut input = Arr::<i8,NI>::new();

            for (it,&m) in input.iter_mut().zip(means[c].iter()) {
                let v = m + rng.signed(14);
                *it = v.clamp(-127,127) as i8;
            }

            inputs.push(input);
        }
    }

    inputs
}

fn show_i8(v:&[i8]) -> String {
    let nz = v.iter().filter(|&&x| x != 0).count();
    let min = v.iter().min().cloned().unwrap_or(0);
    let max = v.iter().max().cloned().unwrap_or(0);

    format!("len={} nonzero={} min={min} max={max} head={:?}",v.len(),nz,
            v.iter().take(12).cloned().collect::<Vec<i8>>())
}

fn show_f32(v:&[f32]) -> String {
    let nonfinite = v.iter().filter(|x| !x.is_finite()).count();
    let min = v.iter().fold(f32::INFINITY, |a,&b| a.min(b));
    let max = v.iter().fold(f32::NEG_INFINITY, |a,&b| a.max(b));

    format!("len={} nonfinite={nonfinite} min={min} max={max} values={:?}",v.len(),v)
}

/// Stage-by-stage probe of the untrained GPU quantized chain. Every stage is probed on the same
/// incrementally built net (identical weights), so the first summary that stops making sense
/// localizes where real values stop flowing.
#[test]
fn test_gpu_quantized_chain_stage_trace() {
    let memory_pool = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::new(memory_pool).unwrap();

    let mut rnd = XorShiftRng::from_seed([7u8;16]);

    let n1 = Normal::<f32>::new(0.0, (2f32/(NI as f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/(H1 as f32)).sqrt()).unwrap();

    let optimizer_builder = AdamWBuilder::new(&device).lr(0.005).weight_decay(0.00001);

    let inputs = class_data(0x9E37_79B9_7F4A_7C15);

    let net: QuantizedInputLayer<i8,Arr<i8,NI>,_,_,127,NI> = QuantizedInputLayer::new(&device).unwrap();

    println!("trace input          = {}",show_i8(inputs[0].as_raw_slice()));

    // stage 1: H2D upload of i8 activations + first quantized linear layer (int8 out)
    let net = net.add_layer(|l| {
        QuantizedLinearLayerBuilder::<i8,i8,NI,H1>::new().build(l,&device,
            || n1.sample(&mut rnd), || 0.,
            &optimizer_builder
        ).unwrap()
    });

    println!("trace stage1 lin1    = {}",show_i8(&net.forward_all(inputs[0].clone()).unwrap().read_to_vec().unwrap()));

    // stage 2: i8 ReLu activation layer
    let net = net.add_layer(|l| ActivationLayer::new(l,ReLuBuilder::new(&device),&device));

    println!("trace stage2 relu    = {}",show_i8(&net.forward_all(inputs[0].clone()).unwrap().read_to_vec().unwrap()));

    // stage 3: second quantized linear layer (int8 out)
    let net = net.add_layer(|l| {
        QuantizedLinearLayerBuilder::<i8,i8,H1,NO>::new().build(l,&device,
            || n2.sample(&mut rnd), || 0.,
            &optimizer_builder
        ).unwrap()
    });

    println!("trace stage3 lin2    = {}",show_i8(&net.forward_all(inputs[0].clone()).unwrap().read_to_vec().unwrap()));

    // stage 4: Dequantize — bridge i8 -> f32 then scaling, the real values before SoftMax
    let net = net.add_layer(|l| {
        DequantizeLayerBuilder::<f32,CudaTensor1dPtr<f32,MemoryPoolAllocator<DeviceAlloc>,NO>>::new().build(l,&device).unwrap()
    });

    let real_first = net.forward_all(inputs[0].clone()).unwrap().read_to_vec().unwrap();
    let real_second = net.forward_all(inputs[0].clone()).unwrap().read_to_vec().unwrap();

    println!("trace stage4 real    = {}",show_f32(&real_first));
    println!("trace stage4 repeat  = stable={} again={}",real_first==real_second,show_f32(&real_second));

    // stage 5: SoftMax plus the output layer — exactly what the end-to-end test reads back. The
    // batch_train call also pins the loss-space types and reproduces one update in this trace.
    let net = net.add_layer(|l| ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device));
    let mut net = net.add_layer(|l| LinearOutputLayer::new(l,&device).unwrap());

    println!("trace stage5 softmax= {}",show_f32(&net.forward_all(inputs[0].clone()).unwrap().iter().cloned().collect::<Vec<f32>>()));

    // a correct (max-subtracting) softmax must put essentially all mass on the largest logit. This
    // is the regression guard for the GPU block reduction of the max: with a per-thread partial max
    // instead of the block-wide one, every positive channel collapses to 1/N and its gradient to 0.
    let probs = net.forward_all(inputs[0].clone()).unwrap().iter().cloned().collect::<Vec<f32>>();
    let expected_max = real_first.iter().enumerate().fold(0usize, |a,(n,&v)| if v > real_first[a] { n } else { a });

    assert!(probs.iter().all(|p| p.is_finite()),"gpu softmax produced non-finite probabilities: {probs:?}");
    assert_eq!(probs.iter().enumerate().fold(0usize, |a,(n,&p)| if p > probs[a] { n } else { a }),
               expected_max,"gpu softmax argmax disagrees with the largest logit channel");
    assert!(probs[expected_max] > 0.9,"gpu softmax did not concentrate on the largest logit: {probs:?}");

    let lossf = CrossEntropyMulticlass::new();

    let batch_expected: Vec<Arr<f32,NO>> = inputs.iter().take(8).enumerate().map(|(n,_)| {
        let mut expected = Arr::<f32,NO>::new();
        expected[n % CLASSES] = 1.0;
        expected
    }).collect();

    let batch_input: Vec<Arr<i8,NI>> = inputs.iter().take(8).cloned().collect();

    let loss = net.batch_train(batch_expected.into(),batch_input.into(),&lossf).unwrap();

    println!("trace stage5 after one update: loss={loss} out={}",
             show_f32(&net.forward_all(inputs[0].clone()).unwrap().iter().cloned().collect::<Vec<f32>>()));
}

/// A layer calls device.quantization() once per training step on the same persistent f32 units.
/// Every call must return byte-identical quantized weights for unchanged inputs: the single-block
/// kernel keeps all of its reductions in shared memory (no global atomics, no scratch state to
/// reset), so any leftover accumulator between launches is structurally impossible — this test
/// still pins that property down end-to-end.
#[test]
fn test_gpu_quantized_requantization_is_repeatable() {
    let alloc:&A = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::<A>::new(alloc).unwrap();

    const NI2: usize = 64;
    const NO2: usize = 48;

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545F4914F6CDD1D)
        }

        fn signed(&mut self, span:i32) -> i32 {
            (self.next() % ((span * 2 + 1) as u64)) as i32 - span
        }
    }

    let mut rng = Lcg(0x1234_5678_9ABC_DEF1);

    // weights in the same range as N(0,sqrt(2/64)) draws
    let units: Vec<f32> = (0..NI2 * NO2).map(|_| rng.signed(180) as f32 / 1000.0).collect();

    let mut d_units = CudaTensor2dPtr::<f32,A,NI2,NO2>::new(alloc).unwrap();
    d_units.memcpy(units.as_ptr(),NI2 * NO2).unwrap();

    let mut d_bias = CudaTensor1dPtr::<f32,A,NO2>::new(alloc).unwrap();
    d_bias.memcpy(vec![0.0f32;NO2].as_ptr(),NO2).unwrap();

    let first = {
        let (_,_,_,_,q,b) = <DeviceGpu<A> as DeviceQuantizedLinearQuantization<i8,i8,CudaTensor2dPtr<f32,A,NI2,NO2>,CudaTensor1dPtr<f32,A,NO2>,CudaTensor1dPtr<i8,A,NI2>,NI2,NO2>>
            ::quantization(&device,&d_units,&d_bias,1.0,127.0).unwrap();

        (q.read_to_vec().unwrap(),b.read_to_vec().unwrap())
    };

    assert!(first.0.iter().any(|&v| v != 0),"first quantization pass produced only zeros");

    println!("requant pass 0: nonzero={}",first.0.iter().filter(|&&v| v != 0).count());

    for step in 1..=6 {
        let (_,shift,_,_,q,b) = <DeviceGpu<A> as DeviceQuantizedLinearQuantization<i8,i8,CudaTensor2dPtr<f32,A,NI2,NO2>,CudaTensor1dPtr<f32,A,NO2>,CudaTensor1dPtr<i8,A,NI2>,NI2,NO2>>
            ::quantization(&device,&d_units,&d_bias,1.0,127.0).unwrap();

        let qv = q.read_to_vec().unwrap();
        let bv = b.read_to_vec().unwrap();

        println!("requant pass {step}: shift={shift} nonzero={}",qv.iter().filter(|&&v| v != 0).count());

        assert_eq!(first.0,qv,"quantized units changed between identical requantization calls (pass {})",step);
        assert_eq!(first.1,bv,"quantized bias changed between identical requantization calls (pass {})",step);
    }
}
