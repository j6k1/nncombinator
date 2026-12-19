use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use rand::prelude;
use rand::prelude::{Distribution, SliceRandom};
use rand_distr::Normal;
use simdoperator::backend::autoselect::AutoSelect;
use simdoperator::backend::common::Backend;
use nncombinator::activation::{ReLu, ReLuBuilder, SoftMax, SoftMaxBuilder};
use nncombinator::arr::Arr;
#[cfg(feature = "cuda")]
use nncombinator::cuda::allocator::{DeviceAlloc, MemoryPoolAllocator};
#[cfg(feature = "cuda")]
use nncombinator::cuda::CudaTensor1dPtr;
use nncombinator::device::{DeviceCpu, DeviceSimd};
#[cfg(feature = "cuda")]
use nncombinator::device::DeviceGpu;
use nncombinator::layer::activation::{ActivationLayer, EvaluationActivationLayer};
use nncombinator::layer::{AddLayer, BatchForward, BatchTrain, ForwardAll, Quantization};
use nncombinator::layer::input::{QuantizedInputLayer};
use nncombinator::layer::linear::{QuantizedEvaluationLinearLayerBuilder, QuantizedLinearLayerBuilder};
use nncombinator::layer::output::LinearOutputLayer;
use nncombinator::layer::quantization::DequantizeLayerBuilder;
use nncombinator::lossfunction::CrossEntropyMulticlass;
use nncombinator::optimizer::AdamWBuilder;
use nncombinator::persistence::{BinFilePersistence};
use crate::common::{assert_backward_all, assert_batch_backward, assert_batch_forward, assert_batch_loss, assert_batch_pre_train, assert_forward_all, assert_loss, assert_pre_train, assert_update_weight};
#[cfg(feature = "cuda")]
use crate::common::SHARED_MEMORY_POOL;

#[test]
fn test_mnist_for_quantization_cpu() {
    let mut rnd = prelude::thread_rng();

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/512f32).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(256f32).sqrt()).unwrap();

    let device = DeviceCpu::new().unwrap();

    let net:QuantizedInputLayer<i8,Arr<i8,{ 28*28 }>,_,_,127,{ 28*28 }> = QuantizedInputLayer::new(&device).unwrap();

    let optimizer_builder = AdamWBuilder::new(&device).lr(0.0001).weight_decay(0.00001);

    let mut net = net.add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);

        QuantizedLinearLayerBuilder::<i8,i8,{ 28*28 },512>::new().build(l,&device,
                                                         || n1.sample(&mut rnd), || 0.,
                                                         &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);

        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_loss(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);
        assert_batch_loss(&l);

        QuantizedLinearLayerBuilder::<i8,i8,512,256>::new().build(l,&device,
                                                   || n2.sample(&mut rnd), || 0.,
                                                   &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);

        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_loss(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);
        assert_batch_loss(&l);

        QuantizedLinearLayerBuilder::<i8,i8,256, 10>::new().build(l, &device,
                                                            || n3.sample(&mut rnd), || 0.,
                                                            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);

        DequantizeLayerBuilder::<f32,Arr<f32,10>>::new().build(l, &device).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);

        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_loss(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);
        assert_batch_loss(&l);

        LinearOutputLayer::new(l,&device).unwrap()
    });

    assert_forward_all(&net);
    assert_pre_train(&net);
    assert_backward_all(&net);
    assert_update_weight(&net);
    assert_batch_forward(&net);
    assert_batch_backward(&net);
    assert_batch_pre_train(&net);

    let mut teachers:Vec<(usize,PathBuf)> = Vec::new();

    for n in 0..10 {
        for entry in fs::read_dir(Path::new("mnist")
            .join("mnist_png")
            .join("training")
            .join(n.to_string())).unwrap() {
            let path = entry.unwrap().path();

            teachers.push((n,path));
        }
    }

    let mut rng = prelude::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let mut teachers = teachers.into_iter().take(60000).collect::<Vec<(usize,PathBuf)>>();

    let start_time = Instant::now();

    for _ in 0..10 {
        let mut total_loss = 0.;
        let mut count = 0;

        teachers.shuffle(&mut rng);

        for teachers in teachers.chunks(64) {
            let batch_data = teachers.iter().map(|(n, path)| {
                count += 1;

                let img = image::io::Reader::open(path).unwrap().decode().unwrap();

                let pixels = img.as_bytes();

                let n = *n;

                let mut input = Arr::<i8, 784>::new();

                for (it, &p) in input.iter_mut().zip(pixels) {
                    *it = (p / 2) as i8;
                }

                let mut expected = Arr::new();

                expected[n as usize] = 1.0;

                (expected, input)
            }).fold((Vec::<Arr<f32, 10>>::new(), Vec::<Arr<i8, 784>>::new(), ), |mut acc, (e, i)| {
                acc.0.push(e);
                acc.1.push(i);
                acc
            });

            let lossf = CrossEntropyMulticlass::new();

            let loss = net.batch_train(batch_data.0.into(), batch_data.1.clone().into(), &lossf).unwrap();
            total_loss += loss;

            let _ = net.batch_forward(batch_data.1.into()).unwrap();
        }

        println!("total_loss = {}", total_loss);
        println!("loss_average = {}", total_loss as f32 / count as f32);
    }

    let elapsed = start_time.elapsed();

    let elapsed = elapsed.as_secs() as u64 * 1000 + elapsed.subsec_millis() as u64;

    println!("processing time is {} secs.",elapsed as f64 / 1000.);

    let mut tests: Vec<(usize, PathBuf)> = Vec::new();

    for n in 0..10 {
        for entry in fs::read_dir(Path::new("mnist")
            .join("mnist_png")
            .join("testing")
            .join(n.to_string())).unwrap() {
            let path = entry.unwrap().path();

            tests.push((n, path));
        }
    }

    tests.shuffle(&mut rng);

    let count = tests.len();

    let start_eval_time = Instant::now();

    for (n, path) in tests.iter() {
        let img = image::io::Reader::open(path).unwrap().decode().unwrap();

        let pixels = img.as_bytes();

        let n = *n;

        let mut input = Arr::<i8, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = (p / 2) as i8;
        }

        let r = net.forward_all(input).unwrap();

        let r = r.iter().enumerate().fold((0, 0.0), |acc, (n, &t)| {
            if t > acc.1 {
                (n, t)
            } else {
                acc
            }
        }).0;

        if n == r {
            correct_answers += 1;
        }
    }

    let elapsed = start_eval_time.elapsed();

    let elapsed = elapsed.as_secs() as u64 * 1000 + elapsed.subsec_millis() as u64;

    println!("eval processing time is {} secs.",elapsed as f64 / 1000.);

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. > 80.)
}
#[test]
fn test_mnist_for_quantization_cpu_for_simd() {
    let mut rnd = prelude::thread_rng();

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/512f32).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(256f32).sqrt()).unwrap();

    let device = DeviceCpu::new().unwrap();
    let device_simd = DeviceSimd::new(AutoSelect::new().unwrap()).unwrap();

    let net:QuantizedInputLayer<i8,Arr<i8,{ 28*28 }>,_,_,127,{ 28*28 }> = QuantizedInputLayer::new(&device_simd).unwrap();

    let optimizer_builder = AdamWBuilder::new(&device_simd).lr(0.0001).weight_decay(0.00001);

    let mut net = net.add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);

        QuantizedLinearLayerBuilder::<i8,i8,{ 28*28 },512>::new().build(l,&device_simd,
                                                                        || n1.sample(&mut rnd), || 0.,
                                                                        &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);

        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_loss(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);
        assert_batch_loss(&l);

        QuantizedLinearLayerBuilder::<i8,i8,512,256>::new().build(l,&device_simd,
                                                                  || n2.sample(&mut rnd), || 0.,
                                                                  &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);

        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_loss(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);
        assert_batch_loss(&l);

        QuantizedLinearLayerBuilder::<i8,i8,256, 10>::new().build(l, &device_simd,
                                                                  || n3.sample(&mut rnd), || 0.,
                                                                  &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);

        DequantizeLayerBuilder::<f32,Arr<f32,10>>::new().build(l, &device).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);

        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_loss(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);
        assert_batch_loss(&l);

        LinearOutputLayer::new(l,&device).unwrap()
    });

    assert_forward_all(&net);
    assert_pre_train(&net);
    assert_backward_all(&net);
    assert_update_weight(&net);
    assert_batch_forward(&net);
    assert_batch_backward(&net);
    assert_batch_pre_train(&net);

    let mut teachers:Vec<(usize,PathBuf)> = Vec::new();

    for n in 0..10 {
        for entry in fs::read_dir(Path::new("mnist")
            .join("mnist_png")
            .join("training")
            .join(n.to_string())).unwrap() {
            let path = entry.unwrap().path();

            teachers.push((n,path));
        }
    }

    let mut rng = prelude::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let mut teachers = teachers.into_iter().take(60000).collect::<Vec<(usize,PathBuf)>>();

    let start_time = Instant::now();

    for _ in 0..10 {
        let mut total_loss = 0.;
        let mut count = 0;

        teachers.shuffle(&mut rng);

        for teachers in teachers.chunks(64) {
            let batch_data = teachers.iter().map(|(n, path)| {
                count += 1;

                let img = image::io::Reader::open(path).unwrap().decode().unwrap();

                let pixels = img.as_bytes();

                let n = *n;

                let mut input = Arr::<i8, 784>::new();

                for (it, &p) in input.iter_mut().zip(pixels) {
                    *it = (p / 2) as i8;
                }

                let mut expected = Arr::new();

                expected[n as usize] = 1.0;

                (expected, input)
            }).fold((Vec::<Arr<f32, 10>>::new(), Vec::<Arr<i8, 784>>::new(), ), |mut acc, (e, i)| {
                acc.0.push(e);
                acc.1.push(i);
                acc
            });

            let lossf = CrossEntropyMulticlass::new();

            let loss = net.batch_train(batch_data.0.into(), batch_data.1.clone().into(), &lossf).unwrap();
            total_loss += loss;

            let _ = net.batch_forward(batch_data.1.into()).unwrap();
        }

        println!("total_loss = {}", total_loss);
        println!("loss_average = {}", total_loss as f32 / count as f32);
    }

    /*
    let nn_path = Path::new("data").join("tmp").join("mnist_for_quantization_cpu_for_simd.bin");

    let mut p = BinFilePersistence::new(&nn_path).unwrap();

    net.save(&mut p).unwrap();

    p.save(&nn_path).unwrap();
    */
    let elapsed = start_time.elapsed();

    let elapsed = elapsed.as_secs() as u64 * 1000 + elapsed.subsec_millis() as u64;

    println!("processing time is {} secs.",elapsed as f64 / 1000.);

    let mut tests: Vec<(usize, PathBuf)> = Vec::new();

    for n in 0..10 {
        for entry in fs::read_dir(Path::new("mnist")
            .join("mnist_png")
            .join("testing")
            .join(n.to_string())).unwrap() {
            let path = entry.unwrap().path();

            tests.push((n, path));
        }
    }

    tests.shuffle(&mut rng);

    let count = tests.len();

    let start_eval_time = Instant::now();

    for (n, path) in tests.iter() {
        let img = image::io::Reader::open(path).unwrap().decode().unwrap();

        let pixels = img.as_bytes();

        let n = *n;

        let mut input = Arr::<i8, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = (p / 2) as i8;
        }

        let r = net.forward_all(input).unwrap();

        let r = r.iter().enumerate().fold((0, 0.0), |acc, (n, &t)| {
            if t > acc.1 {
                (n, t)
            } else {
                acc
            }
        }).0;

        if n == r {
            correct_answers += 1;
        }
    }

    let elapsed = start_eval_time.elapsed();

    let elapsed = elapsed.as_secs() as u64 * 1000 + elapsed.subsec_millis() as u64;

    println!("eval processing time is {} secs.",elapsed as f64 / 1000.);

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. > 80.)
}
#[test]
fn test_mnist_for_evaluation_quantization_cpu_for_simd() {
    let device = DeviceCpu::new().unwrap();
    let device_simd = DeviceSimd::new(AutoSelect::new().unwrap()).unwrap();

    let net:QuantizedInputLayer<i8,Arr<i8,{ 28*28 }>,Arr<f32,{ 28*28 }>,_,127,{ 28*28 }> = QuantizedInputLayer::new(&device_simd).unwrap();

    let mut net = net.add_layer(|l| {
        QuantizedEvaluationLinearLayerBuilder::<i8,i8,Arr<f32,512>,{ 28*28 },512>::new().build(l,&device_simd).unwrap()
    }).add_layer(|l| {
        EvaluationActivationLayer::new(l,ReLu::new(&device),&device)
    }).add_layer(|l| {
        QuantizedEvaluationLinearLayerBuilder::<i8,i8,Arr<f32,256>,512,256>::new().build(l,&device_simd).unwrap()
    }).add_layer(|l| {
        EvaluationActivationLayer::new(l,ReLu::new(&device),&device)
    }).add_layer(|l| {
        QuantizedEvaluationLinearLayerBuilder::<i8,i8,Arr<f32,10>,256,10>::new().build(l, &device_simd).unwrap()
    }).add_layer(|l| {
        DequantizeLayerBuilder::<f32,Arr<f32,10>>::new().build(l, &device).unwrap()
    }).add_layer(|l| {
        EvaluationActivationLayer::new(l,SoftMax::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let mut p = BinFilePersistence::new(Path::new("data").join("tmp").join("mnist_for_gpu.bin")).unwrap();

    net.quantization(&mut p).unwrap();

    let mut tests: Vec<(usize, PathBuf)> = Vec::new();

    for n in 0..10 {
        for entry in fs::read_dir(Path::new("mnist")
            .join("mnist_png")
            .join("testing")
            .join(n.to_string())).unwrap() {
            let path = entry.unwrap().path();

            tests.push((n, path));
        }
    }

    let mut rng = prelude::thread_rng();

    let mut correct_answers = 0;

    tests.shuffle(&mut rng);

    let count = tests.len();

    let start_eval_time = Instant::now();

    for (n, path) in tests.iter() {
        let img = image::io::Reader::open(path).unwrap().decode().unwrap();

        let pixels = img.as_bytes();

        let n = *n;

        let mut input = Arr::<i8, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = (p / 2) as i8;
        }

        let r = net.forward_all(input).unwrap();

        let r = r.iter().enumerate().fold((0, 0.0), |acc, (n, &t)| {
            if t > acc.1 {
                (n, t)
            } else {
                acc
            }
        }).0;

        if n == r {
            correct_answers += 1;
        }
    }

    let elapsed = start_eval_time.elapsed();

    let elapsed = elapsed.as_secs() as u64 * 1000 + elapsed.subsec_millis() as u64;

    println!("eval processing time is {} secs.",elapsed as f64 / 1000.);

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. > 80.)
}
#[cfg(feature = "cuda")]
#[test]
fn test_mnist_for_quantization_gpu() {
    let mut rnd = prelude::thread_rng();

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/512f32).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(256f32).sqrt()).unwrap();

    let memory_pool = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::new(memory_pool).unwrap();

    let net:QuantizedInputLayer<i8,Arr<i8,{ 28*28 }>,_,_,127,{ 28*28 }> = QuantizedInputLayer::new(&device).unwrap();

    let optimizer_builder = AdamWBuilder::new(&device).lr(0.0001).weight_decay(0.00001);

    let mut net = net.add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);

        QuantizedLinearLayerBuilder::<i8,i8,{ 28*28 },512>::new().build(l,&device,
                                                                        || n1.sample(&mut rnd), || 0.,
                                                                        &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);

        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);

        QuantizedLinearLayerBuilder::<i8,i8,512,256>::new().build(l,&device,
                                                                  || n2.sample(&mut rnd), || 0.,
                                                                  &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);

        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);

        QuantizedLinearLayerBuilder::<i8,i8,256, 10>::new().build(l, &device,
                                                                  || n3.sample(&mut rnd), || 0.,
                                                                  &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);

        DequantizeLayerBuilder::<f32,CudaTensor1dPtr<f32,MemoryPoolAllocator<DeviceAlloc>,10>>::new().build(l, &device).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);

        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_loss(&l);
        assert_batch_forward(&l);
        assert_batch_backward(&l);
        assert_batch_pre_train(&l);
        assert_batch_loss(&l);

        LinearOutputLayer::new(l,&device).unwrap()
    });

    assert_forward_all(&net);
    assert_pre_train(&net);
    assert_backward_all(&net);
    assert_update_weight(&net);
    assert_batch_forward(&net);
    assert_batch_backward(&net);
    assert_batch_pre_train(&net);

    let mut teachers:Vec<(usize,PathBuf)> = Vec::new();

    for n in 0..10 {
        for entry in fs::read_dir(Path::new("mnist")
            .join("mnist_png")
            .join("training")
            .join(n.to_string())).unwrap() {
            let path = entry.unwrap().path();

            teachers.push((n,path));
        }
    }

    let mut rng = prelude::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let mut teachers = teachers.into_iter().take(60000).collect::<Vec<(usize,PathBuf)>>();

    let start_time = Instant::now();

    for _ in 0..10 {
        let mut total_loss = 0.;
        let mut count = 0;

        teachers.shuffle(&mut rng);

        for teachers in teachers.chunks(64) {
            let batch_data = teachers.iter().map(|(n, path)| {
                count += 1;

                let img = image::io::Reader::open(path).unwrap().decode().unwrap();

                let pixels = img.as_bytes();

                let n = *n;

                let mut input = Arr::<i8, 784>::new();

                for (it, &p) in input.iter_mut().zip(pixels) {
                    *it = (p / 2) as i8;
                }

                let mut expected = Arr::new();

                expected[n as usize] = 1.0;

                (expected, input)
            }).fold((Vec::<Arr<f32, 10>>::new(), Vec::<Arr<i8, 784>>::new(), ), |mut acc, (e, i)| {
                acc.0.push(e);
                acc.1.push(i);
                acc
            });

            let lossf = CrossEntropyMulticlass::new();

            let loss = net.batch_train(batch_data.0.into(), batch_data.1.clone().into(), &lossf).unwrap();
            total_loss += loss;

            let _ = net.batch_forward(batch_data.1.into()).unwrap();
        }

        println!("total_loss = {}", total_loss);
        println!("loss_average = {}", total_loss as f32 / count as f32);
    }

    let elapsed = start_time.elapsed();

    let elapsed = elapsed.as_secs() as u64 * 1000 + elapsed.subsec_millis() as u64;

    println!("processing time is {} secs.",elapsed as f64 / 1000.);

    let mut tests: Vec<(usize, PathBuf)> = Vec::new();

    for n in 0..10 {
        for entry in fs::read_dir(Path::new("mnist")
            .join("mnist_png")
            .join("testing")
            .join(n.to_string())).unwrap() {
            let path = entry.unwrap().path();

            tests.push((n, path));
        }
    }

    tests.shuffle(&mut rng);

    let count = tests.len();

    let start_eval_time = Instant::now();

    for (n, path) in tests.iter() {
        let img = image::io::Reader::open(path).unwrap().decode().unwrap();

        let pixels = img.as_bytes();

        let n = *n;

        let mut input = Arr::<i8, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = (p / 2) as i8;
        }

        let r = net.forward_all(input).unwrap();

        let r = r.iter().enumerate().fold((0, 0.0), |acc, (n, &t)| {
            if t > acc.1 {
                (n, t)
            } else {
                acc
            }
        }).0;

        if n == r {
            correct_answers += 1;
        }
    }

    let elapsed = start_eval_time.elapsed();

    let elapsed = elapsed.as_secs() as u64 * 1000 + elapsed.subsec_millis() as u64;

    println!("eval processing time is {} secs.",elapsed as f64 / 1000.);

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. > 80.)
}
