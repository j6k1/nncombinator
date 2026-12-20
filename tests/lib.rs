extern crate nncombinator;

extern crate rand;
extern crate rand_xorshift;
extern crate statrs;
extern crate csv;
extern crate lazy_static;
extern crate mnist;

pub mod batchnormalization;
pub mod common;
pub mod logging;
pub mod scheduler;
pub mod persistence;
pub mod optimizer;

#[cfg(feature = "cuda")]
pub mod cuda;
pub mod quantization;

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::{fs, thread};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::ops::DerefMut;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;
use csv::Reader;
use mnist::{Mnist, MnistBuilder};
use rand::{prelude, Rng, SeedableRng};
use rand::prelude::{Distribution, SliceRandom};
use rand_distr::Normal;
use rand_xorshift::XorShiftRng;
use simdoperator::backend::autoselect::AutoSelect;
use simdoperator::backend::common::Backend;
use nncombinator::activation::{ClippedReLuBuilder, LeakyReLuBuilder, ReLuBuilder, SigmoidBuilder, SoftMaxBuilder, SwishBuilder, TanhBuilder};
use nncombinator::arr::{Arr, DiffArr};
#[cfg(feature = "cuda")]
use nncombinator::device::{DeviceGpu};
use nncombinator::device::{DeviceCpu, DeviceSimd};
use nncombinator::layer::{AddLayer, BatchForward, BatchTrain, ForwardAll, ForwardDiff, PartialForward, ContinueForward, Train};
use nncombinator::layer::activation::ActivationLayer;
use nncombinator::layer::input::{DiffInputLayerBuilder, InputLayerBuilder};
use nncombinator::layer::linear::{DiffLinearLayerBuilder, LinearLayerBuilder};
use nncombinator::layer::output::LinearOutputLayer;
use nncombinator::lossfunction::{CrossEntropy, CrossEntropyMulticlass, Mse};
use nncombinator::optimizer::{AdagradBuilder, AdamBuilder, AdamWBuilder, MomentumSGDBuilder, SGDBuilder};
#[cfg(feature = "cuda")]
use nncombinator::cuda::allocator::{DeviceAlloc, MemoryPoolAllocator, MemoryPoolAllocatorInstantiation};
#[cfg(feature = "cuda")]
use nncombinator::cuda::{CudaTensor1dPtr, ReadMemory};
use nncombinator::persistence::{Persistence, SaveToFile};
#[cfg(feature = "cuda")]
use crate::common::SHARED_MEMORY_POOL;
use crate::common::{assert_backward_all, assert_continue_forward, assert_forward_all, assert_forward_diff, assert_loss, assert_partial_forward, assert_pre_train, assert_update_weight};

#[test]
fn test_mnist_for_cpu() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/512f32).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(256f32).sqrt()).unwrap();

    let device = DeviceCpu::new().unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = AdamWBuilder::new(&device).lr(0.001).weight_decay(0.0001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },512>::new().build(l,&device,
             move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
             &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<512,256>::new().build(l,&device,
            move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<256,10>::new().build(l,&device,
            move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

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

    let mut rng = rand::thread_rng();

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

                let mut input = Arr::<f32, 784>::new();

                for (it, &p) in input.iter_mut().zip(pixels) {
                    *it = p as f32 / 255.;
                }

                let mut expected = Arr::new();

                expected[n as usize] = 1.0;

                (expected, input)
            }).fold((Vec::<Arr<f32, 10>>::new(), Vec::<Arr<f32, 784>>::new(), ), |mut acc, (e, i)| {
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

        let mut input = Arr::<f32, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = p as f32 / 255.;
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
fn test_fashion_mnist_for_cpu() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/2000f32).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(1800f32).sqrt()).unwrap();

    let device = DeviceCpu::new().unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = AdagradBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },2000>::new().build(l,&device,
                                                          move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                          &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<2000,2000>::new().build(l,&device,
                                                     move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                     &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<2000,1800>::new().build(l,&device,
                                                     move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                     &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<1800,10>::new().build(l,&device,
                                                   move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                   &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let Mnist {
        trn_img,
        trn_lbl,
        tst_img,
        tst_lbl,
        ..
    } = MnistBuilder::new()
        .base_path(Path::new("mnist").join("fashion").to_str().unwrap())
        .label_format_digit()
        .use_fashion_data()
        .finalize();

    let mut teachers:Vec<(Vec<f32>,usize)> = Vec::new();

    for (i,&l) in trn_img.chunks(28*28).zip(trn_lbl.iter()) {
        teachers.push((i.iter().map(|&p| p as f32 / 255.).collect::<Vec<f32>>(),l as usize));
    }

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let train_size = 6000;
    let batch_size = 256;

    let teachers = teachers.into_iter().take(train_size).collect::<Vec<(Vec<f32>,usize)>>();

    let mut teachers = teachers.into_iter().map(|(img, lbl)| {
        let pixels = img.clone().try_into().unwrap();

        let input = pixels;

        let mut expected = Arr::new();

        expected[lbl] = 1.;

        (expected, input)
    }).collect::<Vec<(Arr<f32,10>,Arr<f32,784>)>>();

    let max_epochs = 10;

    for _ in 0..max_epochs {
        let mut total_loss = 0.;
        let mut count = 0;

        teachers.shuffle(&mut rng);

        for teachers in teachers.chunks(batch_size) {
            let batch_data = teachers.iter().cloned().fold((Vec::<Arr<f32, 10>>::new(), Vec::<Arr<f32, 784>>::new(), ), |mut acc, (e, i)| {
                acc.0.push(e);
                acc.1.push(i);
                acc
            });

            let lossf = CrossEntropyMulticlass::new();

            let loss = net.batch_train(batch_data.0.into(), batch_data.1.clone().into(), &lossf).unwrap();
            total_loss += loss;

            count += 1;

            let _ = net.batch_forward(batch_data.1.into()).unwrap();
        }

        println!("total_loss = {}", total_loss);
        println!("loss_average = {}", total_loss as f32 / count as f32);
    }

    let mut tests:Vec<(Vec<f32>,usize)> = Vec::new();

    for (i,&l) in tst_img.chunks(28*28).zip(tst_lbl.iter()) {
        tests.push((i.iter().map(|&p| p as f32 / 255.).collect::<Vec<f32>>(),l as usize));
    }

    tests.shuffle(&mut rng);

    let count = tests.len().min(1000);

    for (img,lbl) in tests.iter().take(1000) {
        let pixels = img.clone().try_into().unwrap();

        let input = pixels;

        let r = net.forward_all(input).unwrap();

        let r = r.iter().enumerate().fold((0, 0.0), |acc, (n, &t)| {
            if t > acc.1 {
                (n, t)
            } else {
                acc
            }
        }).0;

        let n = *lbl;

        if n == r {
            correct_answers += 1;
        }
    }

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. > 80.)
}
#[test]
#[cfg(feature = "cuda")]
fn test_mnist_for_gpu() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/512f32).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(256f32).sqrt()).unwrap();

    let memory_pool = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::new(memory_pool).unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = AdamWBuilder::new(&device).lr(0.001).weight_decay(0.0001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },512>::new().build(l,&device,
            move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<512,256>::new().build(l,&device,
            move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<256,10>::new().build(l,&device,
        move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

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

    let mut rng = rand::thread_rng();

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

                let mut input = Arr::<f32, 784>::new();

                for (it, &p) in input.iter_mut().zip(pixels) {
                    *it = p as f32 / 255.;
                }

                let mut expected = Arr::new();

                expected[n as usize] = 1.0;

                (expected, input)
            }).fold((Vec::<Arr<f32, 10>>::new(), Vec::<Arr<f32, 784>>::new(), ), |mut acc, (e, i)| {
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

    /*
    let nn_path = Path::new("data").join("tmp").join("mnist_for_gpu.bin");

    let mut p = BinFilePersistence::new(&nn_path).unwrap();

    net.save(&mut p).unwrap();

    p.save(&nn_path).unwrap();
    */
    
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

        let mut input = Arr::<f32, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = p as f32 / 255.;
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

    debug_assert!(correct_answers as f32 / count as f32 * 100. > 90.)
}
#[test]
#[cfg(feature = "cuda")]
fn test_mnist_for_gpu_double() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f64>::new(0.0, (2f64/(28f64*28f64)).sqrt()).unwrap();
    let n2 = Normal::<f64>::new(0.0, (2f64/512f64).sqrt()).unwrap();
    let n3 = Normal::<f64>::new(0.0, 1f64/(256f64).sqrt()).unwrap();

    let memory_pool = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::new(memory_pool).unwrap();

    let net = InputLayerBuilder::<f64,Arr<f64,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = AdamBuilder::new(&device).lr(0.005);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },512>::new().build(l,&device,
        move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<512,256>::new().build(l,&device,
        move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<256,10>::new().build(l,&device,
        move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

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

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let mut teachers = teachers.into_iter().take(60000).collect::<Vec<(usize,PathBuf)>>();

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

                let mut input = Arr::<f64, 784>::new();

                for (it, &p) in input.iter_mut().zip(pixels) {
                    *it = p as f64 / 255.;
                }

                let mut expected = Arr::new();

                expected[n as usize] = 1.0;

                (expected, input)
            }).fold((Vec::<Arr<f64, 10>>::new(), Vec::<Arr<f64, 784>>::new(), ), |mut acc, (e, i)| {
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
        println!("loss_average = {}", total_loss as f64 / count as f64);    
    }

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

    for (n, path) in tests.iter() {
        let img = image::io::Reader::open(path).unwrap().decode().unwrap();

        let pixels = img.as_bytes();

        let n = *n;

        let mut input = Arr::<f64, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = p as f64 / 255.;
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

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f64 / count as f64 * 100.);

    debug_assert!(correct_answers as f64 / count as f64 * 100. > 80.)
}
#[test]
#[cfg(feature = "cuda")]
fn test_mnist_for_gpu_adam() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/512f32).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(256f32).sqrt()).unwrap();

    let memory_pool = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::new(memory_pool).unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = AdamBuilder::new(&device)
        .lr(0.001)
        .weight_decay(0.0001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },512>::new().build(l,&device,
                                                         move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                         &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<512,256>::new().build(l,&device,
                                                   move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                   &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<256,10>::new().build(l,&device,
                                                  move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                  &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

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

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let mut teachers = teachers.into_iter().take(60000).collect::<Vec<(usize,PathBuf)>>();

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

                let mut input = Arr::<f32, 784>::new();

                for (it, &p) in input.iter_mut().zip(pixels) {
                    *it = p as f32 / 255.;
                }

                let mut expected = Arr::new();

                expected[n as usize] = 1.0;

                (expected, input)
            }).fold((Vec::<Arr<f32, 10>>::new(), Vec::<Arr<f32, 784>>::new(), ), |mut acc, (e, i)| {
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

    for (n, path) in tests.iter() {
        let img = image::io::Reader::open(path).unwrap().decode().unwrap();

        let pixels = img.as_bytes();

        let n = *n;

        let mut input = Arr::<f32, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = p as f32 / 255.;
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

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. > 90.)
}
#[test]
#[cfg(feature = "cuda")]
fn test_mnist_for_gpu_adamw() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/512f32).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(256f32).sqrt()).unwrap();

    let memory_pool = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::new(memory_pool).unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = AdamWBuilder::new(&device)
        .lr(0.001)
        .weight_decay(0.0001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },512>::new().build(l,&device,
                                                         move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                         &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<512,256>::new().build(l,&device,
                                                   move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                   &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<256,10>::new().build(l,&device,
                                                  move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                  &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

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

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let mut teachers = teachers.into_iter().take(60000).collect::<Vec<(usize,PathBuf)>>();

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

                let mut input = Arr::<f32, 784>::new();

                for (it, &p) in input.iter_mut().zip(pixels) {
                    *it = p as f32 / 255.;
                }

                let mut expected = Arr::new();

                expected[n as usize] = 1.0;

                (expected, input)
            }).fold((Vec::<Arr<f32, 10>>::new(), Vec::<Arr<f32, 784>>::new(), ), |mut acc, (e, i)| {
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

    for (n, path) in tests.iter() {
        let img = image::io::Reader::open(path).unwrap().decode().unwrap();

        let pixels = img.as_bytes();

        let n = *n;

        let mut input = Arr::<f32, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = p as f32 / 255.;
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

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. > 90.)
}
#[test]
#[cfg(feature = "cuda")]
fn test_fashion_mnist_for_gpu() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/5000f32).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(4700f32).sqrt()).unwrap();

    let memory_pool = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::new(memory_pool).unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = AdagradBuilder::new(&device).lr(0.001).weight_decay(0.0001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },5000>::new().build(l,&device,
                                                          move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                          &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<5000,5000>::new().build(l,&device,
                                                     move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                     &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<5000,4700>::new().build(l,&device,
                                                     move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                     &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<4700,10>::new().build(l,&device,
                                                   move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                   &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let Mnist {
        trn_img,
        trn_lbl,
        tst_img,
        tst_lbl,
        ..
    } = MnistBuilder::new()
        .base_path(Path::new("mnist").join("fashion").to_str().unwrap())
        .label_format_digit()
        .use_fashion_data()
        .finalize();

    let mut teachers:Vec<(Vec<f32>,usize)> = Vec::new();

    for (i,&l) in trn_img.chunks(28*28).zip(trn_lbl.iter()) {
        teachers.push((i.iter().map(|&p| p as f32 / 255.).collect::<Vec<f32>>(),l as usize));
    }

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let train_size = 6000;
    let batch_size = 256;

    let teachers = teachers.into_iter().take(train_size).collect::<Vec<(Vec<f32>,usize)>>();

    let mut teachers = teachers.into_iter().map(|(img, lbl)| {
        let pixels = img.clone().try_into().unwrap();

        let input = pixels;

        let mut expected = Arr::new();

        expected[lbl] = 1.;

        (expected, input)
    }).collect::<Vec<(Arr<f32,10>,Arr<f32,784>)>>();

    let max_epochs = 10;

    let start_time = Instant::now();

    for _ in 0..max_epochs {
        let mut total_loss = 0.;
        let mut count = 0;

        teachers.shuffle(&mut rng);

        for teachers in teachers.chunks(batch_size) {
            let batch_data = teachers.iter().cloned().fold((Vec::<Arr<f32, 10>>::new(), Vec::<Arr<f32, 784>>::new(), ), |mut acc, (e, i)| {
                acc.0.push(e);
                acc.1.push(i);
                acc
            });

            let lossf = CrossEntropyMulticlass::new();

            let loss = net.batch_train(batch_data.0.into(), batch_data.1.clone().into(), &lossf).unwrap();
            total_loss += loss;

            count += 1;

            //let _ = net.batch_forward(batch_data.1.into()).unwrap();
        }

        println!("total_loss = {}", total_loss);
        println!("loss_average = {}", total_loss / count as f32);
    }

    let elapsed = start_time.elapsed();

    let elapsed = elapsed.as_secs() as u64 * 1000 + elapsed.subsec_millis() as u64;

    println!("processing time is {} secs.",elapsed as f64 / 1000.);

    let mut tests:Vec<(Vec<f32>,usize)> = Vec::new();

    for (i,&l) in tst_img.chunks(28*28).zip(tst_lbl.iter()) {
        tests.push((i.iter().map(|&p| p as f32 / 255.).collect::<Vec<f32>>(),l as usize));
    }

    tests.shuffle(&mut rng);

    let count = tests.len().min(1000);

    for (img,lbl) in tests.iter().take(1000) {
        let pixels = img.clone().try_into().unwrap();

        let input = pixels;

        let r = net.forward_all(input).unwrap();

        let r = r.iter().enumerate().fold((0, 0.0), |acc, (n, &t)| {
            if t > acc.1 {
                (n, t)
            } else {
                acc
            }
        }).0;

        let n = *lbl;

        if n == r {
            correct_answers += 1;
        }
    }

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. > 80.)
}
#[test]
#[cfg(feature = "cuda")]
fn test_fashion_mnist_for_gpu_double() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f64>::new(0.0, (2f64/(28f64*28f64)).sqrt()).unwrap();
    let n2 = Normal::<f64>::new(0.0, (2f64/5000f64).sqrt()).unwrap();
    let n3 = Normal::<f64>::new(0.0, 1f64/(4700f64).sqrt()).unwrap();

    let memory_pool = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::new(memory_pool).unwrap();

    let net = InputLayerBuilder::<f64,Arr<f64,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = AdagradBuilder::new(&device).lr(0.001).weight_decay(0.0001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },5000>::new().build(l,&device,
                                                          move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                          &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<5000,5000>::new().build(l,&device,
                                                     move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                     &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<5000,4700>::new().build(l,&device,
                                                     move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                     &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<4700,10>::new().build(l,&device,
                                                   move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                   &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let Mnist {
        trn_img,
        trn_lbl,
        tst_img,
        tst_lbl,
        ..
    } = MnistBuilder::new()
        .base_path(Path::new("mnist").join("fashion").to_str().unwrap())
        .label_format_digit()
        .use_fashion_data()
        .finalize();

    let mut teachers:Vec<(Vec<f64>,usize)> = Vec::new();

    for (i,&l) in trn_img.chunks(28*28).zip(trn_lbl.iter()) {
        teachers.push((i.iter().map(|&p| p as f64 / 255.).collect::<Vec<f64>>(),l as usize));
    }

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let train_size = 6000;
    let batch_size = 256;

    let teachers = teachers.into_iter().take(train_size).collect::<Vec<(Vec<f64>,usize)>>();

    let mut teachers = teachers.into_iter().map(|(img, lbl)| {
        let pixels = img.clone().try_into().unwrap();

        let input = pixels;

        let mut expected = Arr::new();

        expected[lbl] = 1.;

        (expected, input)
    }).collect::<Vec<(Arr<f64,10>,Arr<f64,784>)>>();

    let max_epochs = 10;

    for _ in 0..max_epochs {
        let mut total_loss = 0.;
        let mut count = 0;

        teachers.shuffle(&mut rng);

        for teachers in teachers.chunks(batch_size) {
            let batch_data = teachers.iter().cloned().fold((Vec::<Arr<f64, 10>>::new(), Vec::<Arr<f64, 784>>::new(), ), |mut acc, (e, i)| {
                acc.0.push(e);
                acc.1.push(i);
                acc
            });

            let lossf = CrossEntropyMulticlass::new();

            let loss = net.batch_train(batch_data.0.into(), batch_data.1.clone().into(), &lossf).unwrap();
            total_loss += loss;

            count += 1;

            let _ = net.batch_forward(batch_data.1.into()).unwrap();
        }

        println!("total_loss = {}", total_loss);
        println!("loss_average = {}", total_loss / count as f64);
    }

    let mut tests:Vec<(Vec<f64>,usize)> = Vec::new();

    for (i,&l) in tst_img.chunks(28*28).zip(tst_lbl.iter()) {
        tests.push((i.iter().map(|&p| p as f64 / 255.).collect::<Vec<f64>>(),l as usize));
    }

    tests.shuffle(&mut rng);

    let count = tests.len().min(1000);

    for (img,lbl) in tests.iter().take(1000) {
        let pixels = img.clone().try_into().unwrap();

        let input = pixels;

        let r = net.forward_all(input).unwrap();

        let r = r.iter().enumerate().fold((0, 0.0), |acc, (n, &t)| {
            if t > acc.1 {
                (n, t)
            } else {
                acc
            }
        }).0;

        let n = *lbl;

        if n == r {
            correct_answers += 1;
        }
    }

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f64 / count as f64 * 100.);

    debug_assert!(correct_answers as f64 / count as f64 * 100. > 80.)
}
#[test]
fn test_weather() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/14f32).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, 1f32/100f32.sqrt()).unwrap();

    let device = DeviceCpu::new().unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,14>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<14,100>::new().build(l,&device,
            move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,1>::new().build(l,&device,
        move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SigmoidBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let mut teachers:Vec<(bool,Vec<f32>)> = Vec::new();

    let mut reader =  BufReader::new(
                                File::open(Path::new("data")
                                    .join("weather")
                                    .join("training")
                                    .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap() / 10000.)
            .collect::<Vec<f32>>();
        if columns.len() < 14 {
            continue;
        }

        teachers.push((t,columns));
    }

    let mut rng = rand::thread_rng();

    let mut correct_answers = 0;

    teachers.shuffle(&mut rng);

    for _ in 0..1 {
        teachers.shuffle(&mut rng);

        for (t, columns) in teachers.iter() {
            let t = *t;

            let mut input = Arr::<f32,14>::new();

            for (it, p) in input.iter_mut().zip(columns.iter()) {
                *it = *p;
            }

            let mut expected = Arr::new();

            expected[0] = if t {
                1.
            } else {
                0.
            };

            let lossf = CrossEntropy::new();

            net.train(expected, input, &lossf).unwrap();
        }
    }

    let mut tests:Vec<(bool,Vec<f32>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("testing")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
                                        .filter(|c| !c.parse::<f32>().is_err())
                                        .map(|c| c.parse::<f32>().unwrap() / 10000.)
                                        .collect::<Vec<f32>>();
        if columns.len() < 14 {
            continue;
        }

        tests.push((t,columns));
    }

    for (t, columns) in tests.iter() {
        let t = *t;

        let mut input = Arr::<f32, 14>::new();

        for (it, p) in input.iter_mut().zip(columns.iter()) {
            *it = *p;
        }

        let r = net.forward_all(input).unwrap();

        println!("晴れの確率 {}%",r[0]);

        if (t && r[0] >= 0.5) || !t && r[0] < 0.5 {
            println!("正解!");
            correct_answers += 1;
        } else {
            println!("不正解...");
        }
    }

    println!("rate = {}",correct_answers as f32 / tests.len() as f32 * 100.);
    debug_assert!(correct_answers as f32 / tests.len() as f32 * 100. >= 73.);
}
#[test]
fn test_weather_by_forward_diff() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/14f32).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, 1f32/100f32.sqrt()).unwrap();

    let device = DeviceCpu::new().unwrap();

    let net = DiffInputLayerBuilder::<f32,Arr<f32,14>,DiffArr<f32,14>,Arr<f32,100>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);

        let rnd = rnd.clone();
        DiffLinearLayerBuilder::<14,100>::new().build(l,&device,
            move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);
        assert_forward_diff(&l);

        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);
        assert_forward_diff(&l);

        let rnd = rnd.clone();
        LinearLayerBuilder::<100,1>::new().build(l,&device,
            move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);
        assert_forward_diff(&l);

        ActivationLayer::new(l,SigmoidBuilder::new(&device),&device)
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_loss(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);
        assert_forward_diff(&l);

        LinearOutputLayer::new(l,&device).unwrap()
    });

    assert_forward_all(&net);
    assert_pre_train(&net);
    assert_backward_all(&net);
    assert_update_weight(&net);
    assert_partial_forward(&net);
    assert_forward_diff(&net);

    let mut teachers:Vec<(bool,Vec<f32>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("training")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap() / 10000.)
            .collect::<Vec<f32>>();
        if columns.len() < 14 {
            continue;
        }

        teachers.push((t,columns));
    }

    let mut rng = rand::thread_rng();

    let mut correct_answers = 0;

    teachers.shuffle(&mut rng);

    for _ in 0..1 {
        teachers.shuffle(&mut rng);

        for (t, columns) in teachers.iter() {
            let t = *t;

            let mut input = Arr::<f32,14>::new();

            for (it, p) in input.iter_mut().zip(columns.iter()) {
                *it = *p;
            }

            let mut expected = Arr::new();

            expected[0] = if t {
                1.
            } else {
                0.
            };

            let lossf = CrossEntropy::new();

            net.train(expected, input, &lossf).unwrap();
        }
    }

    let mut tests:Vec<(bool,Vec<f32>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("testing")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap() / 10000.)
            .collect::<Vec<f32>>();
        if columns.len() < 14 {
            continue;
        }

        tests.push((t,columns));
    }

    let mut initial = true;
    let mut prev = Arr::new();

    for (t, columns) in tests.iter() {
        let t = *t;

        let mut input = Arr::<f32, 14>::new();

        for (it, p) in input.iter_mut().zip(columns.iter()) {
            *it = *p;
        }

        if initial {
            let po = {
                let input = input.clone();

                net.partial_forward(input).unwrap()
            };

            let r = net.forward_all(input).unwrap()[0];

            if (t && r >= 0.5) || !t && r < 0.5 {
                correct_answers += 1;
            }

            prev = po;

            initial = false;
        } else {
            let d = input.iter().enumerate().zip(prev.iter())
                .filter(|((_, &input), &p)| input != p)
                .map(|((index, &input), &p)| (index, input - p))
                .fold(DiffArr::new(), |mut acc, (i, d)| {
                    acc.push(i, d).unwrap();
                    acc
                });

            let po = {
                let d = d.clone();
                net.partial_forward_by_diff(d, &prev).unwrap()
            };

            {
                let r = net.forward_diff(d,&prev).unwrap()[0];

                if (t && r >= 0.5) || !t && r < 0.5 {
                    correct_answers += 1;
                }
            }

            prev = po;
        };
    }

    println!("rate = {}",correct_answers as f32 / tests.len() as f32 * 100.);
    debug_assert!(correct_answers as f32 / tests.len() as f32 * 100. >= 73.);
}
#[test]
fn test_weather_batch_train() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/14f32).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/100f32).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/100f32.sqrt()).unwrap();

    let device = DeviceCpu::new().unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,14>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<14,100>::new().build(l,&device,
            move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,100>::new().build(l,&device,
            move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,1>::new().build(l,&device,
            move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SigmoidBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let mut teachers:Vec<(bool,Vec<f32>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("training")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap() / 10000.)
            .collect::<Vec<f32>>();
        if columns.len() < 14 {
            continue;
        }

        teachers.push((t,columns));
    }

    let mut rng = rand::thread_rng();

    let mut correct_answers = 0;

    let lossf = CrossEntropy::new();

    for teachers in teachers.chunks_mut(100).take(1000) {
        for _ in 0..5 {
            teachers.shuffle(&mut rng);

            let mut train_data = Vec::new();

            for (t, columns) in teachers.iter() {
                let t = *t;

                let mut input = Arr::<f32, 14>::new();

                for (it, p) in input.iter_mut().zip(columns.iter()) {
                    *it = *p;
                }

                let mut expected = Arr::new();

                expected[0] = if t {
                    1.
                } else {
                    0.
                };

                train_data.push((expected,input));
            }

            let train_data = train_data.into_iter().fold((Vec::new(),Vec::new()),|mut acc,(e,input)| {
                acc.0.push(e);
                acc.1.push(input);

                acc
            });
            let loss = net.batch_train(train_data.0.into(),train_data.1.into(),&lossf).unwrap();

            println!("total_loss = {}",loss);
        }
    }

    let mut tests:Vec<(bool,Vec<f32>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("testing")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap() / 10000.)
            .collect::<Vec<f32>>();
        if columns.len() < 14 {
            continue;
        }

        tests.push((t,columns));
    }

    for (t, columns) in tests.iter() {
        let t = *t;

        let mut input = Arr::<f32, 14>::new();

        for (it, p) in input.iter_mut().zip(columns.iter()) {
            *it = *p;
        }

        let r = net.forward_all(input).unwrap();

        println!("晴れの確率 {}%",r[0]);

        if (t && r[0] >= 0.5) || !t && r[0] < 0.5 {
            println!("正解!");
            correct_answers += 1;
        } else {
            println!("不正解...")
        }
    }

    println!("rate = {}",correct_answers as f32 / tests.len() as f32 * 100.);
    debug_assert!(correct_answers as f32 / tests.len() as f32 * 100. >= 73.);
}
#[test]
#[cfg(feature = "cuda")]
fn test_weather_batch_train_for_gpu() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/14f32).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/100f32).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/100f32.sqrt()).unwrap();

    let memory_pool = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::new(memory_pool).unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,14>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<14,100>::new().build(l,&device,
            move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,100>::new().build(l,&device,
            move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,1>::new().build(l,&device,
            move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SigmoidBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let mut teachers:Vec<(bool,Vec<f32>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("training")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap() / 10000.)
            .collect::<Vec<f32>>();
        if columns.len() < 14 {
            continue;
        }

        teachers.push((t,columns));
    }

    let mut rng = rand::thread_rng();

    let mut correct_answers = 0;

    let lossf = CrossEntropy::new();

    for teachers in teachers.chunks_mut(100).take(1000) {
        for _ in 0..5 {
            teachers.shuffle(&mut rng);

            let mut train_data = Vec::new();

            for (t, columns) in teachers.iter() {
                let t = *t;

                let mut input = Arr::<f32, 14>::new();

                for (it, p) in input.iter_mut().zip(columns.iter()) {
                    *it = *p;
                }

                let mut expected = Arr::new();

                expected[0] = if t {
                    1.
                } else {
                    0.
                };

                train_data.push((expected,input));
            }

            let train_data = train_data.into_iter().fold((Vec::new(),Vec::new()),|mut acc,(e,input)| {
                acc.0.push(e);
                acc.1.push(input);

                acc
            });
            let loss = net.batch_train(train_data.0.into(),train_data.1.into(),&lossf).unwrap();

            println!("total_loss = {}",loss);
        }
    }

    let mut tests:Vec<(bool,Vec<f32>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("testing")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap() / 10000.)
            .collect::<Vec<f32>>();
        if columns.len() < 14 {
            continue;
        }

        tests.push((t,columns));
    }

    for (t, columns) in tests.iter() {
        let t = *t;

        let mut input = Arr::<f32, 14>::new();

        for (it, p) in input.iter_mut().zip(columns.iter()) {
            *it = *p;
        }

        let r = net.forward_all(input).unwrap();

        println!("晴れの確率 {}%",r[0]);

        if (t && r[0] >= 0.5) || !t && r[0] < 0.5 {
            println!("正解!");
            correct_answers += 1;
        } else {
            println!("不正解...")
        }
    }

    println!("rate = {}",correct_answers as f32 / tests.len() as f32 * 100.);
    debug_assert!(correct_answers as f32 / tests.len() as f32 * 100. >= 73.);
}
#[test]
#[cfg(feature = "cuda")]
fn test_weather_batch_train_for_gpu_double() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f64>::new(0.0, (2f64/14f64).sqrt()).unwrap();
    let n2 = Normal::<f64>::new(0.0, (2f64/100f64).sqrt()).unwrap();
    let n3 = Normal::<f64>::new(0.0, 1f64/100f64.sqrt()).unwrap();

    let memory_pool = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::new(memory_pool).unwrap();

    let net = InputLayerBuilder::<f64,Arr<f64,14>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<14,100>::new().build(l,&device,
            move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,100>::new().build(l,&device,
            move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,1>::new().build(l,&device,
            move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SigmoidBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let mut teachers:Vec<(bool,Vec<f64>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("training")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f64>().is_err())
            .map(|c| c.parse::<f64>().unwrap() / 10000.)
            .collect::<Vec<f64>>();
        if columns.len() < 14 {
            continue;
        }

        teachers.push((t,columns));
    }

    let mut rng = rand::thread_rng();

    let mut correct_answers = 0;

    let lossf = CrossEntropy::new();

    for teachers in teachers.chunks_mut(100).take(1000) {
        for _ in 0..5 {
            teachers.shuffle(&mut rng);

            let mut train_data = Vec::new();

            for (t, columns) in teachers.iter() {
                let t = *t;

                let mut input = Arr::<f64, 14>::new();

                for (it, p) in input.iter_mut().zip(columns.iter()) {
                    *it = *p;
                }

                let mut expected = Arr::new();

                expected[0] = if t {
                    1.
                } else {
                    0.
                };

                train_data.push((expected,input));
            }

            let train_data = train_data.into_iter().fold((Vec::new(),Vec::new()),|mut acc,(e,input)| {
                acc.0.push(e);
                acc.1.push(input);

                acc
            });
            let loss = net.batch_train(train_data.0.into(),train_data.1.into(),&lossf).unwrap();

            println!("total_loss = {}",loss);
        }
    }

    let mut tests:Vec<(bool,Vec<f64>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("testing")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f64>().is_err())
            .map(|c| c.parse::<f64>().unwrap() / 10000.)
            .collect::<Vec<f64>>();
        if columns.len() < 14 {
            continue;
        }

        tests.push((t,columns));
    }

    for (t, columns) in tests.iter() {
        let t = *t;

        let mut input = Arr::<f64, 14>::new();

        for (it, p) in input.iter_mut().zip(columns.iter()) {
            *it = *p;
        }

        let r = net.forward_all(input).unwrap();

        println!("晴れの確率 {}%",r[0]);

        if (t && r[0] >= 0.5) || !t && r[0] < 0.5 {
            println!("正解!");
            correct_answers += 1;
        } else {
            println!("不正解...")
        }
    }

    println!("rate = {}",correct_answers as f64 / tests.len() as f64 * 100.);
    debug_assert!(correct_answers as f64 / tests.len() as f64 * 100. >= 73.);
}
#[test]
fn test_penguins() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/6f32).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, 1f32/50f32.sqrt()).unwrap();

    let device = DeviceCpu::new().unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,6>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<6,50>::new().build(l,&device,
        move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
         &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<50,3>::new().build(l,&device,
        move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let mut targets = HashSet::new();

    targets.insert("Culmen Length (mm)");
    targets.insert("Culmen Depth (mm)");
    targets.insert("Flipper Length (mm)");
    targets.insert("Body Mass (g)");
    targets.insert("Delta 15 N (o/oo)");
    targets.insert("Delta 13 C (o/oo)");

    let mut species:HashMap<&str,usize> = HashMap::new();

    species.insert("Adelie",0);
    species.insert("Chinstrap",1);
    species.insert("Gentoo",2);

    let mut teachers:Vec<(usize,Vec<f32>)> = Vec::new();

    let mut reader =  Reader::from_path(
        Path::new("data")
                .join("penguins")
                .join("training")
                .join("penguins_lter.csv")).unwrap();

    let headers = reader.headers().unwrap().iter().map(|c| c.trim().to_string()).collect::<Vec<String>>();

    for row in reader.records() {
        let columns= headers.iter().zip(row.unwrap().iter()).map(|(f,c)| (f.to_string(),c.to_string())).collect::<Vec<(String,String)>>();
        if columns.len() != 17 {
            continue;
        }

        let s = columns[2].1.split(' ').map(|s| s.to_string()).collect::<Vec<String>>();

        let t = species.get(&s[0] as &str).unwrap();

        let columns = columns.iter()
            .filter(|(f,_)| targets.contains(f.as_str().trim()))
            .map(|(_,c)| c.trim().to_owned())
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap())
            .collect::<Vec<f32>>();
        if columns.len() < 6 {
            continue;
        }
        teachers.push((*t,columns));
    }

    let count = teachers.len() as f32;
    let mut sum = 0f32;

    for (_,row) in teachers.iter() {
        sum += row.iter().fold(0.,|acc,x| acc + x);
    }

    let average = sum / count;

    let mut dev_sum = 0f32;

    for (_,row) in teachers.iter() {
        dev_sum += row.iter().fold(0.,|acc,x| acc + (x - average) * (x -average));
    }

    let dev_sta = (dev_sum / count).sqrt();

    let mut teachers = teachers.iter().map(|(t,row)| {
        (*t,row.iter().map(|&x| (x - average) / dev_sta).collect::<Vec<f32>>())
    }).collect::<Vec<(usize,Vec<f32>)>>();

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    for _ in 0..2 {
        teachers.shuffle(&mut rng);

        for (t, columns) in teachers.iter() {
            let t = *t;

            let mut input = Arr::<f32,6>::new();

            for (it, p) in input.iter_mut().zip(columns.iter()) {
                *it = *p;
            }

            let mut expected = Arr::new();

            expected[t] = 1f32;

            let lossf = CrossEntropyMulticlass::new();

            net.train(expected, input, &lossf).unwrap();
        }
    }

    let mut tests:Vec<(usize,Vec<f32>)> = Vec::new();

    let mut reader =  Reader::from_path(
        Path::new("data")
                .join("penguins")
                .join("testing")
                .join("penguins_lter.csv")).unwrap();

    let headers = reader.headers().unwrap().iter().map(|c| c.trim().to_string()).collect::<Vec<String>>();

    for row in reader.records() {
        let columns = headers.iter().zip(row.unwrap().iter()).map(|(f,c)| (f.to_string(),c.to_string())).collect::<Vec<(String,String)>>();

        if columns.len() != 17 {
            continue;
        }

        let s = columns[2].1.split(' ').map(|c| c.to_string()).collect::<Vec<String>>();

        let t = species.get(&s[0] as &str).unwrap();

        let columns = columns.iter()
            .filter(|(f,_)| targets.contains(f.as_str().trim()))
            .map(|(_,c)| c.trim().to_owned())
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap())
            .collect::<Vec<f32>>();
        if columns.len() < 6 {
            continue;
        }
        tests.push((*t,columns));
    }

    let count = tests.len() as f32;

    let mut sum = 0f32;

    for (_,row) in tests.iter() {
        sum += row.iter().fold(0.,|acc,x| acc + x);
    }

    let average = sum / count;

    let mut dev_sum = 0f32;

    for (_,row) in tests.iter() {
        dev_sum += row.iter().fold(0.,|acc,x| acc + (x - average) * (x -average));
    }

    let dev_sta = (dev_sum / count).sqrt();

    let tests = tests.iter().map(|(t,row)| {
        (*t,row.iter().map(|&x| (x - average) / dev_sta).collect::<Vec<f32>>())
    }).collect::<Vec<(usize,Vec<f32>)>>();

    let mut correct_answers = 0;

    for (t, columns) in tests.iter() {
        let t = *t;

        let mut input = Arr::<f32, 6>::new();

        for (it, p) in input.iter_mut().zip(columns.iter()) {
            *it = *p;
        }

        let r = net.forward_all(input).unwrap();

        let r = r.iter().enumerate().fold((0, 0.0), |acc, (n, &t)| {
            if t > acc.1 {
                (n, t)
            } else {
                acc
            }
        }).0;

        if r == t {
            correct_answers += 1;
        }
    }

    println!("correct_answers = {}",correct_answers);
    let rate = correct_answers as f32 * 100f32 / tests.len() as f32;
    print!("rate = {}",rate);
    debug_assert!(rate > 26.);
}
#[test]
#[cfg(feature = "cuda")]
fn test_penguins_for_gpu() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/6f32).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, 1f32/50f32.sqrt()).unwrap();

    let memory_pool = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::new(memory_pool).unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,6>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<6,50>::new().build(l,&device,
            move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<50,3>::new().build(l,&device,
            move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let mut targets = HashSet::new();

    targets.insert("Culmen Length (mm)");
    targets.insert("Culmen Depth (mm)");
    targets.insert("Flipper Length (mm)");
    targets.insert("Body Mass (g)");
    targets.insert("Delta 15 N (o/oo)");
    targets.insert("Delta 13 C (o/oo)");

    let mut species:HashMap<&str,usize> = HashMap::new();

    species.insert("Adelie",0);
    species.insert("Chinstrap",1);
    species.insert("Gentoo",2);

    let mut teachers:Vec<(usize,Vec<f32>)> = Vec::new();

    let mut reader =  Reader::from_path(
        Path::new("data")
            .join("penguins")
            .join("training")
            .join("penguins_lter.csv")).unwrap();

    let headers = reader.headers().unwrap().iter().map(|c| c.trim().to_string()).collect::<Vec<String>>();

    for row in reader.records() {
        let columns= headers.iter().zip(row.unwrap().iter()).map(|(f,c)| (f.to_string(),c.to_string())).collect::<Vec<(String,String)>>();
        if columns.len() != 17 {
            continue;
        }

        let s = columns[2].1.split(' ').map(|s| s.to_string()).collect::<Vec<String>>();

        let t = species.get(&s[0] as &str).unwrap();

        let columns = columns.iter()
            .filter(|(f,_)| targets.contains(f.as_str().trim()))
            .map(|(_,c)| c.trim().to_owned())
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap())
            .collect::<Vec<f32>>();
        if columns.len() < 6 {
            continue;
        }
        teachers.push((*t,columns));
    }

    let count = teachers.len() as f32;
    let mut sum = 0f32;

    for (_,row) in teachers.iter() {
        sum += row.iter().fold(0.,|acc,x| acc + x);
    }

    let average = sum / count;

    let mut dev_sum = 0f32;

    for (_,row) in teachers.iter() {
        dev_sum += row.iter().fold(0.,|acc,x| acc + (x - average) * (x -average));
    }

    let dev_sta = (dev_sum / count).sqrt();

    let mut teachers = teachers.iter().map(|(t,row)| {
        (*t,row.iter().map(|&x| (x - average) / dev_sta).collect::<Vec<f32>>())
    }).collect::<Vec<(usize,Vec<f32>)>>();

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    for _ in 0..2 {
        teachers.shuffle(&mut rng);

        for (t, columns) in teachers.iter() {
            let t = *t;

            let mut input = Arr::<f32,6>::new();

            for (it, p) in input.iter_mut().zip(columns.iter()) {
                *it = *p;
            }

            let mut expected = Arr::new();

            expected[t] = 1f32;

            let lossf = CrossEntropyMulticlass::new();

            net.train(expected, input, &lossf).unwrap();
        }
    }

    let mut tests:Vec<(usize,Vec<f32>)> = Vec::new();

    let mut reader =  Reader::from_path(
        Path::new("data")
            .join("penguins")
            .join("testing")
            .join("penguins_lter.csv")).unwrap();

    let headers = reader.headers().unwrap().iter().map(|c| c.trim().to_string()).collect::<Vec<String>>();

    for row in reader.records() {
        let columns = headers.iter().zip(row.unwrap().iter()).map(|(f,c)| (f.to_string(),c.to_string())).collect::<Vec<(String,String)>>();

        if columns.len() != 17 {
            continue;
        }

        let s = columns[2].1.split(' ').map(|c| c.to_string()).collect::<Vec<String>>();

        let t = species.get(&s[0] as &str).unwrap();

        let columns = columns.iter()
            .filter(|(f,_)| targets.contains(f.as_str().trim()))
            .map(|(_,c)| c.trim().to_owned())
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap())
            .collect::<Vec<f32>>();
        if columns.len() < 6 {
            continue;
        }
        tests.push((*t,columns));
    }

    let count = tests.len() as f32;

    let mut sum = 0f32;

    for (_,row) in tests.iter() {
        sum += row.iter().fold(0.,|acc,x| acc + x);
    }

    let average = sum / count;

    let mut dev_sum = 0f32;

    for (_,row) in tests.iter() {
        dev_sum += row.iter().fold(0.,|acc,x| acc + (x - average) * (x -average));
    }

    let dev_sta = (dev_sum / count).sqrt();

    let tests = tests.iter().map(|(t,row)| {
        (*t,row.iter().map(|&x| (x - average) / dev_sta).collect::<Vec<f32>>())
    }).collect::<Vec<(usize,Vec<f32>)>>();

    let mut correct_answers = 0;

    for (t, columns) in tests.iter() {
        let t = *t;

        let mut input = Arr::<f32, 6>::new();

        for (it, p) in input.iter_mut().zip(columns.iter()) {
            *it = *p;
        }

        let r = net.forward_all(input).unwrap();

        let r = r.iter().enumerate().fold((0, 0.0), |acc, (n, &t)| {
            if t > acc.1 {
                (n, t)
            } else {
                acc
            }
        }).0;

        if r == t {
            correct_answers += 1;
        }
    }

    println!("correct_answers = {}",correct_answers);
    let rate = correct_answers as f32 * 100f32 / tests.len() as f32;
    print!("rate = {}",rate);
    debug_assert!(rate > 26.);
}

#[test]
#[cfg(feature = "cuda")]
fn test_weather_for_gpu() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/14f32).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, 1f32/100f32.sqrt()).unwrap();

    let device = DeviceGpu::new(&SHARED_MEMORY_POOL.clone()).unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,14>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<14,100>::new().build(l,&device,
            move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,1>::new().build(l,&device,
            move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SigmoidBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let mut teachers:Vec<(bool,Vec<f32>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("training")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap() / 10000.)
            .collect::<Vec<f32>>();
        if columns.len() < 14 {
            continue;
        }

        teachers.push((t,columns));
    }

    let mut rng = rand::thread_rng();

    let mut correct_answers = 0;

    teachers.shuffle(&mut rng);

    for _ in 0..1 {
        teachers.shuffle(&mut rng);

        for (t, columns) in teachers.iter() {
            let t = *t;

            let mut input = Arr::<f32,14>::new();

            for (it, p) in input.iter_mut().zip(columns.iter()) {
                *it = *p;
            }

            let mut expected = Arr::new();

            expected[0] = if t {
                1.
            } else {
                0.
            };

            let lossf = CrossEntropy::new();

            net.train(expected, input, &lossf).unwrap();
        }
    }

    let mut tests:Vec<(bool,Vec<f32>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("testing")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap() / 10000.)
            .collect::<Vec<f32>>();
        if columns.len() < 14 {
            continue;
        }

        tests.push((t,columns));
    }

    for (t, columns) in tests.iter() {
        let t = *t;

        let mut input = Arr::<f32, 14>::new();

        for (it, p) in input.iter_mut().zip(columns.iter()) {
            *it = *p;
        }

        let r = net.forward_all(input).unwrap();

        println!("晴れの確率 {}%",r[0]);

        if (t && r[0] >= 0.5) || !t && r[0] < 0.5 {
            println!("正解!");
            correct_answers += 1;
        } else {
            println!("不正解...");
        }
    }

    println!("rate = {}",correct_answers as f32 / tests.len() as f32 * 100.);
    debug_assert!(correct_answers as f32 / tests.len() as f32 * 100. >= 73.);
}
#[test]
#[cfg(feature = "cuda")]
fn test_weather_by_forward_diff_for_gpu() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/14f32).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, 1f32/100f32.sqrt()).unwrap();

    let device = DeviceGpu::new(&SHARED_MEMORY_POOL.clone()).unwrap();

    type A = MemoryPoolAllocator<DeviceAlloc>;

    let net = DiffInputLayerBuilder::<f32,Arr<f32,14>,DiffArr<f32,14>,CudaTensor1dPtr<f32,A,100>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        DiffLinearLayerBuilder::<14,100>::new().build(l,&device,
            move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,1>::new().build(l,&device,
            move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SigmoidBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let mut teachers:Vec<(bool,Vec<f32>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("training")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap() / 10000.)
            .collect::<Vec<f32>>();
        if columns.len() < 14 {
            continue;
        }

        teachers.push((t,columns));
    }

    let mut rng = rand::thread_rng();

    let mut correct_answers = 0;

    teachers.shuffle(&mut rng);

    for _ in 0..1 {
        teachers.shuffle(&mut rng);

        for (t, columns) in teachers.iter() {
            let t = *t;

            let mut input = Arr::<f32,14>::new();

            for (it, p) in input.iter_mut().zip(columns.iter()) {
                *it = *p;
            }

            let mut expected = Arr::new();

            expected[0] = if t {
                1.
            } else {
                0.
            };

            let lossf = CrossEntropy::new();

            net.train(expected, input, &lossf).unwrap();
        }
    }

    let mut tests:Vec<(bool,Vec<f32>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("testing")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap() / 10000.)
            .collect::<Vec<f32>>();
        if columns.len() < 14 {
            continue;
        }

        tests.push((t,columns));
    }

    let mut prev:CudaTensor1dPtr<f32,A,100> = CudaTensor1dPtr::<f32,A,100>::new(&SHARED_MEMORY_POOL).unwrap();

    let mut initial = true;

    for (t, columns) in tests.iter() {
        let t = *t;

        let mut input = Arr::<f32, 14>::new();

        for (it, p) in input.iter_mut().zip(columns.iter()) {
            *it = *p;
        }

        if initial {
            let po = {
                let input = input.clone();
                net.partial_forward(input).unwrap()
            };

            let r = net.forward_all(input).unwrap()[0];

            if (t && r >= 0.5) || !t && r < 0.5 {
                correct_answers += 1;
            }

            prev = po;
            initial = false;
        } else {
            let p = Arr::<f32,100>::try_from(prev.read_to_vec().unwrap()).unwrap();

            let d = input.iter().enumerate().zip(p.iter())
                .filter(|((_, &input), &p)| input != p)
                .map(|((index, &input), &p)| (index, input - p))
                .fold(DiffArr::new(), |mut acc, (i, d)| {
                    acc.push(i, d).unwrap();
                    acc
                });

            let po = {
                let d = d.clone();
                net.partial_forward_by_diff(d, &prev).unwrap()
            };

            let r = net.forward_diff(d, &prev).unwrap()[0];

            if (t && r >= 0.5) || !t && r < 0.5 {
                correct_answers += 1;
            }

            prev = po;
        }
    }

    println!("rate = {}",correct_answers as f32 / tests.len() as f32 * 100.);
    debug_assert!(correct_answers as f32 / tests.len() as f32 * 100. >= 73.);
}
#[test]
#[cfg(feature = "cuda")]
fn test_weather_by_forward_diff_for_gpu_for_continue_forward() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/14f32).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, 1f32/100f32.sqrt()).unwrap();

    let device = DeviceGpu::new(&SHARED_MEMORY_POOL.clone()).unwrap();

    type A = MemoryPoolAllocator<DeviceAlloc>;

    let net = DiffInputLayerBuilder::<f32,Arr<f32,14>,DiffArr<f32,14>,CudaTensor1dPtr<f32,A,100>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        DiffLinearLayerBuilder::<14,100>::new().build(l,&device,
                                                      move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                      &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);
        assert_continue_forward(&l);

        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);
        assert_continue_forward(&l);

        let rnd = rnd.clone();
        LinearLayerBuilder::<100,1>::new().build(l,&device,
                                                 move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                 &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);
        assert_continue_forward(&l);

        ActivationLayer::new(l,SigmoidBuilder::new(&device),&device)
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_loss(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);
        assert_continue_forward(&l);

        LinearOutputLayer::new(l,&device).unwrap()
    });

    let mut teachers:Vec<(bool,Vec<f32>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("training")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap() / 10000.)
            .collect::<Vec<f32>>();
        if columns.len() < 14 {
            continue;
        }

        teachers.push((t,columns));
    }

    let mut rng = rand::thread_rng();

    let mut correct_answers = 0;

    teachers.shuffle(&mut rng);

    for _ in 0..1 {
        teachers.shuffle(&mut rng);

        for (t, columns) in teachers.iter() {
            let t = *t;

            let mut input = Arr::<f32,14>::new();

            for (it, p) in input.iter_mut().zip(columns.iter()) {
                *it = *p;
            }

            let mut expected = Arr::new();

            expected[0] = if t {
                1.
            } else {
                0.
            };

            let lossf = CrossEntropy::new();

            net.train(expected, input, &lossf).unwrap();
        }
    }

    let mut tests:Vec<(bool,Vec<f32>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("testing")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap() / 10000.)
            .collect::<Vec<f32>>();
        if columns.len() < 14 {
            continue;
        }

        tests.push((t,columns));
    }

    let mut prev:CudaTensor1dPtr<f32,A,100> = CudaTensor1dPtr::<f32,A,100>::new(&SHARED_MEMORY_POOL).unwrap();

    let mut initial = true;

    for (t, columns) in tests.iter() {
        let t = *t;

        let mut input = Arr::<f32, 14>::new();

        for (it, p) in input.iter_mut().zip(columns.iter()) {
            *it = *p;
        }

        if initial {
            let po = {
                let input = input.clone();
                net.partial_forward(input).unwrap()
            };

            let r = net.forward_all(input).unwrap()[0];

            if (t && r >= 0.5) || !t && r < 0.5 {
                correct_answers += 1;
            }

            prev = po;
            initial = false;
        } else {
            let p = Arr::<f32,100>::try_from(prev.read_to_vec().unwrap()).unwrap();

            let d = input.iter().enumerate().zip(p.iter())
                .filter(|((_, &input), &p)| input != p)
                .map(|((index, &input), &p)| (index, input - p))
                .fold(DiffArr::new(), |mut acc, (i, d)| {
                    acc.push(i, d).unwrap();
                    acc
                });

            let po = net.partial_forward_by_diff(d, &prev).unwrap();

            let r = net.continue_forward(&po).unwrap()[0];

            if (t && r >= 0.5) || !t && r < 0.5 {
                correct_answers += 1;
            }

            prev = po;
        }
    }

    println!("rate = {}",correct_answers as f32 / tests.len() as f32 * 100.);
    debug_assert!(correct_answers as f32 / tests.len() as f32 * 100. >= 73.);
}
#[test]
#[cfg(feature = "cuda")]
fn test_penguins_for_gpu_double() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f64>::new(0.0, (2f64/6f64).sqrt()).unwrap();
    let n2 = Normal::<f64>::new(0.0, 1f64/50f64.sqrt()).unwrap();

    let memory_pool = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::new(memory_pool).unwrap();

    let net = InputLayerBuilder::<f64,Arr<f64,6>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<6,50>::new().build(l,&device,
            move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<50,3>::new().build(l,&device,
            move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let mut targets = HashSet::new();

    targets.insert("Culmen Length (mm)");
    targets.insert("Culmen Depth (mm)");
    targets.insert("Flipper Length (mm)");
    targets.insert("Body Mass (g)");
    targets.insert("Delta 15 N (o/oo)");
    targets.insert("Delta 13 C (o/oo)");

    let mut species:HashMap<&str,usize> = HashMap::new();

    species.insert("Adelie",0);
    species.insert("Chinstrap",1);
    species.insert("Gentoo",2);

    let mut teachers:Vec<(usize,Vec<f64>)> = Vec::new();

    let mut reader =  Reader::from_path(
        Path::new("data")
            .join("penguins")
            .join("training")
            .join("penguins_lter.csv")).unwrap();

    let headers = reader.headers().unwrap().iter().map(|c| c.trim().to_string()).collect::<Vec<String>>();

    for row in reader.records() {
        let columns= headers.iter().zip(row.unwrap().iter()).map(|(f,c)| (f.to_string(),c.to_string())).collect::<Vec<(String,String)>>();
        if columns.len() != 17 {
            continue;
        }

        let s = columns[2].1.split(' ').map(|s| s.to_string()).collect::<Vec<String>>();

        let t = species.get(&s[0] as &str).unwrap();

        let columns = columns.iter()
            .filter(|(f,_)| targets.contains(f.as_str().trim()))
            .map(|(_,c)| c.trim().to_owned())
            .filter(|c| !c.parse::<f64>().is_err())
            .map(|c| c.parse::<f64>().unwrap())
            .collect::<Vec<f64>>();
        if columns.len() < 6 {
            continue;
        }
        teachers.push((*t,columns));
    }

    let count = teachers.len() as f64;
    let mut sum = 0f64;

    for (_,row) in teachers.iter() {
        sum += row.iter().fold(0.,|acc,x| acc + x);
    }

    let average = sum / count;

    let mut dev_sum = 0f64;

    for (_,row) in teachers.iter() {
        dev_sum += row.iter().fold(0.,|acc,x| acc + (x - average) * (x -average));
    }

    let dev_sta = (dev_sum / count).sqrt();

    let mut teachers = teachers.iter().map(|(t,row)| {
        (*t,row.iter().map(|&x| (x - average) / dev_sta).collect::<Vec<f64>>())
    }).collect::<Vec<(usize,Vec<f64>)>>();

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    for _ in 0..2 {
        teachers.shuffle(&mut rng);

        for (t, columns) in teachers.iter() {
            let t = *t;

            let mut input = Arr::<f64,6>::new();

            for (it, p) in input.iter_mut().zip(columns.iter()) {
                *it = *p;
            }

            let mut expected = Arr::new();

            expected[t] = 1f64;

            let lossf = CrossEntropyMulticlass::new();

            net.train(expected, input, &lossf).unwrap();
        }
    }

    let mut tests:Vec<(usize,Vec<f64>)> = Vec::new();

    let mut reader =  Reader::from_path(
        Path::new("data")
            .join("penguins")
            .join("testing")
            .join("penguins_lter.csv")).unwrap();

    let headers = reader.headers().unwrap().iter().map(|c| c.trim().to_string()).collect::<Vec<String>>();

    for row in reader.records() {
        let columns = headers.iter().zip(row.unwrap().iter()).map(|(f,c)| (f.to_string(),c.to_string())).collect::<Vec<(String,String)>>();

        if columns.len() != 17 {
            continue;
        }

        let s = columns[2].1.split(' ').map(|c| c.to_string()).collect::<Vec<String>>();

        let t = species.get(&s[0] as &str).unwrap();

        let columns = columns.iter()
            .filter(|(f,_)| targets.contains(f.as_str().trim()))
            .map(|(_,c)| c.trim().to_owned())
            .filter(|c| !c.parse::<f64>().is_err())
            .map(|c| c.parse::<f64>().unwrap())
            .collect::<Vec<f64>>();
        if columns.len() < 6 {
            continue;
        }
        tests.push((*t,columns));
    }

    let count = tests.len() as f64;

    let mut sum = 0f64;

    for (_,row) in tests.iter() {
        sum += row.iter().fold(0.,|acc,x| acc + x);
    }

    let average = sum / count;

    let mut dev_sum = 0f64;

    for (_,row) in tests.iter() {
        dev_sum += row.iter().fold(0.,|acc,x| acc + (x - average) * (x -average));
    }

    let dev_sta = (dev_sum / count).sqrt();

    let tests = tests.iter().map(|(t,row)| {
        (*t,row.iter().map(|&x| (x - average) / dev_sta).collect::<Vec<f64>>())
    }).collect::<Vec<(usize,Vec<f64>)>>();

    let mut correct_answers = 0;

    for (t, columns) in tests.iter() {
        let t = *t;

        let mut input = Arr::<f64, 6>::new();

        for (it, p) in input.iter_mut().zip(columns.iter()) {
            *it = *p;
        }

        let r = net.forward_all(input).unwrap();

        let r = r.iter().enumerate().fold((0, 0.0), |acc, (n, &t)| {
            if t > acc.1 {
                (n, t)
            } else {
                acc
            }
        }).0;

        if r == t {
            correct_answers += 1;
        }
    }

    println!("correct_answers = {}",correct_answers);
    let rate = correct_answers as f64 * 100f64 / tests.len() as f64;
    print!("rate = {}",rate);
    debug_assert!(rate > 26.);
}

#[test]
#[cfg(feature = "cuda")]
fn test_weather_for_gpu_double() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f64>::new(0.0, (2f64/14f64).sqrt()).unwrap();
    let n2 = Normal::<f64>::new(0.0, 1f64/100f64.sqrt()).unwrap();

    let device = DeviceGpu::new(&SHARED_MEMORY_POOL.clone()).unwrap();

    let net = InputLayerBuilder::<f64,Arr<f64,14>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<14,100>::new().build(l,&device,
            move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,1>::new().build(l,&device,
            move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SigmoidBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let mut teachers:Vec<(bool,Vec<f64>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("training")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f64>().is_err())
            .map(|c| c.parse::<f64>().unwrap() / 10000.)
            .collect::<Vec<f64>>();
        if columns.len() < 14 {
            continue;
        }

        teachers.push((t,columns));
    }

    let mut rng = rand::thread_rng();

    let mut correct_answers = 0;

    teachers.shuffle(&mut rng);

    for _ in 0..1 {
        teachers.shuffle(&mut rng);

        for (t, columns) in teachers.iter() {
            let t = *t;

            let mut input = Arr::<f64,14>::new();

            for (it, p) in input.iter_mut().zip(columns.iter()) {
                *it = *p;
            }

            let mut expected = Arr::new();

            expected[0] = if t {
                1.
            } else {
                0.
            };

            let lossf = CrossEntropy::new();

            net.train(expected, input, &lossf).unwrap();
        }
    }

    let mut tests:Vec<(bool,Vec<f64>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("testing")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f64>().is_err())
            .map(|c| c.parse::<f64>().unwrap() / 10000.)
            .collect::<Vec<f64>>();
        if columns.len() < 14 {
            continue;
        }

        tests.push((t,columns));
    }

    for (t, columns) in tests.iter() {
        let t = *t;

        let mut input = Arr::<f64, 14>::new();

        for (it, p) in input.iter_mut().zip(columns.iter()) {
            *it = *p;
        }

        let r = net.forward_all(input).unwrap();

        println!("晴れの確率 {}%",r[0]);

        if (t && r[0] >= 0.5) || !t && r[0] < 0.5 {
            println!("正解!");
            correct_answers += 1;
        } else {
            println!("不正解...");
        }
    }

    println!("rate = {}",correct_answers as f64 / tests.len() as f64 * 100.);
    debug_assert!(correct_answers as f64 / tests.len() as f64 * 100. >= 73.);
}
#[test]
#[cfg(feature = "cuda")]
fn test_weather_by_forward_diff_for_gpu_double() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f64>::new(0.0, (2f64/14f64).sqrt()).unwrap();
    let n2 = Normal::<f64>::new(0.0, 1f64/100f64.sqrt()).unwrap();

    let device = DeviceGpu::new(&SHARED_MEMORY_POOL.clone()).unwrap();

    type A = MemoryPoolAllocator<DeviceAlloc>;
    let net = DiffInputLayerBuilder::<f64,Arr<f64,14>,DiffArr<f64,14>,CudaTensor1dPtr<f64,A,100>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        DiffLinearLayerBuilder::<14,100>::new().build(l,&device,
            move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,1>::new().build(l,&device,
            move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SigmoidBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let mut teachers:Vec<(bool,Vec<f64>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("training")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f64>().is_err())
            .map(|c| c.parse::<f64>().unwrap() / 10000.)
            .collect::<Vec<f64>>();
        if columns.len() < 14 {
            continue;
        }

        teachers.push((t,columns));
    }

    let mut rng = rand::thread_rng();

    let mut correct_answers = 0;

    teachers.shuffle(&mut rng);

    for _ in 0..1 {
        teachers.shuffle(&mut rng);

        for (t, columns) in teachers.iter() {
            let t = *t;

            let mut input = Arr::<f64,14>::new();

            for (it, p) in input.iter_mut().zip(columns.iter()) {
                *it = *p;
            }

            let mut expected = Arr::new();

            expected[0] = if t {
                1.
            } else {
                0.
            };

            let lossf = CrossEntropy::new();

            net.train(expected, input, &lossf).unwrap();
        }
    }

    let mut tests:Vec<(bool,Vec<f64>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("testing")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f64>().is_err())
            .map(|c| c.parse::<f64>().unwrap() / 10000.)
            .collect::<Vec<f64>>();
        if columns.len() < 14 {
            continue;
        }

        tests.push((t,columns));
    }

    let mut prev:CudaTensor1dPtr<f64,A,100> = CudaTensor1dPtr::<f64,A,100>::new(&SHARED_MEMORY_POOL).unwrap();
    let mut initial = true;

    for (t, columns) in tests.iter() {
        let t = *t;

        let mut input = Arr::<f64, 14>::new();

        for (it, p) in input.iter_mut().zip(columns.iter()) {
            *it = *p;
        }

        if initial {
            let po = {
                let input = input.clone();
                net.partial_forward(input).unwrap()
            };

            let r = net.forward_all(input).unwrap()[0];

            if (t && r >= 0.5) || !t && r < 0.5 {
                correct_answers += 1;
            }

            prev = po;
            initial = false;
        } else {
            let p = Arr::<f64,100>::try_from(prev.read_to_vec().unwrap()).unwrap();

            let d = input.iter().enumerate().zip(p.iter())
                .filter(|((_,&input),&p)| input != p)
                .map(|((index,&input),&p)| (index,input - p))
                .fold(DiffArr::new(),| mut acc,(i,d) | {
                    acc.push(i,d).unwrap();
                    acc
                });

            let po = {
                let d = d.clone();
                net.partial_forward_by_diff(d, &prev).unwrap()
            };

            let r = net.forward_diff(d,&prev).unwrap()[0];

            if (t && r >= 0.5) || !t && r < 0.5 {
                correct_answers += 1;
            }

            prev = po;
        }
    }

    println!("rate = {}",correct_answers as f64 / tests.len() as f64 * 100.);

    debug_assert!(correct_answers as f64 / tests.len() as f64 * 100. >= 73.);
}
#[test]
fn test_mnist_sigmoid_and_crossentropy() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/(100f32)).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(100f32).sqrt()).unwrap();

    let device = DeviceCpu::new().unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },100>::new().build(l,&device,
            move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,100>::new().build(l,&device,
            move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,1>::new().build(l,&device,
            move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SigmoidBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let mut teachers:Vec<(usize,PathBuf)> = Vec::new();

    for n in 0..10 {
        for entry in fs::read_dir(Path::new("mnist")
            .join("mnist_png")
            .join("training")
            .join(n.to_string())).unwrap() {
            let path = entry.unwrap().path();

            teachers.push((n, path));
        }
    }

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let mut teachers = teachers.into_iter().take(60000).collect::<Vec<(usize,PathBuf)>>();

    for _ in 0..5 {
        let mut total_loss = 0.;
        let mut count = 0;

        teachers.shuffle(&mut rng);

        for teachers in teachers.chunks(200) {
            count += 1;

            let batch_data = teachers.iter().map(|(n, path)| {
                let img = image::io::Reader::open(path).unwrap().decode().unwrap();

                let pixels = img.as_bytes();
        
                let n = *n;
        
                let mut input = Arr::<f32, 784>::new();
        
                for (it, &p) in input.iter_mut().zip(pixels) {
                    *it = p as f32 / 255.;
                }
        
                let mut expected = Arr::new();

                expected[0] = if n % 2 == 0 {
                    1.0
                } else {
                    0.0
                };

                (expected, input)
            }).fold((Vec::<Arr<f32, 1>>::new(), Vec::<Arr<f32, 784>>::new(), ), |mut acc, (e, i)| {
                acc.0.push(e);
                acc.1.push(i);
                acc
            });

            let lossf = CrossEntropy::new();

            let loss = net.batch_train(batch_data.0.into(), batch_data.1.clone().into(), &lossf).unwrap();
            total_loss += loss;

            let _ = net.batch_forward(batch_data.1.into()).unwrap();
        }
        println!("total_loss = {}", total_loss);
        println!("loss_average = {}", total_loss as f32 / count as f32);
    }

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

    let count = tests.iter().len().min(100);

    for (n, path) in tests.iter().take(100) {
        let img = image::io::Reader::open(path).unwrap().decode().unwrap();

        let pixels = img.as_bytes();

        let n = *n;

        let mut input = Arr::<f32, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = p as f32 / 255.;
        }

        let r = net.forward_all(input).unwrap();

        println!("n = {}, r = {}",n,r[0]);

        if (n % 2 == 0 && r[0] >= 0.5) || (n % 2 == 1 && r[0] < 0.5){
            correct_answers += 1;
        }
    }

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. >= 80.)
}
#[test]
#[cfg(feature = "cuda")]
fn test_mnist_sigmoid_and_crossentropy_for_gpu() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/(100f32)).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(100f32).sqrt()).unwrap();

    let memory_pool = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::new(memory_pool).unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },100>::new().build(l,&device,
            move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,100>::new().build(l,&device,
            move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,1>::new().build(l,&device,
            move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SigmoidBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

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

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let mut teachers = teachers.into_iter().take(60000).collect::<Vec<(usize,PathBuf)>>();

    for _ in 0..5 {
        let mut total_loss = 0.;
        let mut count = 0;

        teachers.shuffle(&mut rng);

        for teachers in teachers.chunks(200) {
            count += 1;

            let batch_data = teachers.iter().map(|(n, path)| {
                let img = image::io::Reader::open(path).unwrap().decode().unwrap();

                let pixels = img.as_bytes();
        
                let n = *n;
        
                let mut input = Arr::<f32, 784>::new();
        
                for (it, &p) in input.iter_mut().zip(pixels) {
                    *it = p as f32 / 255.;
                }
        
                let mut expected = Arr::new();

                expected[0] = if n % 2 == 0 {
                    1.0
                } else {
                    0.0
                };

                (expected, input)
            }).fold((Vec::<Arr<f32, 1>>::new(), Vec::<Arr<f32, 784>>::new(), ), |mut acc, (e, i)| {
                acc.0.push(e);
                acc.1.push(i);
                acc
            });

            let lossf = CrossEntropy::new();

            let loss = net.batch_train(batch_data.0.into(), batch_data.1.clone().into(), &lossf).unwrap();
            total_loss += loss;

            let _ = net.batch_forward(batch_data.1.into()).unwrap();
        }
        println!("total_loss = {}", total_loss);
        println!("loss_average = {}", total_loss as f32 / count as f32);
    }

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

    let count = tests.iter().len().min(100);

    for (n, path) in tests.iter().take(100) {
        let img = image::io::Reader::open(path).unwrap().decode().unwrap();

        let pixels = img.as_bytes();

        let n = *n;

        let mut input = Arr::<f32, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = p as f32 / 255.;
        }

        let r = net.forward_all(input).unwrap();

        println!("n = {}, r = {}",n,r[0]);

        if (n % 2 == 0 && r[0] >= 0.5) || (n % 2 == 1 && r[0] < 0.5){
            correct_answers += 1;
        }
    }

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. >= 80.)
}
#[test]
fn test_mnist_tanh_and_relu_and_mse() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/(100f32)).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(100f32).sqrt()).unwrap();

    let device = DeviceCpu::new().unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },100>::new().build(l,&device,
            move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,100>::new().build(l,&device,
            move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,1>::new().build(l,&device,
            move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,TanhBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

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

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let mut teachers = teachers.into_iter().take(60000).collect::<Vec<(usize,PathBuf)>>();

    for _ in 0..5 {
        let mut total_loss = 0.;
        let mut count = 0;

        teachers.shuffle(&mut rng);

        for teachers in teachers.chunks(200) {
            count += 1;

            let batch_data = teachers.iter().map(|(n, path)| {
                let img = image::io::Reader::open(path).unwrap().decode().unwrap();

                let pixels = img.as_bytes();
        
                let n = *n;
        
                let mut input = Arr::<f32, 784>::new();
        
                for (it, &p) in input.iter_mut().zip(pixels) {
                    *it = p as f32 / 255.;
                }
        
                let mut expected = Arr::new();

                expected[0] = if n % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };

                (expected, input)
            }).fold((Vec::<Arr<f32, 1>>::new(), Vec::<Arr<f32, 784>>::new(), ), |mut acc, (e, i)| {
                acc.0.push(e);
                acc.1.push(i);
                acc
            });

            let lossf = Mse::new();

            let loss = net.batch_train(batch_data.0.into(), batch_data.1.clone().into(), &lossf).unwrap();
            total_loss += loss;

            let _ = net.batch_forward(batch_data.1.into()).unwrap();
        }
        println!("total_loss = {}", total_loss);
        println!("loss_average = {}", total_loss as f32 / count as f32);
    }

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

    let count = tests.iter().len().min(100);

    for (n, path) in tests.iter().take(100) {
        let img = image::io::Reader::open(path).unwrap().decode().unwrap();

        let pixels = img.as_bytes();

        let n = *n;

        let mut input = Arr::<f32, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = p as f32 / 255.;
        }

        let r = net.forward_all(input).unwrap();

        println!("n = {}, r = {}",n,r[0]);

        if (n % 2 == 0 && r[0] >= 0.0) || (n % 2 == 1 && r[0] < 0.0){
            correct_answers += 1;
        }
    }

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. >= 80.)
}
#[test]
#[cfg(feature = "cuda")]
fn test_mnist_tanh_and_relu_and_mse_for_gpu() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/(100f32)).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(100f32).sqrt()).unwrap();

    let memory_pool = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::new(memory_pool).unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },100>::new().build(l,&device,
            move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,100>::new().build(l,&device,
            move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,1>::new().build(l,&device,
            move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,TanhBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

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

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let mut teachers = teachers.into_iter().take(60000).collect::<Vec<(usize,PathBuf)>>();

    for _ in 0..5 {
        let mut total_loss = 0.;
        let mut count = 0;

        teachers.shuffle(&mut rng);

        for teachers in teachers.chunks(200) {
            count += 1;

            let batch_data = teachers.iter().map(|(n, path)| {
                let img = image::io::Reader::open(path).unwrap().decode().unwrap();

                let pixels = img.as_bytes();
        
                let n = *n;
        
                let mut input = Arr::<f32, 784>::new();
        
                for (it, &p) in input.iter_mut().zip(pixels) {
                    *it = p as f32 / 255.;
                }

                let mut expected = Arr::new();

                expected[0] = if n % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };

                (expected, input)
            }).fold((Vec::<Arr<f32, 1>>::new(), Vec::<Arr<f32, 784>>::new(), ), |mut acc, (e, i)| {
                acc.0.push(e);
                acc.1.push(i);
                acc
            });

            let lossf = Mse::new();

            let loss = net.batch_train(batch_data.0.into(), batch_data.1.clone().into(), &lossf).unwrap();
            total_loss += loss;

            let _ = net.batch_forward(batch_data.1.into()).unwrap();
        }
        println!("total_loss = {}", total_loss);
        println!("loss_average = {}", total_loss as f32 / count as f32);
    }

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

    let count = tests.iter().len().min(100);

    for (n, path) in tests.iter().take(100) {
        let img = image::io::Reader::open(path).unwrap().decode().unwrap();

        let pixels = img.as_bytes();

        let n = *n;

        let mut input = Arr::<f32, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = p as f32 / 255.;
        }

        let r = net.forward_all(input).unwrap();

        println!("n = {}, r = {}",n,r[0]);

        if (n % 2 == 0 && r[0] >= 0.0) || (n % 2 == 1 && r[0] < 0.0){
            correct_answers += 1;
        }
    }

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. >= 80.)
}
#[test]
fn test_mnist_tanh_and_swish_and_mse() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/(100f32)).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(100f32).sqrt()).unwrap();

    let device = DeviceCpu::new().unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device,).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },100>::new().build(l,&device,
            move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SwishBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,100>::new().build(l,&device,
            move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SwishBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,1>::new().build(l,&device,
            move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,TanhBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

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

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let mut teachers = teachers.into_iter().take(60000).collect::<Vec<(usize,PathBuf)>>();

    for _ in 0..5 {
        let mut total_loss = 0.;
        let mut count = 0;

        teachers.shuffle(&mut rng);

        for teachers in teachers.chunks(200) {
            count += 1;

            let batch_data = teachers.iter().map(|(n, path)| {
                let img = image::io::Reader::open(path).unwrap().decode().unwrap();

                let pixels = img.as_bytes();
        
                let n = *n;
        
                let mut input = Arr::<f32, 784>::new();
        
                for (it, &p) in input.iter_mut().zip(pixels) {
                    *it = p as f32 / 255.;
                }
        
                let mut expected = Arr::new();

                expected[0] = if n % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };

                (expected, input)
            }).fold((Vec::<Arr<f32, 1>>::new(), Vec::<Arr<f32, 784>>::new(), ), |mut acc, (e, i)| {
                acc.0.push(e);
                acc.1.push(i);
                acc
            });

            let lossf = Mse::new();

            let loss = net.batch_train(batch_data.0.into(), batch_data.1.clone().into(), &lossf).unwrap();
            total_loss += loss;

            let _ = net.batch_forward(batch_data.1.into()).unwrap();
        }
        println!("total_loss = {}", total_loss);
        println!("loss_average = {}", total_loss as f32 / count as f32);
    }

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

    let count = tests.iter().len().min(100);

    for (n, path) in tests.iter().take(100) {
        let img = image::io::Reader::open(path).unwrap().decode().unwrap();

        let pixels = img.as_bytes();

        let n = *n;

        let mut input = Arr::<f32, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = p as f32 / 255.;
        }
        let r = net.forward_all(input).unwrap();

        println!("n = {}, r = {}",n,r[0]);

        if (n % 2 == 0 && r[0] >= 0.0) || (n % 2 == 1 && r[0] < 0.0){
            correct_answers += 1;
        }
    }

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. >= 80.)
}
#[test]
#[cfg(feature = "cuda")]
fn test_mnist_tanh_and_swish_and_mse_for_gpu() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/(100f32)).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(100f32).sqrt()).unwrap();

    let memory_pool = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::new(memory_pool).unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },100>::new().build(l,&device,
            move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SwishBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,100>::new().build(l,&device,
            move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SwishBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<100,1>::new().build(l,&device,
            move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
            &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,TanhBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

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

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let mut teachers = teachers.into_iter().take(60000).collect::<Vec<(usize,PathBuf)>>();

    for _ in 0..5 {
        let mut total_loss = 0.;
        let mut count = 0;

        teachers.shuffle(&mut rng);

        for teachers in teachers.chunks(200) {
            count += 1;

            let batch_data = teachers.iter().map(|(n, path)| {
                let img = image::io::Reader::open(path).unwrap().decode().unwrap();

                let pixels = img.as_bytes();
        
                let n = *n;
        
                let mut input = Arr::<f32, 784>::new();
        
                for (it, &p) in input.iter_mut().zip(pixels) {
                    *it = p as f32 / 255.;
                }
        
                let mut expected = Arr::new();

                expected[0] = if n % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };

                (expected, input)
            }).fold((Vec::<Arr<f32, 1>>::new(), Vec::<Arr<f32, 784>>::new(), ), |mut acc, (e, i)| {
                acc.0.push(e);
                acc.1.push(i);
                acc
            });

            let lossf = Mse::new();

            let loss = net.batch_train(batch_data.0.into(), batch_data.1.clone().into(), &lossf).unwrap();
            total_loss += loss;

            let _ = net.batch_forward(batch_data.1.into()).unwrap();
        }
        println!("total_loss = {}", total_loss);
        println!("loss_average = {}", total_loss as f32 / count as f32);
    }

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

    let count = tests.iter().len().min(100);

    for (n, path) in tests.iter().take(100) {
        let img = image::io::Reader::open(path).unwrap().decode().unwrap();

        let pixels = img.as_bytes();

        let n = *n;

        let mut input = Arr::<f32, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = p as f32 / 255.;
        }

        let r = net.forward_all(input).unwrap();

        println!("n = {}, r = {}",n,r[0]);

        if (n % 2 == 0 && r[0] >= 0.0) || (n % 2 == 1 && r[0] < 0.0){
            correct_answers += 1;
        }
    }

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. >= 80.);
}
#[test]
#[cfg(feature = "cuda")]
fn test_fashion_mnist_for_gpu_with_local_allocator() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/5000f32).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(4700f32).sqrt()).unwrap();

    let allocator = MemoryPoolAllocator::with_size(1024 * 1024 * 1024,DeviceAlloc::new()).unwrap();

    let device = DeviceGpu::new(&allocator).unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = SGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },5000>::new().build(l,&device,
                                                          move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                          &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<5000,5000>::new().build(l,&device,
                                                     move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                     &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<5000,4700>::new().build(l,&device,
                                                     move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                     &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<4700,10>::new().build(l,&device,
                                                   move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                   &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let Mnist {
        trn_img,
        trn_lbl,
        tst_img,
        tst_lbl,
        ..
    } = MnistBuilder::new()
        .base_path(Path::new("mnist").join("fashion").to_str().unwrap())
        .label_format_digit()
        .use_fashion_data()
        .finalize();

    let mut teachers:Vec<(Vec<f32>,usize)> = Vec::new();

    for (i,&l) in trn_img.chunks(28*28).zip(trn_lbl.iter()) {
        teachers.push((i.iter().map(|&p| p as f32 / 255.).collect::<Vec<f32>>(),l as usize));
    }

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let train_size = 6000;
    let batch_size = 256;

    let teachers = teachers.into_iter().take(train_size).collect::<Vec<(Vec<f32>,usize)>>();

    let mut teachers = teachers.into_iter().map(|(img, lbl)| {
        let pixels = img.clone().try_into().unwrap();

        let input = pixels;

        let mut expected = Arr::new();

        expected[lbl] = 1.;

        (expected, input)
    }).collect::<Vec<(Arr<f32,10>,Arr<f32,784>)>>();

    let max_epochs = 10;

    let start_time = Instant::now();

    for _ in 0..max_epochs {
        let mut total_loss = 0.;
        let mut count = 0;

        teachers.shuffle(&mut rng);

        for teachers in teachers.chunks(batch_size) {
            let batch_data = teachers.iter().cloned().fold((Vec::<Arr<f32, 10>>::new(), Vec::<Arr<f32, 784>>::new(), ), |mut acc, (e, i)| {
                acc.0.push(e);
                acc.1.push(i);
                acc
            });

            let lossf = CrossEntropyMulticlass::new();

            let loss = net.batch_train(batch_data.0.into(), batch_data.1.clone().into(), &lossf).unwrap();
            total_loss += loss;

            count += 1;

            //let _ = net.batch_forward(batch_data.1.into()).unwrap();
        }

        println!("total_loss = {}", total_loss);
        println!("loss_average = {}", total_loss / count as f32);
    }

    let elapsed = start_time.elapsed();

    let elapsed = elapsed.as_secs() as u64 * 1000 + elapsed.subsec_millis() as u64;

    println!("processing time is {} secs.",elapsed as f64 / 1000.);

    let mut tests:Vec<(Vec<f32>,usize)> = Vec::new();

    for (i,&l) in tst_img.chunks(28*28).zip(tst_lbl.iter()) {
        tests.push((i.iter().map(|&p| p as f32 / 255.).collect::<Vec<f32>>(),l as usize));
    }

    tests.shuffle(&mut rng);

    let count = tests.len().min(1000);

    for (img,lbl) in tests.iter().take(1000) {
        let pixels = img.clone().try_into().unwrap();

        let input = pixels;

        let r = net.forward_all(input).unwrap();

        let r = r.iter().enumerate().fold((0, 0.0), |acc, (n, &t)| {
            if t > acc.1 {
                (n, t)
            } else {
                acc
            }
        }).0;

        let n = *lbl;

        if n == r {
            correct_answers += 1;
        }
    }

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. > 80.)
}
#[test]
fn test_weather_by_forward_diff_in_thread() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/14f32).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, 1f32/100f32.sqrt()).unwrap();

    let device = DeviceCpu::new().unwrap();

    let net = DiffInputLayerBuilder::<f32,Arr<f32,14>,DiffArr<f32,14>,Arr<f32,100>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let net = net.add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);

        let rnd = rnd.clone();
        DiffLinearLayerBuilder::<14,100>::new().build(l,&device,
                                                      move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                      &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);

        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);

        let rnd = rnd.clone();
        LinearLayerBuilder::<100,1>::new().build(l,&device,
                                                 move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                 &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);

        ActivationLayer::new(l,SigmoidBuilder::new(&device),&device)
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_loss(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);

        LinearOutputLayer::new(l,&device).unwrap()
    });

    assert_forward_all(&net);
    assert_pre_train(&net);
    assert_backward_all(&net);
    assert_update_weight(&net);
    assert_partial_forward(&net);

    let mut net = Arc::new(net);

    let mut teachers:Vec<(bool,Vec<f32>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("training")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap() / 10000.)
            .collect::<Vec<f32>>();
        if columns.len() < 14 {
            continue;
        }

        teachers.push((t,columns));
    }

    let mut rng = rand::thread_rng();

    let mut correct_answers = 0;

    teachers.shuffle(&mut rng);

    for _ in 0..1 {
        teachers.shuffle(&mut rng);

        for (t, columns) in teachers.iter() {
            let t = *t;

            let mut input = Arr::<f32,14>::new();

            for (it, p) in input.iter_mut().zip(columns.iter()) {
                *it = *p;
            }

            let mut expected = Arr::new();

            expected[0] = if t {
                1.
            } else {
                0.
            };

            let lossf = CrossEntropy::new();

            Arc::get_mut(&mut net).unwrap().train(expected, input, &lossf).unwrap();
        }
    }

    let mut tests:Vec<(bool,Vec<f32>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("testing")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap() / 10000.)
            .collect::<Vec<f32>>();
        if columns.len() < 14 {
            continue;
        }

        tests.push((t,columns));
    }

    let (tests,correct_answers) = {
        let net = Arc::clone(&net);

        let handle = thread::spawn(move || {
            let mut initial = true;
            let mut prev = Arr::new();

            for (t, columns) in tests.iter() {
                let t = *t;

                let mut input = Arr::<f32, 14>::new();

                for (it, p) in input.iter_mut().zip(columns.iter()) {
                    *it = *p;
                }

                if initial {
                    let po = {
                        let input = input.clone();

                        net.partial_forward(input).unwrap()
                    };

                    let r = net.forward_all(input).unwrap()[0];

                    if (t && r >= 0.5) || !t && r < 0.5 {
                        correct_answers += 1;
                    }

                    prev = po;

                    initial = false;
                } else {
                    let d = input.iter().enumerate().zip(prev.iter())
                        .filter(|((_, &input), &p)| input != p)
                        .map(|((index, &input), &p)| (index, input - p))
                        .fold(DiffArr::new(), |mut acc, (i, d)| {
                            acc.push(i, d).unwrap();
                            acc
                        });

                    let po = {
                        let d = d.clone();
                        net.partial_forward_by_diff(d, &prev).unwrap()
                    };

                    {
                        let r = net.forward_diff(d,&prev).unwrap()[0];

                        if (t && r >= 0.5) || !t && r < 0.5 {
                            correct_answers += 1;
                        }
                    }

                    prev = po;
                };
            }

            (tests,correct_answers)
        });

        handle.join().unwrap()
    };

    println!("rate = {}",correct_answers as f32 / tests.len() as f32 * 100.);
    debug_assert!(correct_answers as f32 / tests.len() as f32 * 100. >= 73.);
}
#[test]
fn test_weather_by_forward_diff_for_continue_forward() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/14f32).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, 1f32/100f32.sqrt()).unwrap();

    let device = DeviceCpu::new().unwrap();

    let net = DiffInputLayerBuilder::<f32,Arr<f32,14>,DiffArr<f32,14>,Arr<f32,100>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = MomentumSGDBuilder::new(&device).lr(0.001);

    let mut net = net.add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);

        let rnd = rnd.clone();
        DiffLinearLayerBuilder::<14,100>::new().build(l,&device,
                                                      move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                      &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);
        assert_continue_forward(&l);

        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);
        assert_continue_forward(&l);

        let rnd = rnd.clone();
        LinearLayerBuilder::<100,1>::new().build(l,&device,
                                                 move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                 &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);
        assert_continue_forward(&l);

        ActivationLayer::new(l,SigmoidBuilder::new(&device),&device)
    }).add_layer(|l| {
        assert_forward_all(&l);
        assert_pre_train(&l);
        assert_backward_all(&l);
        assert_loss(&l);
        assert_update_weight(&l);
        assert_partial_forward(&l);
        assert_continue_forward(&l);

        LinearOutputLayer::new(l,&device).unwrap()
    });

    assert_forward_all(&net);
    assert_pre_train(&net);
    assert_backward_all(&net);
    assert_update_weight(&net);
    assert_partial_forward(&net);
    assert_continue_forward(&net);

    let mut teachers:Vec<(bool,Vec<f32>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("training")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap() / 10000.)
            .collect::<Vec<f32>>();
        if columns.len() < 14 {
            continue;
        }

        teachers.push((t,columns));
    }

    let mut rng = rand::thread_rng();

    let mut correct_answers = 0;

    teachers.shuffle(&mut rng);

    for _ in 0..1 {
        teachers.shuffle(&mut rng);

        for (t, columns) in teachers.iter() {
            let t = *t;

            let mut input = Arr::<f32,14>::new();

            for (it, p) in input.iter_mut().zip(columns.iter()) {
                *it = *p;
            }

            let mut expected = Arr::new();

            expected[0] = if t {
                1.
            } else {
                0.
            };

            let lossf = CrossEntropy::new();

            net.train(expected, input, &lossf).unwrap();
        }
    }

    let mut tests:Vec<(bool,Vec<f32>)> = Vec::new();

    let mut reader =  BufReader::new(
        File::open(Path::new("data")
            .join("weather")
            .join("testing")
            .join("weather.csv")).unwrap());

    let mut line:String = String::new();

    loop {
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }

        let columns = line.trim().split(',').map(|c| c.to_string()).collect::<Vec<String>>();

        line.clear();

        if columns.len() != 16 {
            continue;
        }

        let t = columns[1].find("晴").is_some();

        let columns = columns.iter().skip(2)
            .filter(|c| !c.parse::<f32>().is_err())
            .map(|c| c.parse::<f32>().unwrap() / 10000.)
            .collect::<Vec<f32>>();
        if columns.len() < 14 {
            continue;
        }

        tests.push((t,columns));
    }

    let mut initial = true;
    let mut prev = Arr::new();

    for (t, columns) in tests.iter() {
        let t = *t;

        let mut input = Arr::<f32, 14>::new();

        for (it, p) in input.iter_mut().zip(columns.iter()) {
            *it = *p;
        }

        if initial {
            let po = {
                let input = input.clone();

                net.partial_forward(input).unwrap()
            };

            let r = net.forward_all(input).unwrap()[0];

            if (t && r >= 0.5) || !t && r < 0.5 {
                correct_answers += 1;
            }

            prev = po;

            initial = false;
        } else {
            let d = input.iter().enumerate().zip(prev.iter())
                .filter(|((_, &input), &p)| input != p)
                .map(|((index, &input), &p)| (index, input - p))
                .fold(DiffArr::new(), |mut acc, (i, d)| {
                    acc.push(i, d).unwrap();
                    acc
                });

            let po =  net.partial_forward_by_diff(d, &prev).unwrap();

            {
                let r = net.continue_forward(&prev).unwrap()[0];

                if (t && r >= 0.5) || !t && r < 0.5 {
                    correct_answers += 1;
                }
            }

            prev = po;
        };
    }

    println!("rate = {}",correct_answers as f32 / tests.len() as f32 * 100.);
    debug_assert!(correct_answers as f32 / tests.len() as f32 * 100. >= 73.);
}
#[test]
#[cfg(feature = "cuda")]
fn test_fashion_mnist_for_gpu_with_leaky_relu() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/5000f32).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(4700f32).sqrt()).unwrap();

    let memory_pool = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::new(memory_pool).unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = AdagradBuilder::new(&device).lr(0.001).weight_decay(0.0001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },5000>::new().build(l,&device,
                                                          move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                          &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,LeakyReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<5000,5000>::new().build(l,&device,
                                                     move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                     &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,LeakyReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<5000,4700>::new().build(l,&device,
                                                     move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                     &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,LeakyReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<4700,10>::new().build(l,&device,
                                                   move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                   &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

    let Mnist {
        trn_img,
        trn_lbl,
        tst_img,
        tst_lbl,
        ..
    } = MnistBuilder::new()
        .base_path(Path::new("mnist").join("fashion").to_str().unwrap())
        .label_format_digit()
        .use_fashion_data()
        .finalize();

    let mut teachers:Vec<(Vec<f32>,usize)> = Vec::new();

    for (i,&l) in trn_img.chunks(28*28).zip(trn_lbl.iter()) {
        teachers.push((i.iter().map(|&p| p as f32 / 255.).collect::<Vec<f32>>(),l as usize));
    }

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let train_size = 6000;
    let batch_size = 256;

    let teachers = teachers.into_iter().take(train_size).collect::<Vec<(Vec<f32>,usize)>>();

    let mut teachers = teachers.into_iter().map(|(img, lbl)| {
        let pixels = img.clone().try_into().unwrap();

        let input = pixels;

        let mut expected = Arr::new();

        expected[lbl] = 1.;

        (expected, input)
    }).collect::<Vec<(Arr<f32,10>,Arr<f32,784>)>>();

    let max_epochs = 10;

    let start_time = Instant::now();

    for _ in 0..max_epochs {
        let mut total_loss = 0.;
        let mut count = 0;

        teachers.shuffle(&mut rng);

        for teachers in teachers.chunks(batch_size) {
            let batch_data = teachers.iter().cloned().fold((Vec::<Arr<f32, 10>>::new(), Vec::<Arr<f32, 784>>::new(), ), |mut acc, (e, i)| {
                acc.0.push(e);
                acc.1.push(i);
                acc
            });

            let lossf = CrossEntropyMulticlass::new();

            let loss = net.batch_train(batch_data.0.into(), batch_data.1.clone().into(), &lossf).unwrap();
            total_loss += loss;

            count += 1;

            //let _ = net.batch_forward(batch_data.1.into()).unwrap();
        }

        println!("total_loss = {}", total_loss);
        println!("loss_average = {}", total_loss / count as f32);
    }

    let elapsed = start_time.elapsed();

    let elapsed = elapsed.as_secs() as u64 * 1000 + elapsed.subsec_millis() as u64;

    println!("processing time is {} secs.",elapsed as f64 / 1000.);

    let mut tests:Vec<(Vec<f32>,usize)> = Vec::new();

    for (i,&l) in tst_img.chunks(28*28).zip(tst_lbl.iter()) {
        tests.push((i.iter().map(|&p| p as f32 / 255.).collect::<Vec<f32>>(),l as usize));
    }

    tests.shuffle(&mut rng);

    let count = tests.len().min(1000);

    for (img,lbl) in tests.iter().take(1000) {
        let pixels = img.clone().try_into().unwrap();

        let input = pixels;

        let r = net.forward_all(input).unwrap();

        let r = r.iter().enumerate().fold((0, 0.0), |acc, (n, &t)| {
            if t > acc.1 {
                (n, t)
            } else {
                acc
            }
        }).0;

        let n = *lbl;

        if n == r {
            correct_answers += 1;
        }
    }

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. > 80.)
}
#[test]
fn test_mnist_for_cpu_with_leaky_relu() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/512f32).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(256f32).sqrt()).unwrap();

    let device = DeviceCpu::new().unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = SGDBuilder::new(&device).lr(0.01);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },512>::new().build(l,&device,
                                                         move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                         &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,LeakyReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<512,256>::new().build(l,&device,
                                                   move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                   &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,LeakyReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<256,10>::new().build(l,&device,
                                                  move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                  &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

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

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let mut teachers = teachers.into_iter().take(60000).collect::<Vec<(usize,PathBuf)>>();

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

                let mut input = Arr::<f32, 784>::new();

                for (it, &p) in input.iter_mut().zip(pixels) {
                    *it = p as f32 / 255.;
                }

                let mut expected = Arr::new();

                expected[n as usize] = 1.0;

                (expected, input)
            }).fold((Vec::<Arr<f32, 10>>::new(), Vec::<Arr<f32, 784>>::new(), ), |mut acc, (e, i)| {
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

    for (n, path) in tests.iter() {
        let img = image::io::Reader::open(path).unwrap().decode().unwrap();

        let pixels = img.as_bytes();

        let n = *n;

        let mut input = Arr::<f32, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = p as f32 / 255.;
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

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. > 80.)
}
#[test]
fn test_mnist_for_cpu_with_clipped_relu() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/512f32).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(256f32).sqrt()).unwrap();

    let device = DeviceCpu::new().unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = AdamBuilder::new(&device).lr(0.005).weight_decay(0.0001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },512>::new().build(l,&device,
                                                         move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                         &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ClippedReLuBuilder::new(&device,0.6,0.6),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<512,256>::new().build(l,&device,
                                                   move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                   &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ClippedReLuBuilder::new(&device,0.6,0.6),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<256,10>::new().build(l,&device,
                                                  move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                  &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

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

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let mut teachers = teachers.into_iter().take(60000).collect::<Vec<(usize,PathBuf)>>();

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

                let mut input = Arr::<f32, 784>::new();

                for (it, &p) in input.iter_mut().zip(pixels) {
                    *it = p as f32 / 255.;
                }

                let mut expected = Arr::new();

                expected[n as usize] = 1.0;

                (expected, input)
            }).fold((Vec::<Arr<f32, 10>>::new(), Vec::<Arr<f32, 784>>::new(), ), |mut acc, (e, i)| {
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

    for (n, path) in tests.iter() {
        let img = image::io::Reader::open(path).unwrap().decode().unwrap();

        let pixels = img.as_bytes();

        let n = *n;

        let mut input = Arr::<f32, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = p as f32 / 255.;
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

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. > 90.)
}
#[test]
#[cfg(feature = "cuda")]
fn test_mnist_for_gpu_with_clipped_relu() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/512f32).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(256f32).sqrt()).unwrap();

    let memory_pool = &SHARED_MEMORY_POOL.clone();

    let device = DeviceGpu::new(memory_pool).unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder = AdamBuilder::new(&device).lr(0.005).weight_decay(0.0001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },512>::new().build(l,&device,
                                                         move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                         &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ClippedReLuBuilder::new(&device,0.6,0.6),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<512,256>::new().build(l,&device,
                                                   move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                   &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ClippedReLuBuilder::new(&device,0.6,0.6),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<256,10>::new().build(l,&device,
                                                  move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                  &optimizer_builder
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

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

    let mut rng = rand::thread_rng();

    teachers.shuffle(&mut rng);

    let mut correct_answers = 0;

    let mut teachers = teachers.into_iter().take(60000).collect::<Vec<(usize,PathBuf)>>();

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

                let mut input = Arr::<f32, 784>::new();

                for (it, &p) in input.iter_mut().zip(pixels) {
                    *it = p as f32 / 255.;
                }

                let mut expected = Arr::new();

                expected[n as usize] = 1.0;

                (expected, input)
            }).fold((Vec::<Arr<f32, 10>>::new(), Vec::<Arr<f32, 784>>::new(), ), |mut acc, (e, i)| {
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

    for (n, path) in tests.iter() {
        let img = image::io::Reader::open(path).unwrap().decode().unwrap();

        let pixels = img.as_bytes();

        let n = *n;

        let mut input = Arr::<f32, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = p as f32 / 255.;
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

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. > 90.)
}
#[test]
fn test_mnist_for_simd() {
    let mut rnd = prelude::thread_rng();
    let rnd_base = Rc::new(RefCell::new(XorShiftRng::from_seed(rnd.gen())));

    let n1 = Normal::<f32>::new(0.0, (2f32/(28f32*28f32)).sqrt()).unwrap();
    let n2 = Normal::<f32>::new(0.0, (2f32/512f32).sqrt()).unwrap();
    let n3 = Normal::<f32>::new(0.0, 1f32/(256f32).sqrt()).unwrap();

    let device = DeviceCpu::new().unwrap();
    let device_simd = DeviceSimd::new(AutoSelect::new().unwrap()).unwrap();

    let net = InputLayerBuilder::<f32,Arr<f32,{ 28*28 }>>::new().build(&device).unwrap();

    let rnd = rnd_base.clone();

    let optimizer_builder_for_simd = AdamWBuilder::new(&device_simd).lr(0.001).weight_decay(0.0001);

    let mut net = net.add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<{ 28*28 },512>::new().build(l,&device_simd,
                                                         move || n1.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                         &optimizer_builder_for_simd
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<512,256>::new().build(l,&device_simd,
                                                   move || n2.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                   &optimizer_builder_for_simd
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,ReLuBuilder::new(&device),&device)
    }).add_layer(|l| {
        let rnd = rnd.clone();
        LinearLayerBuilder::<256,10>::new().build(l,&device_simd,
                                                  move || n3.sample(&mut rnd.borrow_mut().deref_mut()), || 0.,
                                                  &optimizer_builder_for_simd
        ).unwrap()
    }).add_layer(|l| {
        ActivationLayer::new(l,SoftMaxBuilder::new(&device),&device)
    }).add_layer(|l| {
        LinearOutputLayer::new(l,&device).unwrap()
    });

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

    let mut rng = rand::thread_rng();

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

                let mut input = Arr::<f32, 784>::new();

                for (it, &p) in input.iter_mut().zip(pixels) {
                    *it = p as f32 / 255.;
                }

                let mut expected = Arr::new();

                expected[n as usize] = 1.0;

                (expected, input)
            }).fold((Vec::<Arr<f32, 10>>::new(), Vec::<Arr<f32, 784>>::new(), ), |mut acc, (e, i)| {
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

    let start_time = Instant::now();

    for (n, path) in tests.iter() {
        let img = image::io::Reader::open(path).unwrap().decode().unwrap();

        let pixels = img.as_bytes();

        let n = *n;

        let mut input = Arr::<f32, 784>::new();

        for (it, &p) in input.iter_mut().zip(pixels) {
            *it = p as f32 / 255.;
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

    let elapsed = start_time.elapsed();

    let elapsed = elapsed.as_secs() as u64 * 1000 + elapsed.subsec_millis() as u64;

    println!("processing time is {} secs.",elapsed as f64 / 1000.);

    println!("correct_answers = {},{}%",correct_answers,correct_answers as f32 / count as f32 * 100.);

    debug_assert!(correct_answers as f32 / count as f32 * 100. > 80.)
}
