use std::collections::BTreeSet;
use std::fmt;
use std::hint::black_box;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use wgpu::{BlendComponent, BlendState, ColorTargetState, ColorWrites};

use crate::gpu::{GpuOverlay, OVERLAY_FORMAT};
use crate::overlay::{
    BlendRequest, LinearRgba, MAX_INTERMEDIATE_BYTES, MAX_LAYERS, OverlayError, OverlayOrder,
    OverlayStack, Srgba, legacy_composite_srgb, reference_composite_srgb, validate_blend_request,
    validate_blend_state, validate_color_target,
};

pub const CPU_TOLERANCE: f64 = 1e-5;
pub const GPU_TOLERANCE: f64 = 3.0 / 255.0;
pub const STABILITY_FRAMES: u32 = 10_000;
pub const THREAD_COUNT: usize = 8;
pub const GPU_THREAD_FRAMES: u32 = STABILITY_FRAMES / THREAD_COUNT as u32;

#[derive(Clone, Debug)]
pub struct CaseReport {
    pub backend: &'static str,
    pub layers: usize,
    pub order: OverlayOrder,
    pub reference_srgb: [f64; 4],
    pub actual_srgb: [f64; 4],
    pub max_error: f64,
    pub tolerance: f64,
}

impl CaseReport {
    pub fn passes(&self) -> bool {
        self.max_error <= self.tolerance
    }
}

#[derive(Clone, Debug)]
pub struct InvalidCaseReport {
    pub name: &'static str,
    pub rejected: bool,
    pub code: String,
}

#[derive(Clone, Debug)]
pub struct BoundedReport {
    pub max_layers: usize,
    pub cpu_scratch_bytes: usize,
    pub gpu_intermediate_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct StabilityReport {
    pub frames: u32,
    pub first_luminance: f64,
    pub last_luminance: f64,
    pub drift: f64,
    pub retained_legacy_luminance: f64,
}

impl StabilityReport {
    pub fn passes(&self) -> bool {
        self.drift <= 1e-6
    }
}

#[derive(Clone, Debug)]
pub struct ThreadReport {
    pub threads: usize,
    pub frames_per_thread: u32,
    pub unique_digests: usize,
    pub min_luminance: f64,
    pub max_luminance: f64,
    pub errors: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct GpuThreadReport {
    pub threads: usize,
    pub frames_per_thread: u32,
    pub unique_digests: usize,
    pub max_error: f64,
    pub errors: Vec<String>,
}

impl GpuThreadReport {
    pub fn passes(&self) -> bool {
        self.errors.is_empty() && self.unique_digests == 1 && self.max_error <= GPU_TOLERANCE
    }
}

impl ThreadReport {
    pub fn passes(&self) -> bool {
        self.errors.is_empty() && self.unique_digests == 1
    }
}

#[derive(Clone, Debug)]
pub struct BenchmarkReport {
    pub iterations: u32,
    pub unvalidated_ns: f64,
    pub validated_ns: f64,
}

impl BenchmarkReport {
    pub fn ratio(&self) -> f64 {
        self.validated_ns / self.unvalidated_ns
    }

    pub fn passes_budget(&self) -> bool {
        self.ratio() <= 1.1
    }
}

#[derive(Clone, Debug)]
pub struct CheckReport {
    pub adapter_info: String,
    pub cases: Vec<CaseReport>,
    pub invalid_cases: Vec<InvalidCaseReport>,
    pub bounded: BoundedReport,
    pub stability: StabilityReport,
    pub threads: ThreadReport,
    pub gpu_threads: Option<GpuThreadReport>,
    pub performance: Option<BenchmarkReport>,
    pub errors: Vec<String>,
}

impl CheckReport {
    pub fn passes(&self) -> bool {
        self.errors.is_empty()
    }
}

impl fmt::Display for CheckReport {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(formatter, "adapter: {}", self.adapter_info)?;
        writeln!(
            formatter,
            "layers capacity: {} | cpu scratch: {} bytes | gpu intermediate: {} bytes",
            self.bounded.max_layers,
            self.bounded.cpu_scratch_bytes,
            self.bounded.gpu_intermediate_bytes
        )?;
        writeln!(formatter, "color cases:")?;
        for case in &self.cases {
            writeln!(
                formatter,
                "  {} | {:>2} layer(s) | {:<13} | max error {:.6} (tolerance {:.6}) | {}",
                case.backend,
                case.layers,
                case.order.label(),
                case.max_error,
                case.tolerance,
                if case.passes() { "PASS" } else { "FAIL" }
            )?;
        }
        writeln!(formatter, "malformed input rejections:")?;
        for case in &self.invalid_cases {
            writeln!(
                formatter,
                "  {:<26} | {:<28} | {}",
                case.name,
                case.code,
                if case.rejected {
                    "REJECTED"
                } else {
                    "ACCEPTED"
                }
            )?;
        }
        writeln!(
            formatter,
            "stability: {} frames | luminance {:.6} -> {:.6} | drift {:.3e} | retained legacy {:.6}",
            self.stability.frames,
            self.stability.first_luminance,
            self.stability.last_luminance,
            self.stability.drift,
            self.stability.retained_legacy_luminance
        )?;
        writeln!(
            formatter,
            "cpu threads: {} threads x {} frames | unique digests {} | luminance {:.6}..{:.6}",
            self.threads.threads,
            self.threads.frames_per_thread,
            self.threads.unique_digests,
            self.threads.min_luminance,
            self.threads.max_luminance
        )?;
        if let Some(gpu_threads) = &self.gpu_threads {
            writeln!(
                formatter,
                "gpu submissions: {} threads x {} frames ({} total) | unique digests {} | max error {:.6}",
                gpu_threads.threads,
                gpu_threads.frames_per_thread,
                gpu_threads.threads as u32 * gpu_threads.frames_per_thread,
                gpu_threads.unique_digests,
                gpu_threads.max_error
            )?;
        }
        if let Some(performance) = &self.performance {
            writeln!(
                formatter,
                "performance: unvalidated {:.3} ns/frame | validated {:.3} ns/frame | ratio {:.4} (1.1x gate)",
                performance.unvalidated_ns,
                performance.validated_ns,
                performance.ratio(),
            )?;
        }
        if self.errors.is_empty() {
            writeln!(formatter, "result: PASS")?;
        } else {
            writeln!(formatter, "result: FAIL")?;
            for error in &self.errors {
                writeln!(formatter, "  - {error}")?;
            }
        }
        Ok(())
    }
}

pub fn sample_background() -> Srgba {
    Srgba {
        r: 0.36,
        g: 0.52,
        b: 0.68,
        a: 1.0,
    }
}

pub fn sample_layers(count: usize) -> Vec<Srgba> {
    let mut layers = Vec::with_capacity(count);
    for index in 0..count {
        let scale = index as f32;
        layers.push(Srgba {
            r: 0.5 + 0.45 * (scale * 1.7 + 0.3).sin(),
            g: 0.5 + 0.45 * (scale * 2.1 + 1.1).sin(),
            b: 0.5 + 0.45 * (scale * 2.9 + 2.3).sin(),
            a: 0.2 + 0.35 * (scale * 0.37 + 0.4).fract(),
        });
    }
    layers
}

fn luminance(color: [f64; 4]) -> f64 {
    0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]
}

fn max_channel_error(actual: [f64; 4], reference: [f64; 4]) -> f64 {
    actual
        .iter()
        .zip(reference)
        .map(|(actual, reference)| (actual - reference).abs())
        .fold(0.0, f64::max)
}

fn record_rejection<T>(name: &'static str, result: Result<T, OverlayError>) -> InvalidCaseReport {
    match result {
        Ok(_) => InvalidCaseReport {
            name,
            rejected: false,
            code: "E_ACCEPTED".to_owned(),
        },
        Err(error) => InvalidCaseReport {
            name,
            rejected: true,
            code: error.code().to_owned(),
        },
    }
}

fn check_invalid_inputs() -> Vec<InvalidCaseReport> {
    let order = OverlayOrder::BottomToTop;
    let valid = Srgba {
        r: 0.2,
        g: 0.3,
        b: 0.4,
        a: 0.5,
    };
    let target_color_only = ColorTargetState {
        format: OVERLAY_FORMAT,
        blend: Some(order.required_blend()),
        write_mask: ColorWrites::COLOR,
    };
    let target_no_alpha = ColorTargetState {
        format: wgpu::TextureFormat::R8Unorm,
        blend: Some(OverlayOrder::TopToBottom.required_blend()),
        write_mask: ColorWrites::ALL,
    };
    let stack = OverlayStack::from_layers(&[valid]).expect("valid layer");
    vec![
        record_rejection(
            "out-of-range red",
            OverlayStack::from_layers(&[Srgba {
                r: 1.5,
                g: 0.2,
                b: 0.1,
                a: 0.8,
            }]),
        ),
        record_rejection(
            "nan alpha",
            OverlayStack::from_layers(&[Srgba {
                r: 0.2,
                g: 0.3,
                b: 0.4,
                a: f32::NAN,
            }]),
        ),
        record_rejection(
            "negative alpha",
            OverlayStack::from_layers(&[Srgba {
                r: 0.2,
                g: 0.3,
                b: 0.4,
                a: -0.25,
            }]),
        ),
        record_rejection(
            "infinite color",
            OverlayStack::from_layers(&[Srgba {
                r: f32::INFINITY,
                g: 0.3,
                b: 0.4,
                a: 0.5,
            }]),
        ),
        record_rejection("missing blend state", validate_blend_state(None, order)),
        record_rejection(
            "missing color blend params",
            validate_blend_request(
                BlendRequest {
                    color: None,
                    alpha: Some(BlendComponent::OVER),
                },
                order,
            ),
        ),
        record_rejection(
            "missing alpha blend params",
            validate_blend_request(
                BlendRequest {
                    color: Some(BlendComponent::OVER),
                    alpha: None,
                },
                order,
            ),
        ),
        record_rejection(
            "wrong blend equation",
            validate_blend_state(Some(BlendState::REPLACE), order),
        ),
        record_rejection(
            "too many layers",
            OverlayStack::from_layers(&[valid; MAX_LAYERS + 1]),
        ),
        record_rejection(
            "missing alpha write mask",
            validate_color_target(&target_color_only, order),
        ),
        record_rejection(
            "top-down target without alpha",
            validate_color_target(&target_no_alpha, OverlayOrder::TopToBottom),
        ),
        record_rejection(
            "out-of-range background",
            stack.composite(
                LinearRgba {
                    r: 2.0,
                    g: 0.5,
                    b: 0.5,
                    a: 1.0,
                },
                order,
            ),
        ),
    ]
}

fn run_color_cases(cases: &mut Vec<CaseReport>, errors: &mut Vec<String>) {
    let background = sample_background();
    for count in [1, 5, 10] {
        let layers = sample_layers(count);
        let layer_arrays: Vec<[f32; 4]> = layers.iter().map(|layer| layer.to_array()).collect();
        let stack = match OverlayStack::from_layers(&layers) {
            Ok(stack) => stack,
            Err(error) => {
                errors.push(format!("failed to build {count}-layer stack: {error}"));
                continue;
            }
        };
        let mut order_outputs = Vec::new();
        for order in OverlayOrder::ALL {
            let reference = reference_composite_srgb(background.to_array(), &layer_arrays, order);
            let actual = match stack.composite_srgb(background, order) {
                Ok(actual) => actual,
                Err(error) => {
                    errors.push(format!(
                        "{count}-layer {} CPU compositing failed: {error}",
                        order.label()
                    ));
                    continue;
                }
            };
            let actual = actual.map(f64::from);
            let error = max_channel_error(actual, reference);
            if error > CPU_TOLERANCE {
                errors.push(format!(
                    "{count}-layer {} CPU error {error:.6} exceeds {CPU_TOLERANCE:.6}",
                    order.label()
                ));
            }
            cases.push(CaseReport {
                backend: "cpu",
                layers: count,
                order,
                reference_srgb: reference,
                actual_srgb: actual,
                max_error: error,
                tolerance: CPU_TOLERANCE,
            });
            order_outputs.push(actual);
        }
        if order_outputs.len() == 2 {
            let order_error = max_channel_error(order_outputs[0], order_outputs[1]);
            if order_error > CPU_TOLERANCE {
                errors.push(format!(
                    "{count}-layer stacking orders differ by {order_error:.6}"
                ));
            }
        }
    }
}

fn run_gpu_cases(
    cases: &mut Vec<CaseReport>,
    errors: &mut Vec<String>,
    adapter_info: &mut Option<String>,
) -> u64 {
    let background = sample_background();
    let mut max_intermediate = 0;
    for count in [1, 5, 10] {
        let layers = sample_layers(count);
        let stack = match OverlayStack::from_layers(&layers) {
            Ok(stack) => stack,
            Err(error) => {
                errors.push(format!("failed to build GPU {count}-layer stack: {error}"));
                continue;
            }
        };
        let layer_arrays: Vec<[f32; 4]> = layers.iter().map(|layer| layer.to_array()).collect();
        for order in OverlayOrder::ALL {
            let reference = reference_composite_srgb(background.to_array(), &layer_arrays, order);
            let gpu = match GpuOverlay::new(&stack, background.to_linear().unwrap(), order) {
                Ok(Some(gpu)) => gpu,
                Ok(None) => return max_intermediate,
                Err(error) => {
                    errors.push(format!(
                        "{count}-layer {} GPU setup failed: {error}",
                        order.label()
                    ));
                    continue;
                }
            };
            if adapter_info.is_none() {
                *adapter_info = Some(format!(
                    "{} ({:?}, {:?})",
                    gpu.adapter_info().name,
                    gpu.adapter_info().backend,
                    gpu.adapter_info().device_type
                ));
            }
            max_intermediate = max_intermediate.max(gpu.intermediate_bytes());
            let bytes = gpu.render();
            if bytes.len() < 4 {
                errors.push(format!(
                    "{count}-layer {} GPU readback returned {} bytes",
                    order.label(),
                    bytes.len()
                ));
                continue;
            }
            let actual = [
                f64::from(bytes[0]) / 255.0,
                f64::from(bytes[1]) / 255.0,
                f64::from(bytes[2]) / 255.0,
                f64::from(bytes[3]) / 255.0,
            ];
            let error = max_channel_error(actual, reference);
            if error > GPU_TOLERANCE {
                errors.push(format!(
                    "{count}-layer {} GPU error {error:.6} exceeds {GPU_TOLERANCE:.6}",
                    order.label()
                ));
            }
            cases.push(CaseReport {
                backend: "gpu",
                layers: count,
                order,
                reference_srgb: reference,
                actual_srgb: actual,
                max_error: error,
                tolerance: GPU_TOLERANCE,
            });
        }
    }
    max_intermediate
}

pub fn run_stability(
    background: Srgba,
    layers: &[Srgba],
    order: OverlayOrder,
    frames: u32,
) -> StabilityReport {
    let stack = OverlayStack::from_layers(layers).expect("stability layers are valid");
    let first = stack
        .composite_srgb(background, order)
        .expect("stability background is valid")
        .map(f64::from);
    let mut last = first;
    let mut minimum = luminance(first);
    let mut maximum = minimum;
    for _ in 0..frames {
        last = stack
            .composite_srgb(background, order)
            .expect("stability background is valid")
            .map(f64::from);
        minimum = minimum.min(luminance(last));
        maximum = maximum.max(luminance(last));
    }

    let layer_arrays: Vec<[f32; 4]> = layers.iter().map(|layer| layer.to_array()).collect();
    let mut retained = background.to_array();
    for _ in 0..frames {
        retained = legacy_composite_srgb(retained, &layer_arrays, order);
    }

    StabilityReport {
        frames,
        first_luminance: luminance(first),
        last_luminance: luminance(last),
        drift: (minimum - maximum).abs(),
        retained_legacy_luminance: luminance(retained.map(f64::from)),
    }
}

pub fn run_threaded(
    background: Srgba,
    layers: &[Srgba],
    order: OverlayOrder,
    threads: usize,
    frames: u32,
) -> ThreadReport {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<OverlayStack>();

    let stack = Arc::new(OverlayStack::from_layers(layers).expect("threaded layers are valid"));
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let stack = Arc::clone(&stack);
        handles.push(thread::spawn(move || {
            let mut digest = 0xcbf2_9ce4_8422_2325_u64;
            let mut min_luminance = f64::INFINITY;
            let mut max_luminance = f64::NEG_INFINITY;
            for _ in 0..frames {
                let output = match stack.composite_srgb(background, order) {
                    Ok(output) => output,
                    Err(error) => return Err(error.to_string()),
                };
                let luminance = luminance(output.map(f64::from));
                min_luminance = min_luminance.min(luminance);
                max_luminance = max_luminance.max(luminance);
                for channel in output {
                    digest ^= u64::from(channel.to_bits());
                    digest = digest.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            Ok((digest, min_luminance, max_luminance))
        }));
    }

    let mut unique_digests = BTreeSet::new();
    let mut errors = Vec::new();
    let mut min_luminance = f64::INFINITY;
    let mut max_luminance = f64::NEG_INFINITY;
    for handle in handles {
        match handle.join() {
            Ok(Ok((digest, min, max))) => {
                unique_digests.insert(digest);
                min_luminance = min_luminance.min(min);
                max_luminance = max_luminance.max(max);
            }
            Ok(Err(error)) => errors.push(error),
            Err(_) => errors.push("worker thread panicked".to_owned()),
        }
    }
    if unique_digests.len() != 1 {
        errors.push(format!(
            "workers produced {} distinct frame digests",
            unique_digests.len()
        ));
    }

    ThreadReport {
        threads,
        frames_per_thread: frames,
        unique_digests: unique_digests.len(),
        min_luminance,
        max_luminance,
        errors,
    }
}

pub fn run_gpu_threads(
    gpu: Arc<GpuOverlay>,
    reference: [f64; 4],
    threads: usize,
    frames: u32,
) -> GpuThreadReport {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<GpuOverlay>();

    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let gpu = Arc::clone(&gpu);
        handles.push(thread::spawn(move || {
            let readback = gpu.create_readback();
            for _ in 0..frames {
                gpu.submit_frame();
            }
            let bytes = gpu.read_target(&readback);
            if bytes.len() < 4 {
                return Err(format!("readback returned {} bytes", bytes.len()));
            }
            let actual = [
                f64::from(bytes[0]) / 255.0,
                f64::from(bytes[1]) / 255.0,
                f64::from(bytes[2]) / 255.0,
                f64::from(bytes[3]) / 255.0,
            ];
            let error = max_channel_error(actual, reference);
            let mut digest = 0xcbf2_9ce4_8422_2325_u64;
            for byte in bytes {
                digest ^= u64::from(byte);
                digest = digest.wrapping_mul(0x0000_0100_0000_01b3);
            }
            Ok((digest, error))
        }));
    }

    let mut unique_digests = BTreeSet::new();
    let mut max_error: f64 = 0.0;
    let mut errors = Vec::new();
    for handle in handles {
        match handle.join() {
            Ok(Ok((digest, error))) => {
                unique_digests.insert(digest);
                max_error = max_error.max(error);
            }
            Ok(Err(error)) => errors.push(error),
            Err(_) => errors.push("GPU worker thread panicked".to_owned()),
        }
    }
    if unique_digests.len() != 1 {
        errors.push(format!(
            "GPU workers produced {} distinct frame digests",
            unique_digests.len()
        ));
    }

    GpuThreadReport {
        threads,
        frames_per_thread: frames,
        unique_digests: unique_digests.len(),
        max_error,
        errors,
    }
}

pub fn benchmark(iterations: u32) -> BenchmarkReport {
    fn measure(mut work: impl FnMut(), iterations: u32) -> f64 {
        (0..3)
            .map(|_| {
                let start = Instant::now();
                for _ in 0..iterations {
                    work();
                }
                start.elapsed().as_nanos() as f64 / f64::from(iterations)
            })
            .fold(f64::INFINITY, f64::min)
    }

    let iterations = iterations.max(1);
    let layers = sample_layers(10);
    let stack = OverlayStack::from_layers(&layers).expect("benchmark layers are valid");
    let background = sample_background();
    let background_linear = background.to_linear().unwrap();
    let order = OverlayOrder::BottomToTop;
    let blend = order.required_blend();

    for _ in 0..1_000 {
        black_box(validate_blend_state(Some(blend), order).unwrap());
        black_box(
            stack
                .composite_unchecked(background_linear, order)
                .to_srgb(),
        );
        stack.validate().unwrap();
    }

    let unvalidated_ns = measure(
        || {
            let stack = black_box(&stack);
            black_box(validate_blend_state(Some(blend), order).unwrap());
            black_box(
                stack
                    .composite_unchecked(background_linear, order)
                    .to_srgb(),
            );
        },
        iterations,
    );
    let validated_ns = measure(
        || {
            let stack = black_box(&stack);
            black_box(validate_blend_state(Some(blend), order).unwrap());
            stack.validate().unwrap();
            black_box(
                stack
                    .composite_unchecked(background_linear, order)
                    .to_srgb(),
            );
        },
        iterations,
    );

    BenchmarkReport {
        iterations,
        unvalidated_ns,
        validated_ns,
    }
}

pub fn run_check(repetitions: u32, measure_performance: bool) -> CheckReport {
    let mut errors = Vec::new();
    let mut cases = Vec::new();
    run_color_cases(&mut cases, &mut errors);

    let mut adapter_info = None;
    let gpu_intermediate = run_gpu_cases(&mut cases, &mut errors, &mut adapter_info);
    let gpu_threads = if adapter_info.is_some() {
        let layers = sample_layers(10);
        let layer_arrays: Vec<[f32; 4]> = layers.iter().map(|layer| layer.to_array()).collect();
        let background = sample_background();
        let reference = reference_composite_srgb(
            background.to_array(),
            &layer_arrays,
            OverlayOrder::BottomToTop,
        );
        let stack = OverlayStack::from_layers(&layers).expect("GPU thread layers are valid");
        match GpuOverlay::new(
            &stack,
            background.to_linear().expect("background is valid"),
            OverlayOrder::BottomToTop,
        ) {
            Ok(Some(gpu)) => Some(run_gpu_threads(
                Arc::new(gpu),
                reference,
                THREAD_COUNT,
                GPU_THREAD_FRAMES,
            )),
            Ok(None) => None,
            Err(error) => {
                errors.push(format!("GPU threaded submission setup failed: {error}"));
                None
            }
        }
    } else {
        None
    };
    if let Some(gpu_threads) = &gpu_threads {
        if !gpu_threads.passes() {
            errors.extend(gpu_threads.errors.iter().cloned());
        }
    }
    let adapter_info = adapter_info.unwrap_or_else(|| "cpu reference (no GPU adapter)".to_owned());

    let invalid_cases = check_invalid_inputs();
    for case in &invalid_cases {
        if !case.rejected {
            errors.push(format!("{} was accepted", case.name));
        }
    }

    let stability_layers = vec![
        Srgba {
            r: 0.08,
            g: 0.10,
            b: 0.16,
            a: 0.20,
        };
        10
    ];
    let stability = run_stability(
        Srgba {
            r: 0.78,
            g: 0.82,
            b: 0.90,
            a: 1.0,
        },
        &stability_layers,
        OverlayOrder::BottomToTop,
        STABILITY_FRAMES,
    );
    if !stability.passes() {
        errors.push(format!(
            "ten-thousand-frame luminance drift {:.3e} exceeds 1e-6",
            stability.drift
        ));
    }

    let threads = run_threaded(
        sample_background(),
        &sample_layers(10),
        OverlayOrder::BottomToTop,
        THREAD_COUNT,
        STABILITY_FRAMES,
    );
    if !threads.passes() {
        errors.extend(threads.errors.iter().cloned());
    }

    let performance = measure_performance.then(|| benchmark(repetitions));
    if let Some(performance) = &performance {
        if !performance.passes_budget() {
            errors.push(format!(
                "validated frame cost ratio {:.4} exceeds 1.1",
                performance.ratio()
            ));
        }
    }

    CheckReport {
        adapter_info,
        cases,
        invalid_cases,
        bounded: BoundedReport {
            max_layers: MAX_LAYERS,
            cpu_scratch_bytes: MAX_INTERMEDIATE_BYTES,
            gpu_intermediate_bytes: gpu_intermediate,
        },
        stability,
        threads,
        gpu_threads,
        performance,
        errors,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_five_ten_layers_match_reference_in_both_orders() {
        let mut cases = Vec::new();
        let mut errors = Vec::new();
        run_color_cases(&mut cases, &mut errors);
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(cases.len(), 6);
        assert!(cases.iter().all(CaseReport::passes));
    }

    #[test]
    fn generated_color_targets_validate_in_both_orders() {
        for order in OverlayOrder::ALL {
            let target =
                crate::overlay::overlay_color_target(OVERLAY_FORMAT, order).expect("valid target");
            validate_color_target(&target, order).expect("generated target validates");
            assert_eq!(target.write_mask, ColorWrites::ALL);
            assert_eq!(target.blend, Some(order.required_blend()));
        }
    }

    #[test]
    fn malformed_inputs_are_rejected_with_stable_codes() {
        let cases = check_invalid_inputs();
        assert_eq!(cases.len(), 12);
        for case in &cases {
            assert!(case.rejected, "{} was accepted", case.name);
            assert!(
                case.code.starts_with("E_"),
                "{} has code {}",
                case.name,
                case.code
            );
        }
        let codes: BTreeSet<_> = cases.iter().map(|case| case.code.as_str()).collect();
        assert!(codes.contains("E_COLOR_OUT_OF_RANGE"));
        assert!(codes.contains("E_ALPHA_NON_FINITE"));
        assert!(codes.contains("E_ALPHA_OUT_OF_RANGE"));
        assert!(codes.contains("E_MISSING_BLEND_STATE"));
        assert!(codes.contains("E_MISSING_BLEND_PARAMETER"));
        assert!(codes.contains("E_TOO_MANY_LAYERS"));
    }

    #[test]
    fn intermediate_storage_is_bounded() {
        let stack = OverlayStack::from_layers(&sample_layers(MAX_LAYERS)).unwrap();
        assert_eq!(stack.capacity(), MAX_LAYERS);
        assert_eq!(stack.capacity_bytes(), MAX_INTERMEDIATE_BYTES);
        const { assert!(MAX_INTERMEDIATE_BYTES <= 512) };
        let mut full = stack;
        let result = full.push(Srgba::OPAQUE_BLACK);
        assert!(matches!(result, Err(OverlayError::TooManyLayers { .. })));
    }

    #[test]
    fn ten_thousand_frames_are_thread_safe_and_do_not_darken() {
        let report = run_threaded(
            sample_background(),
            &sample_layers(10),
            OverlayOrder::BottomToTop,
            THREAD_COUNT,
            STABILITY_FRAMES,
        );
        assert!(report.passes(), "{report:?}");
        assert_eq!(report.unique_digests, 1);
        assert!((report.max_luminance - report.min_luminance).abs() < 1e-9);

        let stability = run_stability(
            Srgba {
                r: 0.78,
                g: 0.82,
                b: 0.90,
                a: 1.0,
            },
            &[Srgba {
                r: 0.08,
                g: 0.10,
                b: 0.16,
                a: 0.20,
            }; 10],
            OverlayOrder::BottomToTop,
            STABILITY_FRAMES,
        );
        assert!(stability.passes(), "{stability:?}");
        assert!(stability.first_luminance > stability.retained_legacy_luminance);
    }

    #[test]
    fn benchmark_reports_a_finite_ratio() {
        let report = benchmark(20_000);
        assert!(report.ratio().is_finite());
        assert!(report.ratio() > 0.0);
    }
}
