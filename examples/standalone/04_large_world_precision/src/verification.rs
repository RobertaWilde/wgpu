use crate::precision::{
    clip_to_pixel, reference_pixel, Camera, DVec3, F32Mat4, GridOrigin, RenderFrame, DEFAULT_FAR,
    DEFAULT_FOV_Y, DEFAULT_HEIGHT, DEFAULT_NEAR, DEFAULT_WIDTH, GRID_CELL_SIZE,
};
use std::fmt;
use std::hint::black_box;
use std::time::Instant;

pub const PIXEL_TOLERANCE: f64 = 0.5;
pub const HOUR_FRAMES: u64 = 216_000;
const FIXED_DT_SECONDS: f64 = 1.0 / 60.0;
const HOUR_SPEED_METERS_PER_SECOND: f64 = 3.0;
const TEMPORAL_FRAMES: usize = 300;
const TEMPORAL_SPEED_METERS_PER_SECOND: f64 = 5.0;

#[derive(Clone, Debug)]
pub struct AccuracyReport {
    pub width: u32,
    pub height: u32,
    pub static_cases: usize,
    pub naive_max_projection_error_px: f64,
    pub precise_max_projection_error_px: f64,
    pub grid_max_projection_error_px: f64,
    pub naive_max_temporal_jitter_px: f64,
    pub precise_max_temporal_jitter_px: f64,
    pub one_hour_f64_camera_drift_m: f64,
    pub one_hour_f32_camera_drift_m: f64,
    pub one_hour_max_projection_error_px: f64,
    pub one_hour_max_temporal_jitter_px: f64,
}

impl AccuracyReport {
    #[must_use]
    pub fn passes(&self) -> bool {
        self.precise_max_projection_error_px <= PIXEL_TOLERANCE
            && self.grid_max_projection_error_px <= PIXEL_TOLERANCE
            && self.precise_max_temporal_jitter_px <= PIXEL_TOLERANCE
            && self.one_hour_max_projection_error_px <= PIXEL_TOLERANCE
            && self.one_hour_max_temporal_jitter_px <= PIXEL_TOLERANCE
            && self.one_hour_f64_camera_drift_m < 1.0e-6
    }
}

impl fmt::Display for AccuracyReport {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            formatter,
            "Large-world vertex projection acceptance ({})",
            if self.passes() { "PASS" } else { "FAIL" }
        )?;
        writeln!(formatter, "Resolution: {}x{}", self.width, self.height)?;
        writeln!(formatter, "Static adversarial cases: {}", self.static_cases)?;
        writeln!(
            formatter,
            "Max projection error (px): naive={:.6}, camera-relative f64={:.6}, grid origin={:.6}",
            self.naive_max_projection_error_px,
            self.precise_max_projection_error_px,
            self.grid_max_projection_error_px
        )?;
        writeln!(
            formatter,
            "Max frame-to-frame residual (px): naive={:.6}, camera-relative f64={:.6}",
            self.naive_max_temporal_jitter_px, self.precise_max_temporal_jitter_px
        )?;
        writeln!(
            formatter,
            "One-hour camera integration drift: f64={:.3e} m, f32 baseline={:.3} m",
            self.one_hour_f64_camera_drift_m, self.one_hour_f32_camera_drift_m
        )?;
        writeln!(
            formatter,
            "One-hour projection max error={:.6} px, max residual={:.6} px",
            self.one_hour_max_projection_error_px, self.one_hour_max_temporal_jitter_px
        )?;
        writeln!(formatter, "Pixel gate: <= {PIXEL_TOLERANCE} px")
    }
}

#[derive(Clone, Copy)]
struct StaticCase {
    camera: Camera,
    point: DVec3,
}

#[derive(Clone, Copy, Debug)]
struct TemporalMetrics {
    naive_max_error: f64,
    precise_max_error: f64,
    naive_max_jitter: f64,
    precise_max_jitter: f64,
}

impl Default for TemporalMetrics {
    fn default() -> Self {
        Self {
            naive_max_error: 0.0,
            precise_max_error: 0.0,
            naive_max_jitter: 0.0,
            precise_max_jitter: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct LongRunMetrics {
    f64_camera_drift_m: f64,
    f32_camera_drift_m: f64,
    precise_max_error_px: f64,
    precise_max_jitter_px: f64,
}

#[derive(Clone, Debug)]
pub struct PreparationBenchmark {
    pub frames: u64,
    pub draw_calls: usize,
    pub naive_nanoseconds_per_frame: f64,
    pub precise_nanoseconds_per_frame: f64,
    pub precise_over_naive_ratio: f64,
}

fn build_static_cases() -> Vec<StaticCase> {
    let anchors = [0.0, 1_000.0, 3_000.0, 10_000.0, 100_000.0, 1_000_000.0];
    let depths = [0.5, 1.0, 2.0, 5.0, 10.0];
    let aspect = DEFAULT_WIDTH as f64 / DEFAULT_HEIGHT as f64;
    let tan_half_fov = (DEFAULT_FOV_Y * 0.5).tan();

    anchors
        .into_iter()
        .flat_map(|anchor| {
            depths.into_iter().map(move |depth| {
                let edge_offset_x = 0.9 * depth * aspect * tan_half_fov;
                let offset_y = 0.2 * depth * tan_half_fov;
                let eye = DVec3::new(anchor, 0.0, 0.0);
                let target = DVec3::new(anchor, 0.0, -10.0);
                let camera = Camera::new(
                    eye,
                    target,
                    DEFAULT_WIDTH,
                    DEFAULT_HEIGHT,
                    DEFAULT_FOV_Y,
                    DEFAULT_NEAR,
                    DEFAULT_FAR,
                );
                let point = DVec3::new(anchor + edge_offset_x, offset_y, -depth);
                StaticCase { camera, point }
            })
        })
        .collect()
}

fn pixel_error(actual: [f32; 2], expected: [f64; 2]) -> f64 {
    let delta_x = actual[0] as f64 - expected[0];
    let delta_y = actual[1] as f64 - expected[1];
    delta_x.hypot(delta_y)
}

fn temporal_jitter(
    current_actual: [f32; 2],
    previous_actual: [f32; 2],
    current_reference: [f64; 2],
    previous_reference: [f64; 2],
) -> f64 {
    let actual_delta_x = current_actual[0] as f64 - previous_actual[0] as f64;
    let actual_delta_y = current_actual[1] as f64 - previous_actual[1] as f64;
    let reference_delta_x = current_reference[0] - previous_reference[0];
    let reference_delta_y = current_reference[1] - previous_reference[1];

    (actual_delta_x - reference_delta_x).hypot(actual_delta_y - reference_delta_y)
}

fn f32_dot(left: [f32; 3], right: [f32; 3]) -> f32 {
    (left[0] * right[0] + left[1] * right[1]) + left[2] * right[2]
}

fn f32_cross(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn f32_normalize(vector: [f32; 3]) -> [f32; 3] {
    let length = f32_dot(vector, vector).sqrt();
    [vector[0] / length, vector[1] / length, vector[2] / length]
}

fn f32_look_at(camera: &Camera) -> F32Mat4 {
    let eye = camera.eye.to_f32();
    let target = camera.target.to_f32();
    let up = camera.up.to_f32();
    let direction = f32_normalize([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
    let right = f32_normalize(f32_cross(direction, up));
    let camera_up = f32_normalize(f32_cross(right, direction));

    F32Mat4::from_rows([
        [right[0], right[1], right[2], -f32_dot(right, eye)],
        [
            camera_up[0],
            camera_up[1],
            camera_up[2],
            -f32_dot(camera_up, eye),
        ],
        [
            -direction[0],
            -direction[1],
            -direction[2],
            f32_dot(direction, eye),
        ],
        [0.0, 0.0, 0.0, 1.0],
    ])
}

fn f32_perspective(camera: &Camera) -> F32Mat4 {
    let fov_y = camera.fov_y_radians as f32;
    let aspect = camera.aspect() as f32;
    let near = camera.near as f32;
    let far = camera.far as f32;
    let focal_y = 1.0 / (fov_y * 0.5).tan();
    let focal_x = focal_y / aspect;
    let depth_scale = far / (far - near);
    let depth_offset = -near * far / (far - near);

    F32Mat4::from_rows([
        [focal_x, 0.0, 0.0, 0.0],
        [0.0, focal_y, 0.0, 0.0],
        [0.0, 0.0, -depth_scale, depth_offset],
        [0.0, 0.0, -1.0, 0.0],
    ])
}

fn project_naive(camera: &Camera, world: DVec3) -> [f32; 2] {
    let view_projection = f32_perspective(camera).multiply(f32_look_at(camera));
    let point = world.to_f32();
    clip_to_pixel(view_projection.transform_clip(point), camera)
}

fn project_precise(frame: &RenderFrame, world: DVec3) -> [f32; 2] {
    let view_projection = F32Mat4::from_f64(frame.relative_camera().view_projection());
    let point = frame.relative_point_f32(world);
    clip_to_pixel(view_projection.transform_clip(point), &frame.camera)
}

fn temporal_metrics(
    frames: usize,
    anchor_coordinate: f64,
    speed: f64,
    world: DVec3,
) -> TemporalMetrics {
    let mut metrics = TemporalMetrics::default();
    let mut previous: Option<([f32; 2], [f32; 2], [f64; 2])> = None;

    for frame_index in 0..frames {
        let time = frame_index as f64 * FIXED_DT_SECONDS;
        let eye = DVec3::new(anchor_coordinate + speed * time, 0.0, 0.0);
        let camera = Camera::new(
            eye,
            DVec3::new(eye.x, 0.0, -10.0),
            DEFAULT_WIDTH,
            DEFAULT_HEIGHT,
            DEFAULT_FOV_Y,
            DEFAULT_NEAR,
            DEFAULT_FAR,
        );
        let reference = reference_pixel(&camera, world);
        let naive = project_naive(&camera, world);
        let frame = RenderFrame::follow_camera(camera);
        let precise = project_precise(&frame, world);

        metrics.naive_max_error = metrics.naive_max_error.max(pixel_error(naive, reference));
        metrics.precise_max_error = metrics
            .precise_max_error
            .max(pixel_error(precise, reference));

        if let Some((previous_naive, previous_precise, previous_reference)) = previous {
            metrics.naive_max_jitter = metrics.naive_max_jitter.max(temporal_jitter(
                naive,
                previous_naive,
                reference,
                previous_reference,
            ));
            metrics.precise_max_jitter = metrics.precise_max_jitter.max(temporal_jitter(
                precise,
                previous_precise,
                reference,
                previous_reference,
            ));
        }

        previous = Some((naive, precise, reference));
    }

    metrics
}

fn one_hour_metrics() -> LongRunMetrics {
    let world = DVec3::new(10_000.0, 2.0, -12_000.0);
    let step = DVec3::new(0.0, 0.0, -HOUR_SPEED_METERS_PER_SECOND * FIXED_DT_SECONDS);
    let mut eye = DVec3::new(10_000.0, 0.0, 0.0);
    let mut max_error: f64 = 0.0;
    let mut max_jitter: f64 = 0.0;
    let mut previous: Option<([f32; 2], [f64; 2])> = None;

    for _ in 0..HOUR_FRAMES {
        eye = eye + step;
        let camera = Camera::new(
            eye,
            DVec3::new(eye.x, 0.0, eye.z - 10.0),
            DEFAULT_WIDTH,
            DEFAULT_HEIGHT,
            DEFAULT_FOV_Y,
            DEFAULT_NEAR,
            DEFAULT_FAR,
        );
        let reference = reference_pixel(&camera, world);
        let frame = RenderFrame::follow_camera(camera);
        let actual = project_precise(&frame, world);
        max_error = max_error.max(pixel_error(actual, reference));

        if let Some((previous_actual, previous_reference)) = previous {
            max_jitter = max_jitter.max(temporal_jitter(
                actual,
                previous_actual,
                reference,
                previous_reference,
            ));
        }
        previous = Some((actual, reference));
    }

    let analytic_end_z = -HOUR_SPEED_METERS_PER_SECOND * 3600.0;
    let f64_drift = (eye.z - analytic_end_z).abs();

    let mut f32_eye_z = 0.0_f32;
    let f32_step = -(HOUR_SPEED_METERS_PER_SECOND as f32 * FIXED_DT_SECONDS as f32);
    for _ in 0..HOUR_FRAMES {
        f32_eye_z += f32_step;
    }
    let f32_drift = (analytic_end_z - f32_eye_z as f64).abs();

    LongRunMetrics {
        f64_camera_drift_m: f64_drift,
        f32_camera_drift_m: f32_drift,
        precise_max_error_px: max_error,
        precise_max_jitter_px: max_jitter,
    }
}

#[must_use]
pub fn run_check() -> AccuracyReport {
    let cases = build_static_cases();
    let grid = GridOrigin::new(GRID_CELL_SIZE).expect("constant grid cell size");
    let mut naive_max_error: f64 = 0.0;
    let mut precise_max_error: f64 = 0.0;
    let mut grid_max_error: f64 = 0.0;

    for case in &cases {
        let reference = reference_pixel(&case.camera, case.point);
        let naive = project_naive(&case.camera, case.point);
        let follow_frame = RenderFrame::follow_camera(case.camera);
        let precise = project_precise(&follow_frame, case.point);
        let mut grid_origin = DVec3::zero();
        grid.update(&mut grid_origin, case.camera.eye);
        let grid_frame = RenderFrame::new(grid_origin, case.camera);
        let grid_actual = project_precise(&grid_frame, case.point);

        naive_max_error = naive_max_error.max(pixel_error(naive, reference));
        precise_max_error = precise_max_error.max(pixel_error(precise, reference));
        grid_max_error = grid_max_error.max(pixel_error(grid_actual, reference));
    }

    let temporal = temporal_metrics(
        TEMPORAL_FRAMES,
        10_000.0,
        TEMPORAL_SPEED_METERS_PER_SECOND,
        DVec3::new(10_004.0, 0.1, -2.0),
    );
    let long_run = one_hour_metrics();

    AccuracyReport {
        width: DEFAULT_WIDTH,
        height: DEFAULT_HEIGHT,
        static_cases: cases.len(),
        naive_max_projection_error_px: naive_max_error,
        precise_max_projection_error_px: precise_max_error,
        grid_max_projection_error_px: grid_max_error,
        naive_max_temporal_jitter_px: temporal.naive_max_jitter,
        precise_max_temporal_jitter_px: temporal.precise_max_jitter,
        one_hour_f64_camera_drift_m: long_run.f64_camera_drift_m,
        one_hour_f32_camera_drift_m: long_run.f32_camera_drift_m,
        one_hour_max_projection_error_px: long_run.precise_max_error_px,
        one_hour_max_temporal_jitter_px: long_run.precise_max_jitter_px,
    }
}

#[must_use]
pub fn benchmark_preparation(frames: u64, draw_calls: usize) -> PreparationBenchmark {
    let mut naive_sink = 0.0_f32;
    let naive_started = Instant::now();
    for frame in 0..frames {
        let eye_x = 10_000.0 + frame as f64 * FIXED_DT_SECONDS * TEMPORAL_SPEED_METERS_PER_SECOND;
        let camera = Camera::new(
            DVec3::new(eye_x, 0.0, 0.0),
            DVec3::new(eye_x, 0.0, -10.0),
            DEFAULT_WIDTH,
            DEFAULT_HEIGHT,
            DEFAULT_FOV_Y,
            DEFAULT_NEAR,
            DEFAULT_FAR,
        );
        let view_projection = f32_perspective(&camera).multiply(f32_look_at(&camera));
        let _ = black_box(view_projection);

        for draw in 0..draw_calls {
            let world = DVec3::new(
                10_000.0 + (draw as f64 % 2_048.0),
                (draw as f64 % 64.0) * 0.01,
                -10.0 - (draw as f64 % 128.0),
            );
            let point = world.to_f32();
            naive_sink += point[0];
            let _ = black_box(point);
        }
    }
    let naive_elapsed = naive_started.elapsed();
    let _ = black_box(naive_sink);

    let mut precise_sink = 0.0_f32;
    let precise_started = Instant::now();
    for frame in 0..frames {
        let eye_x = 10_000.0 + frame as f64 * FIXED_DT_SECONDS * TEMPORAL_SPEED_METERS_PER_SECOND;
        let camera = Camera::new(
            DVec3::new(eye_x, 0.0, 0.0),
            DVec3::new(eye_x, 0.0, -10.0),
            DEFAULT_WIDTH,
            DEFAULT_HEIGHT,
            DEFAULT_FOV_Y,
            DEFAULT_NEAR,
            DEFAULT_FAR,
        );
        let frame = RenderFrame::follow_camera(camera);
        let view_projection = frame.view_projection_f32();
        let _ = black_box(view_projection);

        for draw in 0..draw_calls {
            let world = DVec3::new(
                10_000.0 + (draw as f64 % 2_048.0),
                (draw as f64 % 64.0) * 0.01,
                -10.0 - (draw as f64 % 128.0),
            );
            let point = frame.relative_point_f32(world);
            precise_sink += point[0];
            let _ = black_box(point);
        }
    }
    let precise_elapsed = precise_started.elapsed();
    let _ = black_box(precise_sink);

    let naive_nanoseconds_per_frame = naive_elapsed.as_secs_f64() * 1_000_000_000.0 / frames as f64;
    let precise_nanoseconds_per_frame =
        precise_elapsed.as_secs_f64() * 1_000_000_000.0 / frames as f64;

    PreparationBenchmark {
        frames,
        draw_calls,
        naive_nanoseconds_per_frame,
        precise_nanoseconds_per_frame,
        precise_over_naive_ratio: precise_nanoseconds_per_frame
            / naive_nanoseconds_per_frame.max(f64::MIN_POSITIVE),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acceptance_report_meets_all_pixel_and_drift_gates() {
        let report = run_check();
        println!("{report}");
        assert!(report.passes(), "{report}");
    }

    #[test]
    fn naive_ten_kilometer_motion_exceeds_half_pixel_residual() {
        let metrics = temporal_metrics(
            TEMPORAL_FRAMES,
            10_000.0,
            TEMPORAL_SPEED_METERS_PER_SECOND,
            DVec3::new(10_004.0, 0.1, -2.0),
        );
        assert!(
            metrics.naive_max_jitter > PIXEL_TOLERANCE,
            "naive temporal residual was {:.6} px; expected the defect to be reproduced",
            metrics.naive_max_jitter
        );
    }

    #[test]
    fn preparation_benchmark_completes() {
        let benchmark = benchmark_preparation(10, 100);
        assert!(benchmark.precise_over_naive_ratio.is_finite());
        assert!(benchmark.precise_over_naive_ratio > 0.0);
    }
}
