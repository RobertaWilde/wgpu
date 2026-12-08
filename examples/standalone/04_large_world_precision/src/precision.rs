use std::f64::consts::FRAC_PI_3;

pub const DEFAULT_WIDTH: u32 = 1920;
pub const DEFAULT_HEIGHT: u32 = 1080;
pub const DEFAULT_FOV_Y: f64 = FRAC_PI_3;
pub const DEFAULT_NEAR: f64 = 0.05;
pub const DEFAULT_FAR: f64 = 100_000.0;
pub const GRID_CELL_SIZE: f64 = 64.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DVec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl DVec3 {
    #[must_use]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[must_use]
    pub const fn zero() -> Self {
        Self::new(0.0, 0.0, 0.0)
    }

    #[must_use]
    pub fn scale(self, factor: f64) -> Self {
        Self::new(self.x * factor, self.y * factor, self.z * factor)
    }

    #[must_use]
    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    #[must_use]
    pub fn cross(self, other: Self) -> Self {
        Self::new(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )
    }

    #[must_use]
    pub fn length(self) -> f64 {
        self.dot(self).sqrt()
    }

    #[must_use]
    pub fn normalized(self) -> Option<Self> {
        let length = self.length();
        (length > 0.0).then(|| self.scale(1.0 / length))
    }

    #[must_use]
    pub fn to_f32(self) -> [f32; 3] {
        [self.x as f32, self.y as f32, self.z as f32]
    }
}

impl std::ops::Add for DVec3 {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y, self.z + other.z)
    }
}

impl std::ops::Sub for DVec3 {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y, self.z - other.z)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DMat4 {
    rows: [[f64; 4]; 4],
}

impl DMat4 {
    #[must_use]
    pub const fn identity() -> Self {
        let mut rows = [[0.0; 4]; 4];
        let mut index = 0;
        while index < 4 {
            rows[index][index] = 1.0;
            index += 1;
        }
        Self { rows }
    }

    #[must_use]
    pub const fn from_rows(rows: [[f64; 4]; 4]) -> Self {
        Self { rows }
    }

    #[must_use]
    pub fn multiply(self, rhs: Self) -> Self {
        let mut rows = [[0.0; 4]; 4];
        for (row_index, row) in rows.iter_mut().enumerate() {
            for (column_index, output) in row.iter_mut().enumerate() {
                let mut value = 0.0;
                for shared in 0..4 {
                    value += self.rows[row_index][shared] * rhs.rows[shared][column_index];
                }
                *output = value;
            }
        }
        Self { rows }
    }

    #[must_use]
    pub fn transform_point(self, point: DVec3) -> DVec3 {
        let input = [point.x, point.y, point.z, 1.0];
        let mut clip = [0.0; 4];
        for (row_index, output) in clip.iter_mut().enumerate() {
            for (column_index, input_value) in input.iter().enumerate() {
                *output += self.rows[row_index][column_index] * input_value;
            }
        }
        DVec3::new(clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3])
    }

    #[must_use]
    pub fn to_wgpu_column_major_f32(self) -> [f32; 16] {
        let mut output = [0.0_f32; 16];
        for column in 0..4 {
            for row in 0..4 {
                output[column * 4 + row] = self.rows[row][column] as f32;
            }
        }
        output
    }

    #[must_use]
    pub fn look_at_wgpu(eye: DVec3, target: DVec3, up: DVec3) -> Self {
        let forward = (target - eye).normalized().unwrap_or_else(DVec3::zero);
        let right = forward
            .cross(up)
            .normalized()
            .unwrap_or_else(|| DVec3::new(1.0, 0.0, 0.0));
        let camera_up = right
            .cross(forward)
            .normalized()
            .unwrap_or_else(|| DVec3::new(0.0, 1.0, 0.0));

        Self::from_rows([
            [right.x, right.y, right.z, -right.dot(eye)],
            [camera_up.x, camera_up.y, camera_up.z, -camera_up.dot(eye)],
            [-forward.x, -forward.y, -forward.z, forward.dot(eye)],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    #[must_use]
    pub fn perspective_wgpu(fov_y_radians: f64, aspect: f64, near: f64, far: f64) -> Self {
        let focal_y = 1.0 / (fov_y_radians * 0.5).tan();
        let focal_x = focal_y / aspect;
        let depth_scale = far / (far - near);
        let depth_offset = -near * far / (far - near);

        Self::from_rows([
            [focal_x, 0.0, 0.0, 0.0],
            [0.0, focal_y, 0.0, 0.0],
            [0.0, 0.0, -depth_scale, depth_offset],
            [0.0, 0.0, -1.0, 0.0],
        ])
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub eye: DVec3,
    pub target: DVec3,
    pub up: DVec3,
    pub width: u32,
    pub height: u32,
    pub fov_y_radians: f64,
    pub near: f64,
    pub far: f64,
}

impl Camera {
    #[must_use]
    pub fn new(
        eye: DVec3,
        target: DVec3,
        width: u32,
        height: u32,
        fov_y_radians: f64,
        near: f64,
        far: f64,
    ) -> Self {
        Self {
            eye,
            target,
            up: DVec3::new(0.0, 1.0, 0.0),
            width,
            height,
            fov_y_radians,
            near,
            far,
        }
    }

    #[must_use]
    pub fn aspect(&self) -> f64 {
        self.width as f64 / self.height as f64
    }

    #[must_use]
    pub fn view_matrix(&self) -> DMat4 {
        DMat4::look_at_wgpu(self.eye, self.target, self.up)
    }

    #[must_use]
    pub fn projection_matrix(&self) -> DMat4 {
        DMat4::perspective_wgpu(self.fov_y_radians, self.aspect(), self.near, self.far)
    }

    #[must_use]
    pub fn view_projection(&self) -> DMat4 {
        self.projection_matrix().multiply(self.view_matrix())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderFrame {
    pub origin: DVec3,
    pub camera: Camera,
}

impl RenderFrame {
    #[must_use]
    pub fn new(origin: DVec3, camera: Camera) -> Self {
        Self { origin, camera }
    }

    #[must_use]
    pub fn follow_camera(camera: Camera) -> Self {
        let origin = camera.eye;
        Self { origin, camera }
    }

    #[must_use]
    pub fn relative_camera(&self) -> Camera {
        Camera {
            eye: self.camera.eye - self.origin,
            target: self.camera.target - self.origin,
            ..self.camera
        }
    }

    #[must_use]
    pub fn view_projection_f32(&self) -> [f32; 16] {
        self.relative_camera()
            .view_projection()
            .to_wgpu_column_major_f32()
    }

    #[must_use]
    pub fn relative_point_f32(&self, world: DVec3) -> [f32; 3] {
        (world - self.origin).to_f32()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GridOrigin {
    cell_size: f64,
}

impl GridOrigin {
    pub fn new(cell_size: f64) -> Result<Self, &'static str> {
        if cell_size.is_finite() && cell_size > 0.0 {
            Ok(Self { cell_size })
        } else {
            Err("grid cell size must be finite and positive")
        }
    }

    #[must_use]
    pub fn snap_axis(value: f64, cell_size: f64) -> f64 {
        (value / cell_size).round() * cell_size
    }

    #[must_use]
    pub fn snap(&self, point: DVec3) -> DVec3 {
        DVec3::new(
            Self::snap_axis(point.x, self.cell_size),
            Self::snap_axis(point.y, self.cell_size),
            Self::snap_axis(point.z, self.cell_size),
        )
    }

    pub fn update(&self, origin: &mut DVec3, camera_eye: DVec3) -> bool {
        let next_origin = self.snap(camera_eye);
        let changed = next_origin != *origin;
        *origin = next_origin;
        changed
    }
}

#[must_use]
pub fn reference_pixel(camera: &Camera, point: DVec3) -> [f64; 2] {
    let forward = (camera.target - camera.eye)
        .normalized()
        .expect("camera target must differ from eye");
    let right = forward
        .cross(camera.up)
        .normalized()
        .expect("camera direction must not be parallel to up");
    let camera_up = right
        .cross(forward)
        .normalized()
        .expect("camera basis must be orthonormal");

    let relative = point - camera.eye;
    let depth = forward.dot(relative);
    let focal_y = 1.0 / (camera.fov_y_radians * 0.5).tan();
    let ndc_x = (focal_y / camera.aspect()) * right.dot(relative) / depth;
    let ndc_y = focal_y * camera_up.dot(relative) / depth;

    [
        (ndc_x * 0.5 + 0.5) * camera.width as f64,
        (0.5 - ndc_y * 0.5) * camera.height as f64,
    ]
}

#[derive(Clone, Copy, Debug)]
pub struct F32Mat4 {
    rows: [[f32; 4]; 4],
}

impl F32Mat4 {
    #[must_use]
    pub const fn from_rows(rows: [[f32; 4]; 4]) -> Self {
        Self { rows }
    }

    #[must_use]
    pub fn from_f64(matrix: DMat4) -> Self {
        Self {
            rows: matrix.rows.map(|row| row.map(|value| value as f32)),
        }
    }

    #[must_use]
    pub fn multiply(self, rhs: Self) -> Self {
        let mut rows = [[0.0_f32; 4]; 4];
        for (row_index, row) in rows.iter_mut().enumerate() {
            for (column_index, output) in row.iter_mut().enumerate() {
                let mut value = 0.0_f32;
                for shared in 0..4 {
                    value += self.rows[row_index][shared] * rhs.rows[shared][column_index];
                }
                *output = value;
            }
        }
        Self { rows }
    }

    #[must_use]
    pub fn transform_clip(self, point: [f32; 3]) -> [f32; 4] {
        let input = [point[0], point[1], point[2], 1.0_f32];
        let mut clip = [0.0_f32; 4];
        for (row_index, output) in clip.iter_mut().enumerate() {
            for (column_index, input_value) in input.iter().enumerate() {
                *output += self.rows[row_index][column_index] * input_value;
            }
        }
        clip
    }
}

#[must_use]
pub fn clip_to_pixel(clip: [f32; 4], camera: &Camera) -> [f32; 2] {
    let ndc_x = clip[0] / clip[3];
    let ndc_y = clip[1] / clip[3];
    [
        (ndc_x * 0.5 + 0.5) * camera.width as f32,
        (0.5 - ndc_y * 0.5) * camera.height as f32,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgpu_matrix_matches_pinhole_reference() {
        let camera = Camera::new(
            DVec3::zero(),
            DVec3::new(0.0, 0.0, -10.0),
            DEFAULT_WIDTH,
            DEFAULT_HEIGHT,
            DEFAULT_FOV_Y,
            DEFAULT_NEAR,
            DEFAULT_FAR,
        );
        let point = DVec3::new(0.1, 0.2, -10.0);
        let ndc = camera.view_projection().transform_point(point);
        let matrix_pixel = [
            (ndc.x * 0.5 + 0.5) * DEFAULT_WIDTH as f64,
            (0.5 - ndc.y * 0.5) * DEFAULT_HEIGHT as f64,
        ];
        let reference = reference_pixel(&camera, point);

        assert!((matrix_pixel[0] - reference[0]).abs() < 1e-9);
        assert!((matrix_pixel[1] - reference[1]).abs() < 1e-9);
    }

    #[test]
    fn follow_origin_removes_ten_kilometer_anchor() {
        let camera = Camera::new(
            DVec3::new(10_000.0, 0.0, 0.0),
            DVec3::new(10_000.0, 0.0, -10.0),
            DEFAULT_WIDTH,
            DEFAULT_HEIGHT,
            DEFAULT_FOV_Y,
            DEFAULT_NEAR,
            DEFAULT_FAR,
        );
        let frame = RenderFrame::follow_camera(camera);
        let world = DVec3::new(10_001.25, 0.5, -2.0);
        let relative = frame.relative_point_f32(world);

        assert!((relative[0] as f64 - 1.25).abs() < 1e-6);
        assert!((relative[1] as f64 - 0.5).abs() < 1e-6);
        assert!((relative[2] as f64 + 2.0).abs() < 1e-6);
        assert!(frame
            .view_projection_f32()
            .iter()
            .all(|value| value.is_finite()));
    }

    #[test]
    fn grid_origin_snaps_near_camera() {
        let origin_grid = GridOrigin::new(GRID_CELL_SIZE).unwrap();
        let mut origin = DVec3::zero();
        let changed = origin_grid.update(&mut origin, DVec3::new(10_000.0, 0.0, 0.0));

        assert!(changed);
        assert_eq!(origin, DVec3::new(9_984.0, 0.0, 0.0));
    }

    #[test]
    fn identity_matrix_preserves_points() {
        let point = DVec3::new(1.0, 2.0, 3.0);
        assert_eq!(DMat4::identity().transform_point(point), point);
    }
}
