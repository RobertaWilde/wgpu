//! Automatic workgroup (thread group) partitioning and occupancy estimation
//! for compute dispatches.
//!
//! A compute dispatch launches a grid of workgroups, each containing
//! `workgroup_size[0..3]` invocations. A poor partition leaves GPU compute
//! units idle: an oversized group creates a partial trailing group with
//! masked lanes, while a large fixed group size (or a group size that does
//! not match the device preferences) can leave most compute units without a
//! single workgroup. The motivating symptom is an occupancy around 30%.
//!
//! This module is a pure CPU planner. For every compute task it:
//!
//! 1. chooses a legal workgroup size from the hardware limits and preferences
//!    (or validates a shader-declared requested size);
//! 2. computes the group count on every axis as
//!    `groups[d] = ceil(workload[d] / workgroup_size[d])`;
//! 3. classifies the boundary situation (empty task, work smaller than one
//!    group, partial trailing group, over-limit group size) and records the
//!    required boundary handling;
//! 4. estimates the structural occupancy of the resulting grid.
//!
//! The result is the dispatch plan table, one row per task:
//!
//! ```text
//! task | workgroup size [x, y, z] | groups [x, y, z] | boundary handling
//! ```
//!
//! The whole table is computed before any dispatch is recorded. The
//! `group_count` triple of a row is the argument triple for
//! `ComputePass::dispatch_workgroups`; the boundary plan describes the
//! bounds-check guard the shader needs for trailing or padded invocations.
//!
//! The planner never touches the HAL or the GPU, so it is safe to call from
//! the command recording path and from host-side tooling.
//!
//! # Example
//!
//! ```
//! use wgpu_core::workgroup_plan::{
//!     TaskId, TaskSpec, WorkgroupHardware, WorkgroupPlanner, Workload,
//! };
//!
//! let hardware = WorkgroupHardware::webgpu_default();
//! let planner = WorkgroupPlanner::new(hardware);
//! let tasks = [TaskSpec::new(TaskId::new(0), Workload::linear(4096))];
//! let table = planner.plan_table(&tasks).unwrap();
//! let plan = &table.plans()[0];
//! let groups = plan.group_count;
//! assert!(groups[0] >= 1);
//! // `groups` is passed to `dispatch_workgroups(groups[0], groups[1], groups[2])`.
//! // `plan.boundary` records whether the shader must guard the tail.
//! ```

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::fmt::Write as _;

/// Identifies one compute task (one planned dispatch) in the plan table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TaskId(pub u64);

impl TaskId {
    /// Creates a task identifier from its raw value.
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Returns the raw identifier.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// One axis of the three-dimensional compute grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Axis {
    /// The X axis (the fastest-varying invocation coordinate).
    X = 0,
    /// The Y axis.
    Y = 1,
    /// The Z axis.
    Z = 2,
}

impl Axis {
    /// Returns the axis index (`0`, `1` or `2`).
    pub const fn index(self) -> usize {
        self as usize
    }

    /// The three axes in X, Y, Z order.
    pub const fn all() -> [Axis; 3] {
        [Axis::X, Axis::Y, Axis::Z]
    }
}

/// The total logical work of one task, in invocation counts per axis.
///
/// A one-dimensional buffer of `n` elements is `Workload::linear(n)`
/// (`[n, 1, 1]`); a two-dimensional image is `Workload::plane(w, h)`
/// (`[w, h, 1]`). A zero extent on any axis makes the workload empty.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Workload {
    /// Number of logical invocations along X.
    pub x: u64,
    /// Number of logical invocations along Y.
    pub y: u64,
    /// Number of logical invocations along Z.
    pub z: u64,
}

impl Workload {
    /// Creates a workload from its three extents.
    pub const fn new(x: u64, y: u64, z: u64) -> Self {
        Self { x, y, z }
    }

    /// Creates a one-dimensional workload of `items` invocations.
    pub const fn linear(items: u64) -> Self {
        Self {
            x: items,
            y: 1,
            z: 1,
        }
    }

    /// Creates a two-dimensional workload of `width * height` invocations.
    pub const fn plane(width: u64, height: u64) -> Self {
        Self {
            x: width,
            y: height,
            z: 1,
        }
    }

    /// Returns the extent of one axis.
    pub const fn axis(self, axis: Axis) -> u64 {
        match axis {
            Axis::X => self.x,
            Axis::Y => self.y,
            Axis::Z => self.z,
        }
    }

    /// Returns the extents as `[x, y, z]`.
    pub const fn extents(self) -> [u64; 3] {
        [self.x, self.y, self.z]
    }

    /// Returns the total number of logical invocations.
    pub const fn total_items(self) -> u64 {
        self.x.saturating_mul(self.y).saturating_mul(self.z)
    }

    /// Returns `true` if the workload has no logical invocations.
    pub const fn is_empty(self) -> bool {
        self.total_items() == 0
    }
}

/// Hardware limits and preferences used while choosing a workgroup shape.
///
/// The five size fields mirror the WebGPU `Limits` compute fields. The extra
/// fields describe hardware preferences that WebGPU does not expose through
/// `Limits` (subgroup/wave width and compute-unit count); callers that know
/// the target device should tune them. The defaults are the WebGPU spec
/// default limits plus conservative generic GPU preferences.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkgroupHardware {
    /// `max_compute_workgroup_size_x`.
    pub max_size_x: u32,
    /// `max_compute_workgroup_size_y`.
    pub max_size_y: u32,
    /// `max_compute_workgroup_size_z`.
    pub max_size_z: u32,
    /// `max_compute_invocations_per_workgroup`.
    pub max_invocations_per_group: u32,
    /// `max_compute_workgroups_per_dimension`.
    pub max_groups_per_dimension: u32,
    /// Subgroup / warp / wave width in lanes (for wave-packing estimates).
    pub subgroup_size: u32,
    /// Number of compute units (SMs / CUs / shader cores).
    pub compute_units: u32,
    /// Resident workgroup slots per compute unit, used for the fill estimate.
    pub resident_groups_per_cu: u32,
    /// Preferred total invocations per workgroup (the hardware sweet spot).
    pub preferred_invocations: u32,
}

/// WebGPU default for `max_compute_workgroup_size_x`.
pub const WEBGPU_DEFAULT_MAX_SIZE_X: u32 = 256;
/// WebGPU default for `max_compute_workgroup_size_y`.
pub const WEBGPU_DEFAULT_MAX_SIZE_Y: u32 = 256;
/// WebGPU default for `max_compute_workgroup_size_z`.
pub const WEBGPU_DEFAULT_MAX_SIZE_Z: u32 = 64;
/// WebGPU default for `max_compute_invocations_per_workgroup`.
pub const WEBGPU_DEFAULT_MAX_INVOCATIONS_PER_GROUP: u32 = 256;
/// WebGPU default for `max_compute_workgroups_per_dimension`.
pub const WEBGPU_DEFAULT_MAX_GROUPS_PER_DIMENSION: u32 = 65_535;
/// Conservative generic subgroup width (NVIDIA warp size).
pub const DEFAULT_SUBGROUP_SIZE: u32 = 32;
/// Conservative generic compute-unit count for an unknown desktop GPU.
pub const DEFAULT_COMPUTE_UNITS: u32 = 16;
/// Conservative generic resident workgroup slots per compute unit.
pub const DEFAULT_RESIDENT_GROUPS_PER_CU: u32 = 8;
/// Generic preferred workgroup volume (four warps on a 32-lane subgroup).
pub const DEFAULT_PREFERRED_INVOCATIONS: u32 = 128;

impl WorkgroupHardware {
    /// The WebGPU specification default compute limits with generic
    /// hardware-preference estimates.
    pub const fn webgpu_default() -> Self {
        Self {
            max_size_x: WEBGPU_DEFAULT_MAX_SIZE_X,
            max_size_y: WEBGPU_DEFAULT_MAX_SIZE_Y,
            max_size_z: WEBGPU_DEFAULT_MAX_SIZE_Z,
            max_invocations_per_group: WEBGPU_DEFAULT_MAX_INVOCATIONS_PER_GROUP,
            max_groups_per_dimension: WEBGPU_DEFAULT_MAX_GROUPS_PER_DIMENSION,
            subgroup_size: DEFAULT_SUBGROUP_SIZE,
            compute_units: DEFAULT_COMPUTE_UNITS,
            resident_groups_per_cu: DEFAULT_RESIDENT_GROUPS_PER_CU,
            preferred_invocations: DEFAULT_PREFERRED_INVOCATIONS,
        }
    }

    /// Builds a profile from the compute-related fields of [`wgt::Limits`],
    /// filling the unexposed preference fields with conservative defaults.
    pub fn from_wgt_limits(limits: &wgt::Limits) -> Self {
        let max_invocations = limits.max_compute_invocations_per_workgroup.max(1);
        let preferred = (max_invocations / 2)
            .max(DEFAULT_SUBGROUP_SIZE)
            .min(max_invocations);
        Self {
            max_size_x: limits.max_compute_workgroup_size_x.max(1),
            max_size_y: limits.max_compute_workgroup_size_y.max(1),
            max_size_z: limits.max_compute_workgroup_size_z.max(1),
            max_invocations_per_group: max_invocations,
            max_groups_per_dimension: limits.max_compute_workgroups_per_dimension.max(1),
            subgroup_size: DEFAULT_SUBGROUP_SIZE,
            compute_units: DEFAULT_COMPUTE_UNITS,
            resident_groups_per_cu: DEFAULT_RESIDENT_GROUPS_PER_CU,
            preferred_invocations: preferred,
        }
    }

    /// Overrides the subgroup / warp / wave width.
    pub fn with_subgroup_size(mut self, subgroup_size: u32) -> Self {
        self.subgroup_size = subgroup_size.max(1);
        self
    }

    /// Overrides the number of compute units.
    pub fn with_compute_units(mut self, compute_units: u32) -> Self {
        self.compute_units = compute_units.max(1);
        self
    }

    /// Overrides the resident workgroup slots per compute unit.
    pub fn with_resident_groups_per_cu(mut self, slots: u32) -> Self {
        self.resident_groups_per_cu = slots.max(1);
        self
    }

    /// Overrides the preferred total invocations per workgroup.
    pub fn with_preferred_invocations(mut self, preferred: u32) -> Self {
        self.preferred_invocations = preferred.max(1);
        self
    }

    /// Returns the per-axis size cap for `axis`.
    pub const fn max_size_for_axis(self, axis: Axis) -> u32 {
        match axis {
            Axis::X => self.max_size_x,
            Axis::Y => self.max_size_y,
            Axis::Z => self.max_size_z,
        }
    }

    /// Returns the total invocation count of a workgroup shape.
    pub const fn shape_volume(size: [u32; 3]) -> u64 {
        (size[0] as u64)
            .saturating_mul(size[1] as u64)
            .saturating_mul(size[2] as u64)
    }

    /// Returns `true` if every dimension and the total invocation count are
    /// within the hardware limits.
    pub fn is_legal_shape(self, size: [u32; 3]) -> bool {
        size[0] != 0
            && size[1] != 0
            && size[2] != 0
            && size[0] <= self.max_size_x
            && size[1] <= self.max_size_y
            && size[2] <= self.max_size_z
            && Self::shape_volume(size) <= self.max_invocations_per_group as u64
    }

    /// Reduces an requested shape into the legal box.
    ///
    /// Dimensions are first clamped to their per-axis caps. If the total
    /// invocation count still exceeds `max_invocations_per_group`, the
    /// largest axis is halved until the shape fits. The result is always a
    /// legal shape.
    pub fn clamp_shape(self, requested: [u32; 3]) -> [u32; 3] {
        let mut size = [
            requested[0].max(1).min(self.max_size_x),
            requested[1].max(1).min(self.max_size_y),
            requested[2].max(1).min(self.max_size_z),
        ];
        while Self::shape_volume(size) > self.max_invocations_per_group as u64 {
            let axis = if size[0] >= size[1] && size[0] >= size[2] {
                Axis::X
            } else if size[1] >= size[2] {
                Axis::Y
            } else {
                Axis::Z
            };
            let index = axis.index();
            size[index] = (size[index] / 2).max(1);
        }
        size
    }
}

/// What the planner does when a requested workgroup size exceeds a cap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OversizePolicy {
    /// Clamp the requested shape to the largest legal shape and record the
    /// clamp in the boundary plan.
    #[default]
    ClampToLimit,
    /// Fail planning with [`WorkgroupPlanErrorKind::WorkgroupSizeExceedsLimit`].
    RejectToError,
}

/// Tunables for the automatic selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlanPolicy {
    /// Handling of an over-limit requested workgroup size.
    pub oversize: OversizePolicy,
    /// When `true`, candidates with equal estimated occupancy prefer the
    /// shape closest to `WorkgroupHardware::preferred_invocations`.
    pub prefer_hardware_shape: bool,
}

impl PlanPolicy {
    /// The default policy: clamp over-limit requests and prefer hardware
    /// shapes on occupancy ties.
    pub const fn balanced() -> Self {
        Self {
            oversize: OversizePolicy::ClampToLimit,
            prefer_hardware_shape: true,
        }
    }

    /// Strict policy that rejects any over-limit requested size.
    pub const fn strict() -> Self {
        Self {
            oversize: OversizePolicy::RejectToError,
            prefer_hardware_shape: true,
        }
    }
}

/// One compute task fed to the planner.
///
/// `requested_size` is the workgroup shape declared by the shader (for example
/// via WGSL `@workgroup_size`). When it is `None`, the planner chooses the
/// shape automatically. When it is `Some`, the shape is validated against
/// the hardware and handled according to [`PlanPolicy::oversize`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TaskSpec {
    /// The task identifier used as the first table column.
    pub id: TaskId,
    /// The total logical work of the task.
    pub workload: Workload,
    /// Optional shader-declared workgroup size `[x, y, z]`.
    pub requested_size: Option<[u32; 3]>,
}

impl TaskSpec {
    /// Creates a task with automatic workgroup-size selection.
    pub const fn new(id: TaskId, workload: Workload) -> Self {
        Self {
            id,
            workload,
            requested_size: None,
        }
    }

    /// Creates a one-dimensional task with automatic selection.
    pub fn linear(id: u64, items: u64) -> Self {
        Self::new(TaskId::new(id), Workload::linear(items))
    }

    /// Pins the task to a shader-declared workgroup size.
    pub const fn with_requested_size(mut self, size: [u32; 3]) -> Self {
        self.requested_size = Some(size);
        self
    }
}

/// Bit flags describing which boundary situations a plan row covers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BoundaryFlags(u8);

impl BoundaryFlags {
    /// No boundary condition.
    pub const NONE: Self = Self(0);
    /// The task has zero work (or the batch has no tasks); nothing dispatches.
    pub const ZERO_WORK: Self = Self(1 << 0);
    /// The workload is smaller than one chosen workgroup in at least one axis.
    pub const SMALLER_THAN_GROUP: Self = Self(1 << 1);
    /// At least one trailing group is partial (work extent not a multiple).
    pub const PARTIAL_TAIL: Self = Self(1 << 2);
    /// A requested group size exceeded a cap and was clamped to a legal shape.
    pub const SIZE_CLAMPED: Self = Self(1 << 3);

    /// Returns the raw bit mask.
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Returns `true` if `self` contains every flag in `other`.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Returns the union of two flag sets.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` if no flag is set.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl fmt::Display for BoundaryFlags {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const NAMES: [(&str, BoundaryFlags); 4] = [
            ("ZERO_WORK", BoundaryFlags::ZERO_WORK),
            ("SMALLER_THAN_GROUP", BoundaryFlags::SMALLER_THAN_GROUP),
            ("PARTIAL_TAIL", BoundaryFlags::PARTIAL_TAIL),
            ("SIZE_CLAMPED", BoundaryFlags::SIZE_CLAMPED),
        ];
        let mut first = true;
        for (name, flag) in NAMES {
            if self.contains(flag) {
                if !first {
                    f.write_str("|")?;
                }
                first = false;
                f.write_str(name)?;
            }
        }
        if first {
            f.write_str("none")?;
        }
        Ok(())
    }
}

/// The dispatch-time action required for a row's boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BoundaryMethod {
    /// Every launched invocation is valid; no shader guard is needed.
    #[default]
    ExactDispatch,
    /// Dispatch the planned groups and run a bounds-check guard in the shader
    /// (`global_invocation_id < workload`) for tail or padded lanes.
    GuardedDispatch,
    /// No dispatch is issued because the task has no work.
    SkipDispatch,
}

impl fmt::Display for BoundaryMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BoundaryMethod::ExactDispatch => f.write_str("exact"),
            BoundaryMethod::GuardedDispatch => f.write_str("guarded_shader_bound"),
            BoundaryMethod::SkipDispatch => f.write_str("skip"),
        }
    }
}

/// The boundary handling recorded for one plan row (the fourth table column).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundaryPlan {
    /// The action the dispatch path must take.
    pub method: BoundaryMethod,
    /// Which boundary situations were detected and covered.
    pub flags: BoundaryFlags,
    /// Valid positions inside the final group on each axis (`0` for an empty
    /// task; otherwise in `1..=workgroup_size[d]`).
    pub tail_extent: [u32; 3],
    /// Number of valid invocations in the trailing group volume.
    pub tail_valid_invocations: u64,
    /// Invocations launched beyond the logical workload (tail rounding and
    /// wave-aligned padding).
    pub padding_invocations: u64,
    /// The caller-requested shape before clamping, if any.
    pub requested_size: Option<[u32; 3]>,
    /// The legal shape actually used after an over-limit clamp.
    pub clamped_size: Option<[u32; 3]>,
}

/// The dominant reason the estimated occupancy is below the ideal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OccupancyBottleneck {
    /// The task has no work.
    Empty,
    /// Too few groups to cover the compute units (the typical ~30% case).
    TooFewGroups,
    /// The trailing groups waste a large fraction of launched invocations.
    BoundaryWaste,
    /// The workgroup volume is not packed into full subgroups/waves.
    UnalignedWorkgroup,
    /// Grid coverage, boundary efficiency and wave packing are all high.
    #[default]
    Balanced,
}

/// Structural occupancy estimate for one planned dispatch.
///
/// This is a geometry-based estimate, not a hardware profiler measurement:
/// it ignores register pressure, shared-memory usage and scheduler effects.
/// The headline [`OccupancyEstimate::estimated_occupancy`] is the product of
/// boundary efficiency, wave packing and compute-unit coverage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OccupancyEstimate {
    /// Logical invocations required by the task.
    pub work_items: u64,
    /// Invocations actually launched (`groups * workgroup_size`).
    pub launched_items: u64,
    /// Launched invocations that execute no logical work.
    pub wasted_items: u64,
    /// Total number of workgroups launched.
    pub group_count: u64,
    /// `work_items / launched_items` in `[0, 1]`.
    pub boundary_efficiency: f64,
    /// Fraction of lanes packed into full subgroups for the chosen group shape.
    pub wave_packing: f64,
    /// Fraction of compute units that receive at least one group.
    pub cu_coverage: f64,
    /// Fraction of resident workgroup slots filled by the grid.
    pub resident_slot_fill: f64,
    /// Combined structural occupancy in `[0, 1]`.
    pub estimated_occupancy: f64,
    /// The limiting factor for this plan.
    pub bottleneck: OccupancyBottleneck,
}

impl OccupancyEstimate {
    /// Returns the combined occupancy as a percentage in `[0, 100]`.
    pub fn percent(&self) -> f64 {
        self.estimated_occupancy * 100.0
    }
}

/// One row of the dispatch plan table.
///
/// The four required columns are [`WorkgroupPlan::task`],
/// [`WorkgroupPlan::workgroup_size`], [`WorkgroupPlan::group_count`] and
/// [`WorkgroupPlan::boundary`]. [`WorkgroupPlan::occupancy`] carries the
/// occupancy estimate for the row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkgroupPlan {
    /// Column 1: the task being planned.
    pub task: TaskSpec,
    /// Column 2: the chosen workgroup size `[x, y, z]`.
    pub workgroup_size: [u32; 3],
    /// Column 3: the number of groups `[x, y, z]` (dispatch arguments).
    pub group_count: [u32; 3],
    /// Column 4: the boundary handling method and classification.
    pub boundary: BoundaryPlan,
    /// Occupancy estimate for this partition.
    pub occupancy: OccupancyEstimate,
}

impl WorkgroupPlan {
    /// Returns the task identifier of the row.
    pub const fn task_id(&self) -> TaskId {
        self.task.id
    }

    /// Returns the `dispatch_workgroups(x, y, z)` argument triple.
    pub const fn dispatch_groups(&self) -> [u32; 3] {
        self.group_count
    }

    /// Returns `true` if this row records a dispatch that should be skipped.
    pub const fn is_skipped(&self) -> bool {
        matches!(self.boundary.method, BoundaryMethod::SkipDispatch)
    }
}

/// Aggregate occupancy and boundary counters for a whole plan table.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlanTableSummary {
    /// Number of rows (tasks) in the table.
    pub task_count: usize,
    /// Sum of logical work items.
    pub total_work_items: u64,
    /// Sum of launched invocations.
    pub total_launched_items: u64,
    /// Sum of launched workgroups.
    pub total_groups: u64,
    /// Work-weighted mean estimated occupancy in `[0, 1]`.
    pub weighted_occupancy: f64,
    /// Lowest row occupancy in `[0, 1]`.
    pub worst_occupancy: f64,
    /// Number of zero-work rows skipped at dispatch.
    pub empty_tasks: usize,
    /// Number of rows requiring a shader boundary guard.
    pub guarded_tasks: usize,
    /// Number of rows whose requested size was clamped.
    pub clamped_tasks: usize,
}

/// The structural plan table: one [`WorkgroupPlan`] row per task, computed
/// before dispatch.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorkgroupPlanTable {
    rows: Vec<WorkgroupPlan>,
}

impl WorkgroupPlanTable {
    /// Creates an empty table.
    pub fn new() -> Self {
        Self { rows: Vec::new() }
    }

    /// Creates an empty table with room for `capacity` rows.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            rows: Vec::with_capacity(capacity),
        }
    }

    /// Returns the number of planned tasks.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Returns `true` if the table has no rows (the zero-task case).
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Returns the table rows in task order.
    pub fn plans(&self) -> &[WorkgroupPlan] {
        &self.rows
    }

    /// Iterates over the rows.
    pub fn iter(&self) -> core::slice::Iter<'_, WorkgroupPlan> {
        self.rows.iter()
    }

    /// Looks up a row by task identifier.
    pub fn get(&self, id: TaskId) -> Option<&WorkgroupPlan> {
        self.rows.iter().find(|row| row.task.id == id)
    }

    /// Returns the total number of workgroups across all rows.
    pub fn total_groups(&self) -> u64 {
        self.rows.iter().fold(0u64, |total, row| {
            total.saturating_add(row.occupancy.group_count)
        })
    }

    /// Computes aggregate occupancy and boundary counters for the table.
    pub fn summary(&self) -> PlanTableSummary {
        let mut summary = PlanTableSummary {
            task_count: self.rows.len(),
            ..Default::default()
        };
        let mut weighted = 0.0f64;
        let mut worst = f64::INFINITY;
        for row in &self.rows {
            summary.total_work_items = summary
                .total_work_items
                .saturating_add(row.occupancy.work_items);
            summary.total_launched_items = summary
                .total_launched_items
                .saturating_add(row.occupancy.launched_items);
            summary.total_groups = summary
                .total_groups
                .saturating_add(row.occupancy.group_count);
            weighted += row.occupancy.estimated_occupancy * row.occupancy.work_items as f64;
            worst = worst.min(row.occupancy.estimated_occupancy);
            if row.is_skipped() {
                summary.empty_tasks += 1;
            }
            if row.boundary.method == BoundaryMethod::GuardedDispatch {
                summary.guarded_tasks += 1;
            }
            if row.boundary.flags.contains(BoundaryFlags::SIZE_CLAMPED) {
                summary.clamped_tasks += 1;
            }
        }
        if summary.total_work_items > 0 {
            summary.weighted_occupancy = weighted / summary.total_work_items as f64;
        }
        if !self.rows.is_empty() {
            summary.worst_occupancy = worst;
        }
        summary
    }

    /// Renders the table as aligned text with the four required columns.
    ///
    /// This is intended for logs, diagnostics and tests; the structured
    /// [`WorkgroupPlanTable::plans`] accessor is the programmatic interface.
    pub fn format_table(&self) -> String {
        let mut out = String::new();
        let _ = self.write_table(&mut out);
        out
    }

    fn write_table(&self, out: &mut String) -> fmt::Result {
        out.write_str("task | workgroup_size [x,y,z] | groups [x,y,z] | boundary handling\n")?;
        if self.rows.is_empty() {
            out.write_str("(no tasks; nothing to dispatch)\n")?;
            return Ok(());
        }
        for row in &self.rows {
            let b = &row.boundary;
            writeln!(
                out,
                "{:>6} | [{:>3}, {:>3}, {:>3}] | [{:>6}, {:>6}, {:>6}] | {} [{}] tail=[{},{},{}] pad={}",
                row.task.id.get(),
                row.workgroup_size[0],
                row.workgroup_size[1],
                row.workgroup_size[2],
                row.group_count[0],
                row.group_count[1],
                row.group_count[2],
                b.method,
                b.flags,
                b.tail_extent[0],
                b.tail_extent[1],
                b.tail_extent[2],
                b.padding_invocations,
            )?;
        }
        Ok(())
    }
}

impl IntoIterator for WorkgroupPlanTable {
    type Item = WorkgroupPlan;
    type IntoIter = alloc::vec::IntoIter<WorkgroupPlan>;

    fn into_iter(self) -> Self::IntoIter {
        self.rows.into_iter()
    }
}

/// An error produced while planning a dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkgroupPlanErrorKind {
    /// A requested workgroup size (or its total invocation count) exceeds a
    /// hardware cap under the [`OversizePolicy::RejectToError`] policy.
    WorkgroupSizeExceedsLimit {
        /// The task whose requested size was rejected.
        task: TaskId,
        /// The requested shape.
        requested: [u32; 3],
        /// The per-axis caps `[max_size_x, max_size_y, max_size_z]`.
        max_size: [u32; 3],
        /// The total invocations per workgroup cap.
        max_invocations_per_group: u32,
    },
    /// Even the largest legal group size would require more groups on one
    /// axis than `max_compute_workgroups_per_dimension` allows; the task must
    /// be split into multiple dispatches.
    GroupCountExceedsDimension {
        /// The task that cannot fit a single dispatch.
        task: TaskId,
        /// The overflowing axis.
        axis: Axis,
        /// The required group count at the chosen (or maximal) group size.
        required_groups: u64,
        /// The per-dimension group limit.
        limit: u32,
    },
}

/// A planning error with the optional task it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkgroupPlanError {
    /// The failing task, when the error is tied to one.
    pub task: Option<TaskId>,
    /// The detailed failure.
    pub kind: WorkgroupPlanErrorKind,
}

impl WorkgroupPlanError {
    fn new(task: TaskId, kind: WorkgroupPlanErrorKind) -> Self {
        Self {
            task: Some(task),
            kind,
        }
    }
}

impl fmt::Display for WorkgroupPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            WorkgroupPlanErrorKind::WorkgroupSizeExceedsLimit {
                task,
                requested,
                max_size,
                max_invocations_per_group,
            } => write!(
                f,
                "task {}: requested workgroup size {requested:?} exceeds hardware limits \
                 (per-axis caps {max_size:?}, max invocations per group \
                 {max_invocations_per_group})",
                task.get()
            ),
            WorkgroupPlanErrorKind::GroupCountExceedsDimension {
                task,
                axis,
                required_groups,
                limit,
            } => write!(
                f,
                "task {}: {} axis requires {required_groups} workgroups but the limit is {limit}",
                task.get(),
                match axis {
                    Axis::X => "X",
                    Axis::Y => "Y",
                    Axis::Z => "Z",
                }
            ),
        }
    }
}

impl core::error::Error for WorkgroupPlanError {}

/// The automatic workgroup partitioner.
///
/// Construct one with [`WorkgroupPlanner::new`] for a device profile and call
/// [`WorkgroupPlanner::plan_task`] or [`WorkgroupPlanner::plan_table`].
#[derive(Clone, Copy, Debug)]
pub struct WorkgroupPlanner {
    hardware: WorkgroupHardware,
    policy: PlanPolicy,
}

impl WorkgroupPlanner {
    /// Creates a planner for the given hardware profile with the default
    /// [`PlanPolicy::balanced`].
    pub fn new(hardware: WorkgroupHardware) -> Self {
        Self {
            hardware,
            policy: PlanPolicy::balanced(),
        }
    }

    /// Replaces the planning policy.
    pub const fn with_policy(mut self, policy: PlanPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Returns the hardware profile used by this planner.
    pub const fn hardware(&self) -> WorkgroupHardware {
        self.hardware
    }

    /// Plans one task and returns its table row.
    pub fn plan_task(&self, task: TaskSpec) -> Result<WorkgroupPlan, WorkgroupPlanError> {
        if task.workload.is_empty() {
            return Ok(empty_plan(task));
        }

        let (size, clamp_flags, requested) = match task.requested_size {
            Some(requested) => {
                if self.hardware.is_legal_shape(requested) {
                    (requested, BoundaryFlags::NONE, Some(requested))
                } else {
                    match self.policy.oversize {
                        OversizePolicy::RejectToError => {
                            return Err(WorkgroupPlanError::new(
                                task.id,
                                WorkgroupPlanErrorKind::WorkgroupSizeExceedsLimit {
                                    task: task.id,
                                    requested,
                                    max_size: [
                                        self.hardware.max_size_x,
                                        self.hardware.max_size_y,
                                        self.hardware.max_size_z,
                                    ],
                                    max_invocations_per_group: self
                                        .hardware
                                        .max_invocations_per_group,
                                },
                            ));
                        }
                        OversizePolicy::ClampToLimit => {
                            let clamped = self.hardware.clamp_shape(requested);
                            (clamped, BoundaryFlags::SIZE_CLAMPED, Some(requested))
                        }
                    }
                }
            }
            None => {
                let size = self.select_size(task.id, task.workload)?;
                (size, BoundaryFlags::NONE, None)
            }
        };

        self.build_row(task, size, clamp_flags, requested)
    }

    /// Plans every task and returns the complete table.
    ///
    /// Planning is purely arithmetic and allocates only the row vector. The
    /// 10,000-dispatch gate in `wgpu-core/benches/workgroup_plan.rs` keeps a
    /// full batch well under 20 ms.
    pub fn plan_table(&self, tasks: &[TaskSpec]) -> Result<WorkgroupPlanTable, WorkgroupPlanError> {
        let mut rows = Vec::with_capacity(tasks.len());
        for task in tasks {
            rows.push(self.plan_task(*task)?);
        }
        Ok(WorkgroupPlanTable { rows })
    }

    fn build_row(
        &self,
        task: TaskSpec,
        size: [u32; 3],
        extra_flags: BoundaryFlags,
        requested: Option<[u32; 3]>,
    ) -> Result<WorkgroupPlan, WorkgroupPlanError> {
        let groups = group_counts(&self.hardware, task.id, task.workload, size)?;
        let boundary = classify_boundary(task.workload, size, groups, extra_flags, requested);
        let occupancy = estimate_occupancy(&self.hardware, task.workload, size, groups);
        Ok(WorkgroupPlan {
            task,
            workgroup_size: size,
            group_count: groups,
            boundary,
            occupancy,
        })
    }

    fn select_size(
        &self,
        task_id: TaskId,
        workload: Workload,
    ) -> Result<[u32; 3], WorkgroupPlanError> {
        let hardware = &self.hardware;
        let extents = workload.extents();
        let mut candidates = [
            AxisCandidates::build(
                extents[0],
                hardware.max_size_x,
                hardware.subgroup_size,
                hardware.preferred_invocations,
            ),
            AxisCandidates::build(
                extents[1],
                hardware.max_size_y,
                hardware.subgroup_size,
                hardware.preferred_invocations,
            ),
            AxisCandidates::build(
                extents[2],
                hardware.max_size_z,
                hardware.subgroup_size,
                hardware.preferred_invocations,
            ),
        ];
        for list in &mut candidates {
            list.sort();
        }

        let mut best: Option<Selection> = None;
        for &size_x in candidates[0].as_slice() {
            for &size_y in candidates[1].as_slice() {
                let pair_volume = (size_x as u64).saturating_mul(size_y as u64);
                if pair_volume > hardware.max_invocations_per_group as u64 {
                    break;
                }
                for &size_z in candidates[2].as_slice() {
                    let volume = pair_volume.saturating_mul(size_z as u64);
                    if volume > hardware.max_invocations_per_group as u64 {
                        break;
                    }
                    let size = [size_x, size_y, size_z];
                    let Some(score) = score_shape(hardware, workload, size) else {
                        continue;
                    };
                    let preference_distance =
                        volume.abs_diff(hardware.preferred_invocations as u64);
                    let candidate = Selection {
                        size,
                        occupancy: score,
                        preference_distance,
                        volume,
                    };
                    if best
                        .as_ref()
                        .is_none_or(|current| candidate.is_better(current, self.policy))
                    {
                        best = Some(candidate);
                    }
                }
            }
        }

        best.map(|selection| selection.size)
            .ok_or_else(|| dimension_overflow_error(&self.hardware, task_id, workload))
    }
}

/// Plans one task with a freshly constructed default-policy planner.
pub fn plan_task(
    task: TaskSpec,
    hardware: WorkgroupHardware,
) -> Result<WorkgroupPlan, WorkgroupPlanError> {
    WorkgroupPlanner::new(hardware).plan_task(task)
}

/// Plans a task batch with a freshly constructed default-policy planner.
pub fn plan_table(
    tasks: &[TaskSpec],
    hardware: WorkgroupHardware,
) -> Result<WorkgroupPlanTable, WorkgroupPlanError> {
    WorkgroupPlanner::new(hardware).plan_table(tasks)
}

fn empty_plan(task: TaskSpec) -> WorkgroupPlan {
    let boundary = BoundaryPlan {
        method: BoundaryMethod::SkipDispatch,
        flags: BoundaryFlags::ZERO_WORK,
        tail_extent: [0; 3],
        tail_valid_invocations: 0,
        padding_invocations: 0,
        requested_size: task.requested_size,
        clamped_size: None,
    };
    let occupancy = OccupancyEstimate {
        work_items: 0,
        launched_items: 0,
        wasted_items: 0,
        group_count: 0,
        boundary_efficiency: 0.0,
        wave_packing: 0.0,
        cu_coverage: 0.0,
        resident_slot_fill: 0.0,
        estimated_occupancy: 0.0,
        bottleneck: OccupancyBottleneck::Empty,
    };
    WorkgroupPlan {
        task,
        workgroup_size: [1, 1, 1],
        group_count: [0, 0, 0],
        boundary,
        occupancy,
    }
}

fn group_counts(
    hardware: &WorkgroupHardware,
    task_id: TaskId,
    workload: Workload,
    size: [u32; 3],
) -> Result<[u32; 3], WorkgroupPlanError> {
    let extents = workload.extents();
    let mut groups = [0u32; 3];
    for axis in Axis::all() {
        let index = axis.index();
        let required = extents[index].div_ceil(size[index] as u64);
        if required > hardware.max_groups_per_dimension as u64 {
            return Err(WorkgroupPlanError::new(
                task_id,
                WorkgroupPlanErrorKind::GroupCountExceedsDimension {
                    task: task_id,
                    axis,
                    required_groups: required,
                    limit: hardware.max_groups_per_dimension,
                },
            ));
        }
        groups[index] = required as u32;
    }
    Ok(groups)
}

fn dimension_overflow_error(
    hardware: &WorkgroupHardware,
    task_id: TaskId,
    workload: Workload,
) -> WorkgroupPlanError {
    let extents = workload.extents();
    for axis in Axis::all() {
        let index = axis.index();
        let max_size = hardware.max_size_for_axis(axis);
        let required = extents[index].div_ceil(max_size as u64);
        if required > hardware.max_groups_per_dimension as u64 {
            return WorkgroupPlanError::new(
                task_id,
                WorkgroupPlanErrorKind::GroupCountExceedsDimension {
                    task: task_id,
                    axis,
                    required_groups: required,
                    limit: hardware.max_groups_per_dimension,
                },
            );
        }
    }
    WorkgroupPlanError::new(
        task_id,
        WorkgroupPlanErrorKind::GroupCountExceedsDimension {
            task: task_id,
            axis: Axis::X,
            required_groups: 0,
            limit: hardware.max_groups_per_dimension,
        },
    )
}

fn classify_boundary(
    workload: Workload,
    size: [u32; 3],
    groups: [u32; 3],
    extra_flags: BoundaryFlags,
    requested: Option<[u32; 3]>,
) -> BoundaryPlan {
    let extents = workload.extents();
    let mut flags = extra_flags;
    let mut tail_extent = [0u32; 3];
    let mut partial_tail = false;
    let mut smaller_than_group = false;

    for axis in Axis::all() {
        let index = axis.index();
        let work = extents[index];
        let group_size = size[index] as u64;
        let group_count = groups[index] as u64;
        let tail_valid = work - (group_count - 1) * group_size;
        tail_extent[index] = tail_valid as u32;
        if tail_valid < group_size {
            partial_tail = true;
        }
        if group_count == 1 && work < group_size {
            smaller_than_group = true;
        }
    }

    if partial_tail {
        flags = flags.union(BoundaryFlags::PARTIAL_TAIL);
    }
    if smaller_than_group {
        flags = flags.union(BoundaryFlags::SMALLER_THAN_GROUP);
    }

    let work_items = workload.total_items();
    let group_count_volume = (groups[0] as u64)
        .saturating_mul(groups[1] as u64)
        .saturating_mul(groups[2] as u64);
    let launched_items = group_count_volume.saturating_mul(WorkgroupHardware::shape_volume(size));
    let padding_invocations = launched_items.saturating_sub(work_items);
    let tail_valid_invocations = (tail_extent[0] as u64)
        .saturating_mul(tail_extent[1] as u64)
        .saturating_mul(tail_extent[2] as u64);

    let method = if flags.contains(BoundaryFlags::PARTIAL_TAIL)
        || flags.contains(BoundaryFlags::SMALLER_THAN_GROUP)
    {
        BoundaryMethod::GuardedDispatch
    } else {
        BoundaryMethod::ExactDispatch
    };

    BoundaryPlan {
        method,
        flags,
        tail_extent,
        tail_valid_invocations,
        padding_invocations,
        requested_size: requested,
        clamped_size: if flags.contains(BoundaryFlags::SIZE_CLAMPED) {
            Some(size)
        } else {
            None
        },
    }
}

fn estimate_occupancy(
    hardware: &WorkgroupHardware,
    workload: Workload,
    size: [u32; 3],
    groups: [u32; 3],
) -> OccupancyEstimate {
    let work_items = workload.total_items();
    let group_volume = WorkgroupHardware::shape_volume(size);
    let group_count = (groups[0] as u64)
        .saturating_mul(groups[1] as u64)
        .saturating_mul(groups[2] as u64);
    let launched_items = group_count.saturating_mul(group_volume);
    let wasted_items = launched_items.saturating_sub(work_items);

    let boundary_efficiency = if launched_items == 0 {
        0.0
    } else {
        work_items as f64 / launched_items as f64
    };

    let subgroup = hardware.subgroup_size.max(1) as u64;
    let waves_per_group = group_volume.div_ceil(subgroup);
    let packed_lanes = waves_per_group.saturating_mul(subgroup);
    let wave_packing = if packed_lanes == 0 {
        0.0
    } else {
        group_volume as f64 / packed_lanes as f64
    };

    let compute_units = hardware.compute_units.max(1) as f64;
    let cu_coverage = (group_count as f64 / compute_units).min(1.0);

    let resident_slots =
        hardware.compute_units.max(1) as u64 * hardware.resident_groups_per_cu.max(1) as u64;
    let resident_slot_fill = if resident_slots == 0 {
        0.0
    } else {
        (group_count as f64 / resident_slots as f64).min(1.0)
    };

    let estimated_occupancy = boundary_efficiency * wave_packing * cu_coverage;
    let bottleneck =
        classify_bottleneck(work_items, cu_coverage, boundary_efficiency, wave_packing);

    OccupancyEstimate {
        work_items,
        launched_items,
        wasted_items,
        group_count,
        boundary_efficiency,
        wave_packing,
        cu_coverage,
        resident_slot_fill,
        estimated_occupancy,
        bottleneck,
    }
}

/// Selection-time score using the same combined occupancy formula as
/// [`estimate_occupancy`] without building the full estimate. Returns `None`
/// when the shape exceeds the per-dimension group limit.
fn score_shape(hardware: &WorkgroupHardware, workload: Workload, size: [u32; 3]) -> Option<f64> {
    let groups = group_counts(hardware, TaskId::new(0), workload, size).ok()?;
    let work_items = workload.total_items();
    let group_volume = WorkgroupHardware::shape_volume(size);
    let group_count = (groups[0] as u64)
        .saturating_mul(groups[1] as u64)
        .saturating_mul(groups[2] as u64);
    let launched_items = group_count.saturating_mul(group_volume);

    let boundary_efficiency = if launched_items == 0 {
        0.0
    } else {
        work_items as f64 / launched_items as f64
    };
    let subgroup = hardware.subgroup_size.max(1) as u64;
    let waves_per_group = group_volume.div_ceil(subgroup);
    let packed_lanes = waves_per_group.saturating_mul(subgroup);
    let wave_packing = if packed_lanes == 0 {
        0.0
    } else {
        group_volume as f64 / packed_lanes as f64
    };
    let compute_units = hardware.compute_units.max(1) as f64;
    let cu_coverage = (group_count as f64 / compute_units).min(1.0);

    Some(boundary_efficiency * wave_packing * cu_coverage)
}

fn classify_bottleneck(
    work_items: u64,
    cu_coverage: f64,
    boundary_efficiency: f64,
    wave_packing: f64,
) -> OccupancyBottleneck {
    if work_items == 0 {
        OccupancyBottleneck::Empty
    } else if cu_coverage < 0.999 {
        OccupancyBottleneck::TooFewGroups
    } else if boundary_efficiency < 0.9 {
        OccupancyBottleneck::BoundaryWaste
    } else if wave_packing < 0.9 {
        OccupancyBottleneck::UnalignedWorkgroup
    } else {
        OccupancyBottleneck::Balanced
    }
}

/// A scored candidate shape during automatic selection.
#[derive(Clone, Copy, Debug)]
struct Selection {
    size: [u32; 3],
    occupancy: f64,
    preference_distance: u64,
    volume: u64,
}

impl Selection {
    /// Returns `true` if `self` should replace `current` as the best candidate.
    fn is_better(self, current: &Self, policy: PlanPolicy) -> bool {
        const OCCUPANCY_EPSILON: f64 = 1e-12;
        let difference = self.occupancy - current.occupancy;
        if difference > OCCUPANCY_EPSILON {
            return true;
        }
        if difference < -OCCUPANCY_EPSILON {
            return false;
        }
        if policy.prefer_hardware_shape && self.preference_distance != current.preference_distance {
            return self.preference_distance < current.preference_distance;
        }
        if self.volume != current.volume {
            return self.volume > current.volume;
        }
        false
    }
}

/// A small stack-allocated, deduplicated and sorted list of axis sizes.
#[derive(Clone, Copy, Debug)]
struct AxisCandidates {
    items: [u32; 32],
    len: usize,
}

const POWER_OF_TWO_SIZES: [u32; 11] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];

impl AxisCandidates {
    fn build(work: u64, cap: u32, subgroup: u32, preferred: u32) -> Self {
        let mut list = Self {
            items: [0; 32],
            len: 0,
        };
        for &power in &POWER_OF_TWO_SIZES {
            list.push(power.min(cap));
        }
        let mut multiple = subgroup.max(1);
        while multiple <= cap {
            list.push(multiple);
            if multiple > cap / 2 {
                break;
            }
            multiple = multiple.saturating_mul(2);
        }
        if work > 0 {
            list.push((work.min(cap as u64)) as u32);
        }
        if preferred > 0 {
            list.push(preferred.min(cap));
        }
        list.sort();
        list
    }

    fn push(&mut self, value: u32) {
        if value == 0 || self.len == self.items.len() {
            return;
        }
        if self.items[..self.len].contains(&value) {
            return;
        }
        self.items[self.len] = value;
        self.len += 1;
    }

    fn sort(&mut self) {
        self.items[..self.len].sort_unstable();
    }

    fn as_slice(&self) -> &[u32] {
        &self.items[..self.len]
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::std_instead_of_core, clippy::std_instead_of_alloc)]

    use super::*;
    use std::hint::black_box;
    use std::println;
    use std::time::{Duration, Instant};

    fn default_hardware() -> WorkgroupHardware {
        WorkgroupHardware::webgpu_default()
    }

    fn auto_planner() -> WorkgroupPlanner {
        WorkgroupPlanner::new(default_hardware())
    }

    #[test]
    fn table_has_task_size_groups_and_boundary_columns() {
        let table = auto_planner()
            .plan_table(&[
                TaskSpec::linear(0, 4096),
                TaskSpec::new(TaskId::new(1), Workload::plane(1920, 1080)),
            ])
            .unwrap();

        assert_eq!(table.len(), 2);
        let rendered = table.format_table();
        assert!(rendered.contains("task | workgroup_size"));
        assert!(rendered.contains("groups [x,y,z]"));
        assert!(rendered.contains("boundary handling"));
        assert!(rendered.contains("     0"));
        assert!(rendered.contains("     1"));

        let first = &table.plans()[0];
        assert_eq!(first.task.id, TaskId::new(0));
        assert_eq!(first.group_count, first.dispatch_groups());
        assert!(default_hardware().is_legal_shape(first.workgroup_size));
    }

    #[test]
    fn empty_task_batch_produces_empty_table() {
        let table = auto_planner().plan_table(&[]).unwrap();
        assert!(table.is_empty());
        assert_eq!(table.len(), 0);
        assert_eq!(table.total_groups(), 0);
        let summary = table.summary();
        assert_eq!(summary.task_count, 0);
        assert_eq!(summary.weighted_occupancy, 0.0);
        let rendered = table.format_table();
        assert!(rendered.contains("(no tasks"));
    }

    #[test]
    fn zero_work_task_is_recorded_as_skip() {
        let plan = auto_planner()
            .plan_task(TaskSpec::new(TaskId::new(42), Workload::new(0, 0, 0)))
            .unwrap();
        assert_eq!(plan.task_id(), TaskId::new(42));
        assert_eq!(plan.group_count, [0, 0, 0]);
        assert!(plan.is_skipped());
        assert_eq!(plan.boundary.method, BoundaryMethod::SkipDispatch);
        assert!(plan.boundary.flags.contains(BoundaryFlags::ZERO_WORK));
        assert_eq!(plan.occupancy.bottleneck, OccupancyBottleneck::Empty);
        assert_eq!(plan.occupancy.estimated_occupancy, 0.0);

        let table = WorkgroupPlanTable::new();
        assert!(table.is_empty());
    }

    #[test]
    fn work_smaller_than_one_group_uses_single_guarded_group() {
        let task = TaskSpec::linear(7, 10).with_requested_size([32, 1, 1]);
        let plan = auto_planner().plan_task(task).unwrap();

        assert_eq!(plan.workgroup_size, [32, 1, 1]);
        assert_eq!(plan.group_count, [1, 1, 1]);
        assert!(plan
            .boundary
            .flags
            .contains(BoundaryFlags::SMALLER_THAN_GROUP));
        assert!(plan.boundary.flags.contains(BoundaryFlags::PARTIAL_TAIL));
        assert_eq!(plan.boundary.method, BoundaryMethod::GuardedDispatch);
        assert_eq!(plan.boundary.tail_extent, [10, 1, 1]);
        assert_eq!(plan.boundary.padding_invocations, 32 - 10);
        assert_eq!(plan.occupancy.bottleneck, OccupancyBottleneck::TooFewGroups);
        assert!((plan.occupancy.cu_coverage - 1.0 / 16.0).abs() < 1e-12);
    }

    #[test]
    fn partial_boundary_group_is_classified_per_axis() {
        let one_d = TaskSpec::linear(11, 100).with_requested_size([32, 1, 1]);
        let plan = auto_planner().plan_task(one_d).unwrap();
        assert_eq!(plan.group_count, [4, 1, 1]);
        assert_eq!(plan.boundary.tail_extent, [4, 1, 1]);
        assert!(plan.boundary.flags.contains(BoundaryFlags::PARTIAL_TAIL));
        assert!(!plan
            .boundary
            .flags
            .contains(BoundaryFlags::SMALLER_THAN_GROUP));
        assert_eq!(plan.boundary.method, BoundaryMethod::GuardedDispatch);
        assert_eq!(plan.boundary.padding_invocations, 128 - 100);
        assert_eq!(plan.boundary.tail_valid_invocations, 4);

        let two_d = TaskSpec::new(TaskId::new(12), Workload::plane(100, 37))
            .with_requested_size([16, 8, 1]);
        let plan = auto_planner().plan_task(two_d).unwrap();
        assert_eq!(plan.group_count, [7, 5, 1]);
        assert_eq!(plan.boundary.tail_extent, [4, 5, 1]);
        assert_eq!(plan.boundary.padding_invocations, 7 * 16 * 5 * 8 - 100 * 37);
        assert_eq!(plan.boundary.method, BoundaryMethod::GuardedDispatch);
    }

    #[test]
    fn exact_fit_needs_no_guard() {
        let task = TaskSpec::linear(13, 1024).with_requested_size([64, 1, 1]);
        let plan = auto_planner().plan_task(task).unwrap();
        assert_eq!(plan.group_count, [16, 1, 1]);
        assert_eq!(plan.boundary.method, BoundaryMethod::ExactDispatch);
        assert!(plan.boundary.flags.is_empty());
        assert_eq!(plan.boundary.padding_invocations, 0);
        assert_eq!(plan.occupancy.boundary_efficiency, 1.0);
        assert_eq!(plan.occupancy.wave_packing, 1.0);
    }

    #[test]
    fn over_limit_size_is_clamped_and_recorded() {
        let task = TaskSpec::linear(20, 4096).with_requested_size([1024, 1, 1]);
        let plan = auto_planner().plan_task(task).unwrap();
        assert_eq!(plan.workgroup_size, [256, 1, 1]);
        assert_eq!(plan.group_count, [16, 1, 1]);
        assert!(plan.boundary.flags.contains(BoundaryFlags::SIZE_CLAMPED));
        assert_eq!(plan.boundary.requested_size, Some([1024, 1, 1]));
        assert_eq!(plan.boundary.clamped_size, Some([256, 1, 1]));
        assert!(default_hardware().is_legal_shape(plan.workgroup_size));

        let hardware = default_hardware();
        assert_eq!(hardware.clamp_shape([256, 4, 1]), [64, 4, 1]);
        assert_eq!(hardware.clamp_shape([0, 0, 0]), [1, 1, 1]);

        let strict = WorkgroupPlanner::new(default_hardware()).with_policy(PlanPolicy::strict());
        let error = strict.plan_task(task).unwrap_err();
        match error.kind {
            WorkgroupPlanErrorKind::WorkgroupSizeExceedsLimit {
                requested,
                max_size,
                max_invocations_per_group,
                ..
            } => {
                assert_eq!(requested, [1024, 1, 1]);
                assert_eq!(max_size, [256, 256, 64]);
                assert_eq!(max_invocations_per_group, 256);
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn group_count_over_dimension_limit_errors_and_table_fails() {
        let hardware = WorkgroupHardware::webgpu_default()
            .with_compute_units(4)
            .with_resident_groups_per_cu(2);
        let constrained = WorkgroupHardware {
            max_groups_per_dimension: 4,
            ..hardware
        };
        let planner = WorkgroupPlanner::new(constrained);

        let task = TaskSpec::linear(30, 10_000).with_requested_size([1, 1, 1]);
        let error = planner.plan_task(task).unwrap_err();
        match error.kind {
            WorkgroupPlanErrorKind::GroupCountExceedsDimension {
                axis,
                required_groups,
                limit,
                ..
            } => {
                assert_eq!(axis, Axis::X);
                assert_eq!(required_groups, 10_000);
                assert_eq!(limit, 4);
            }
            other => panic!("unexpected error: {other:?}"),
        }

        let auto_error = planner.plan_task(TaskSpec::linear(31, 10_000)).unwrap_err();
        assert!(matches!(
            auto_error.kind,
            WorkgroupPlanErrorKind::GroupCountExceedsDimension { .. }
        ));

        let tasks = [TaskSpec::linear(32, 16), TaskSpec::linear(33, 10_000)];
        assert!(planner.plan_table(&tasks).is_err());
    }

    #[test]
    fn auto_selection_beats_naive_large_group_occupancy() {
        let workload = Workload::linear(1024);
        let naive = auto_planner()
            .plan_task(TaskSpec::new(TaskId::new(0), workload).with_requested_size([256, 1, 1]))
            .unwrap();
        assert!((naive.occupancy.estimated_occupancy - 0.25).abs() < 1e-9);
        assert_eq!(
            naive.occupancy.bottleneck,
            OccupancyBottleneck::TooFewGroups
        );

        let auto = auto_planner()
            .plan_task(TaskSpec::new(TaskId::new(1), workload))
            .unwrap();
        println!(
            "auto plan for 1024 items: size={:?} groups={:?} occupancy={:.3} bottleneck={:?}",
            auto.workgroup_size,
            auto.group_count,
            auto.occupancy.estimated_occupancy,
            auto.occupancy.bottleneck
        );
        assert!(default_hardware().is_legal_shape(auto.workgroup_size));
        assert_eq!(auto.group_count[1], 1);
        assert_eq!(auto.group_count[2], 1);
        assert!(
            auto.group_count[0] >= 16,
            "expected at least one group per CU"
        );
        assert!(auto.occupancy.estimated_occupancy >= 0.99);
        assert!(auto.occupancy.estimated_occupancy > naive.occupancy.estimated_occupancy * 2.5);
        assert_eq!(auto.occupancy.bottleneck, OccupancyBottleneck::Balanced);
    }

    #[test]
    fn occupancy_math_matches_hand_computed_values() {
        let plan = auto_planner()
            .plan_task(TaskSpec::linear(5, 1024).with_requested_size([256, 1, 1]))
            .unwrap();
        let o = &plan.occupancy;
        assert_eq!(o.work_items, 1024);
        assert_eq!(o.launched_items, 1024);
        assert_eq!(o.wasted_items, 0);
        assert_eq!(o.group_count, 4);
        assert!((o.boundary_efficiency - 1.0).abs() < 1e-12);
        assert!((o.wave_packing - 1.0).abs() < 1e-12);
        assert!((o.cu_coverage - 0.25).abs() < 1e-12);
        assert!((o.resident_slot_fill - 0.03125).abs() < 1e-12);
        assert!((o.estimated_occupancy - 0.25).abs() < 1e-12);
        assert!((o.percent() - 25.0).abs() < 1e-9);
    }

    #[test]
    fn table_summary_counts_boundary_kinds() {
        let tasks = [
            TaskSpec::linear(0, 10).with_requested_size([64, 1, 1]),
            TaskSpec::linear(1, 1000).with_requested_size([128, 1, 1]),
            TaskSpec::linear(2, 4096).with_requested_size([2048, 1, 1]),
            TaskSpec::new(TaskId::new(3), Workload::new(0, 0, 0)),
        ];
        let table = auto_planner().plan_table(&tasks).unwrap();
        let summary = table.summary();
        assert_eq!(summary.task_count, 4);
        assert_eq!(summary.empty_tasks, 1);
        assert_eq!(summary.guarded_tasks, 2);
        assert_eq!(summary.clamped_tasks, 1);
        assert!(summary.weighted_occupancy > 0.0);
        assert!(summary.worst_occupancy <= summary.weighted_occupancy + 1e-9);
        assert!(table.get(TaskId::new(2)).is_some());
        assert!(table.get(TaskId::new(99)).is_none());
    }

    #[test]
    fn from_wgt_limits_maps_compute_fields() {
        let limits = wgt::Limits {
            max_compute_workgroup_size_x: 1024,
            max_compute_workgroup_size_y: 512,
            max_compute_workgroup_size_z: 256,
            max_compute_invocations_per_workgroup: 2048,
            max_compute_workgroups_per_dimension: 123_456,
            ..wgt::Limits::default()
        };
        let hardware = WorkgroupHardware::from_wgt_limits(&limits)
            .with_compute_units(40)
            .with_subgroup_size(64);
        assert_eq!(hardware.max_size_x, 1024);
        assert_eq!(hardware.max_size_y, 512);
        assert_eq!(hardware.max_size_z, 256);
        assert_eq!(hardware.max_invocations_per_group, 2048);
        assert_eq!(hardware.max_groups_per_dimension, 123_456);
        assert_eq!(hardware.compute_units, 40);
        assert_eq!(hardware.subgroup_size, 64);
        assert_eq!(hardware.preferred_invocations, 1024);
    }

    fn build_benchmark_tasks(count: usize) -> Vec<TaskSpec> {
        let mut tasks = Vec::with_capacity(count);
        for index in 0..count {
            let id = TaskId::new(index as u64);
            let task = match index % 8 {
                0 => TaskSpec::new(id, Workload::linear(1024)),
                1 => TaskSpec::new(id, Workload::linear(4_000_000 + (index as u64) * 7)),
                2 => TaskSpec::new(id, Workload::plane(1920 + index as u64, 1080)),
                3 => TaskSpec::new(id, Workload::new(64, 64, 16)),
                4 => TaskSpec::new(id, Workload::linear(1)),
                5 => TaskSpec::new(id, Workload::linear(10_000)),
                6 => TaskSpec::new(id, Workload::new(256, 256, 1)),
                _ => TaskSpec::new(id, Workload::linear(123_456 + index as u64)),
            };
            tasks.push(task);
        }
        tasks
    }

    #[test]
    fn ten_thousand_dispatches_plan_within_gate() {
        const DISPATCH_COUNT: usize = 10_000;
        const BUDGET: Duration = Duration::from_millis(20);
        let planner = auto_planner();
        let tasks = build_benchmark_tasks(DISPATCH_COUNT);

        let table = planner.plan_table(&tasks).unwrap();
        assert_eq!(table.len(), DISPATCH_COUNT);
        for plan in table.plans() {
            assert!(default_hardware().is_legal_shape(plan.workgroup_size));
            for axis in Axis::all() {
                let index = axis.index();
                let expected = plan
                    .task
                    .workload
                    .axis(axis)
                    .div_ceil(plan.workgroup_size[index] as u64);
                assert_eq!(plan.group_count[index] as u64, expected);
            }
        }

        for _ in 0..20 {
            black_box(planner.plan_table(&tasks).unwrap());
        }
        let mut samples = Vec::with_capacity(30);
        for _ in 0..30 {
            let start = Instant::now();
            let table = planner.plan_table(&tasks).unwrap();
            black_box(&table);
            samples.push(start.elapsed());
        }
        samples.sort();
        let best = samples[0];
        let median = samples[15];
        println!("plan {DISPATCH_COUNT} dispatches: best={best:?} median={median:?} budget=20ms");

        if cfg!(debug_assertions) {
            assert!(
                best < Duration::from_secs(2),
                "debug planning of {DISPATCH_COUNT} dispatches took {best:?} (release bench \
                 enforces the 20 ms gate)"
            );
        } else {
            assert!(
                best <= BUDGET,
                "planning {DISPATCH_COUNT} dispatches took {best:?}, exceeding 20ms"
            );
            assert!(
                median <= BUDGET,
                "median planning of {DISPATCH_COUNT} dispatches took {median:?}, exceeding 20ms"
            );
        }
    }
}
