use alloc::{sync::Arc, vec::Vec};
use core::{fmt, ops::Range};

use super::Mutex;
use wgpu_sync::atomic::{AtomicU64, Ordering};

/// Default maximum number of concurrently tracked mapped view records per buffer.
pub const DEFAULT_MAX_VIEW_RECORDS: usize = 4_096;

/// Default hard capacity of a render-layer buffer mapping state table.
pub const DEFAULT_BUFFER_MAP_TABLE_CAPACITY: usize = 4_096;

/// CPU access requested for a mapped range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferMapAccess {
    /// The range is mapped for shared read access.
    Read,
    /// The range is mapped for exclusive write access.
    Write,
}

impl From<crate::MapMode> for BufferMapAccess {
    fn from(mode: crate::MapMode) -> Self {
        match mode {
            crate::MapMode::Read => Self::Read,
            crate::MapMode::Write => Self::Write,
        }
    }
}

/// Stable lifecycle phase of one buffer mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferMapPhase {
    /// No mapping is active or pending.
    Unmapped,
    /// A mapping request has been accepted and is being resolved.
    Mapping,
    /// The mapping is active and mapped ranges may be acquired.
    Mapped,
}

/// Four-way state classification used by render layers.
///
/// `DuplicateMapping` is the deterministic classification of a second mapping
/// request while the first request is still pending or active. It does not
/// replace the underlying [`BufferMapPhase`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferMapState {
    /// The buffer is not mapped.
    Unmapped,
    /// A mapping request is in progress.
    Mapping,
    /// A mapping is active.
    Mapped,
    /// A duplicate mapping request was rejected.
    DuplicateMapping,
}

impl From<BufferMapPhase> for BufferMapState {
    fn from(phase: BufferMapPhase) -> Self {
        match phase {
            BufferMapPhase::Unmapped => Self::Unmapped,
            BufferMapPhase::Mapping => Self::Mapping,
            BufferMapPhase::Mapped => Self::Mapped,
        }
    }
}

/// Limits that bound the memory owned by one validator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferMapLimits {
    /// Maximum number of outstanding view records in the fixed record table.
    pub max_view_records: usize,
}

impl Default for BufferMapLimits {
    fn default() -> Self {
        Self {
            max_view_records: DEFAULT_MAX_VIEW_RECORDS,
        }
    }
}

/// A validated mapping request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferMapTicket {
    generation: u64,
    access: BufferMapAccess,
    start: u64,
    end: u64,
}

impl BufferMapTicket {
    /// Monotonic generation that identifies this mapping attempt.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Access mode requested by this mapping.
    pub fn access(&self) -> BufferMapAccess {
        self.access
    }

    /// The validated mapped range.
    pub fn range(&self) -> Range<u64> {
        self.start..self.end
    }
}

/// Token identifying one outstanding mapped view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferMapViewToken {
    id: u64,
    generation: u64,
}

impl BufferMapViewToken {
    /// Stable record identifier within the validator.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Mapping generation that owns this view.
    pub fn generation(&self) -> u64 {
        self.generation
    }
}

/// RAII handle that releases a view record when dropped.
#[derive(Debug)]
pub struct BufferMapViewLease {
    validator: Arc<BufferMapStateValidator>,
    token: BufferMapViewToken,
}

impl BufferMapViewLease {
    /// Returns the token used to identify this view.
    pub fn token(&self) -> BufferMapViewToken {
        self.token
    }

    /// Registers a view and owns the validator until the lease is dropped.
    pub fn acquire(
        validator: Arc<BufferMapStateValidator>,
        access: BufferMapAccess,
        offset: u64,
        length: u64,
    ) -> Result<Self, BufferMapStateError> {
        let token = validator.register_view(access, offset, length)?;
        Ok(Self { validator, token })
    }
}

impl Drop for BufferMapViewLease {
    fn drop(&mut self) {
        self.validator.release_view(self.token);
    }
}

/// Result of releasing a mapping generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferMapReleaseReport {
    /// Generation after the release.
    pub generation: u64,
    /// Number of outstanding view records invalidated by the release.
    pub invalidated_views: usize,
}

/// Point-in-time validator state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferMapStateSnapshot {
    /// Current lifecycle phase.
    pub phase: BufferMapPhase,
    /// Current mapping generation.
    pub generation: u64,
    /// Buffer size used for bounds checks.
    pub buffer_size: u64,
    /// Active or pending mapped range, if any.
    pub mapped_range: Option<Range<u64>>,
    /// Active or pending access mode, if any.
    pub access: Option<BufferMapAccess>,
    /// Number of outstanding view records.
    pub view_count: usize,
}

/// Snapshot of rejection and lifecycle counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferMapMetricsSnapshot {
    /// Number of accepted mapping requests.
    pub map_starts: u64,
    /// Number of mappings that reached the active phase.
    pub map_completions: u64,
    /// Number of mapping requests aborted after acceptance.
    pub map_aborts: u64,
    /// Number of duplicate mapping requests rejected.
    pub duplicate_map_rejections: u64,
    /// Number of ranges rejected for being out of bounds.
    pub range_rejections: u64,
    /// Number of accesses rejected because the buffer was not mapped.
    pub state_rejections: u64,
    /// Number of accesses rejected because the mode did not match.
    pub mode_rejections: u64,
    /// Number of overlapping mutable view conflicts rejected.
    pub conflict_rejections: u64,
    /// Number of requests rejected because a fixed table was full.
    pub capacity_rejections: u64,
    /// Number of stale generation tokens rejected.
    pub stale_generation_rejections: u64,
    /// Number of operations referring to an unknown table key.
    pub unknown_key_rejections: u64,
    /// Number of mapping releases performed.
    pub releases: u64,
}

/// Lock-free observable counters for a validator or state table.
#[derive(Debug, Default)]
pub struct BufferMapValidationMetrics {
    map_starts: AtomicU64,
    map_completions: AtomicU64,
    map_aborts: AtomicU64,
    duplicate_map_rejections: AtomicU64,
    range_rejections: AtomicU64,
    state_rejections: AtomicU64,
    mode_rejections: AtomicU64,
    conflict_rejections: AtomicU64,
    capacity_rejections: AtomicU64,
    stale_generation_rejections: AtomicU64,
    unknown_key_rejections: AtomicU64,
    releases: AtomicU64,
}

impl BufferMapValidationMetrics {
    /// Returns a consistent-enough snapshot for diagnostics and monitoring.
    pub fn snapshot(&self) -> BufferMapMetricsSnapshot {
        let load = |value: &AtomicU64| value.load(Ordering::Relaxed);
        BufferMapMetricsSnapshot {
            map_starts: load(&self.map_starts),
            map_completions: load(&self.map_completions),
            map_aborts: load(&self.map_aborts),
            duplicate_map_rejections: load(&self.duplicate_map_rejections),
            range_rejections: load(&self.range_rejections),
            state_rejections: load(&self.state_rejections),
            mode_rejections: load(&self.mode_rejections),
            conflict_rejections: load(&self.conflict_rejections),
            capacity_rejections: load(&self.capacity_rejections),
            stale_generation_rejections: load(&self.stale_generation_rejections),
            unknown_key_rejections: load(&self.unknown_key_rejections),
            releases: load(&self.releases),
        }
    }

    fn increment(&self, value: &AtomicU64) {
        value.fetch_add(1, Ordering::Relaxed);
    }
}

/// Errors returned by the mapping state validation component.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BufferMapStateError {
    /// The requested range is outside the buffer or overflows.
    OutOfBounds {
        /// Requested range start.
        offset: u64,
        /// Requested range length.
        length: u64,
        /// Buffer size in bytes.
        buffer_size: u64,
    },
    /// A mapping request was made while another mapping was pending or active.
    DuplicateMapping {
        /// Phase observed when the duplicate request arrived.
        current: BufferMapPhase,
        /// Generation of the existing mapping.
        generation: u64,
    },
    /// A view was requested while the mapping was still resolving.
    MappingInProgress {
        /// Generation of the pending mapping.
        generation: u64,
    },
    /// No mapping is active.
    NotMapped,
    /// The requested access mode differs from the active mapping mode.
    ModeMismatch {
        /// Mode required by the active mapping.
        expected: BufferMapAccess,
        /// Mode requested by the caller.
        requested: BufferMapAccess,
    },
    /// The requested view is not contained in the mapped range.
    RangeOutsideMapping {
        /// Requested view range.
        requested: Range<u64>,
        /// Active mapped range.
        mapped: Range<u64>,
    },
    /// The requested view aliases an incompatible outstanding view.
    ViewConflict {
        /// Requested view range.
        requested: Range<u64>,
        /// Existing conflicting view range.
        existing: Range<u64>,
        /// Access mode of the existing view.
        existing_access: BufferMapAccess,
    },
    /// The per-buffer view record table reached its fixed limit.
    ViewTableFull {
        /// Configured maximum number of view records.
        capacity: usize,
    },
    /// A ticket or token belongs to an older mapping generation.
    StaleGeneration {
        /// Generation carried by the stale token.
        expected: u64,
        /// Current generation.
        current: u64,
    },
    /// The shared buffer state table reached its fixed capacity.
    StateTableFull {
        /// Configured table capacity.
        capacity: usize,
    },
    /// No validator is registered for the supplied buffer key.
    UnknownBuffer {
        /// Render-layer buffer key.
        key: u64,
    },
    /// A capacity or limit was configured as zero.
    InvalidCapacity {
        /// Invalid configured capacity.
        capacity: usize,
    },
}

impl BufferMapStateError {
    /// The four-way classification associated with this rejection.
    pub fn state_classification(&self) -> BufferMapState {
        match self {
            Self::DuplicateMapping { .. } => BufferMapState::DuplicateMapping,
            Self::MappingInProgress { .. } => BufferMapState::Mapping,
            Self::NotMapped | Self::OutOfBounds { .. } => BufferMapState::Unmapped,
            Self::ModeMismatch { .. }
            | Self::RangeOutsideMapping { .. }
            | Self::ViewConflict { .. }
            | Self::ViewTableFull { .. }
            | Self::StaleGeneration { .. }
            | Self::StateTableFull { .. }
            | Self::UnknownBuffer { .. }
            | Self::InvalidCapacity { .. } => BufferMapState::Mapped,
        }
    }

    fn out_of_bounds(offset: u64, length: u64, buffer_size: u64) -> Self {
        Self::OutOfBounds {
            offset,
            length,
            buffer_size,
        }
    }
}

impl fmt::Display for BufferMapStateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfBounds {
                offset,
                length,
                buffer_size,
            } => write!(
                f,
                "buffer map range {offset}..{} is outside buffer of size {buffer_size}",
                offset.saturating_add(*length)
            ),
            Self::DuplicateMapping { current, generation } => write!(
                f,
                "duplicate buffer mapping rejected while {current:?} mapping generation {generation}"
            ),
            Self::MappingInProgress { generation } => {
                write!(f, "buffer mapping generation {generation} is still in progress")
            }
            Self::NotMapped => write!(f, "buffer is not mapped"),
            Self::ModeMismatch { expected, requested } => write!(
                f,
                "buffer mapping mode {expected:?} does not allow requested {requested:?} access"
            ),
            Self::RangeOutsideMapping { requested, mapped } => write!(
                f,
                "requested range {requested:?} is outside mapped range {mapped:?}"
            ),
            Self::ViewConflict {
                requested,
                existing,
                existing_access,
            } => write!(
                f,
                "requested view {requested:?} conflicts with {existing_access:?} view {existing:?}"
            ),
            Self::ViewTableFull { capacity } => {
                write!(f, "buffer view table is full at capacity {capacity}")
            }
            Self::StaleGeneration { expected, current } => write!(
                f,
                "stale mapping generation {expected} does not match current generation {current}"
            ),
            Self::StateTableFull { capacity } => {
                write!(f, "buffer mapping state table is full at capacity {capacity}")
            }
            Self::UnknownBuffer { key } => write!(f, "unknown buffer mapping state key {key}"),
            Self::InvalidCapacity { capacity } => {
                write!(f, "buffer mapping table capacity must be nonzero, got {capacity}")
            }
        }
    }
}

impl core::error::Error for BufferMapStateError {}

#[derive(Debug, Clone)]
struct ViewRecord {
    id: u64,
    range: Range<u64>,
    access: BufferMapAccess,
}

#[derive(Debug)]
struct ValidatorInner {
    phase: BufferMapPhase,
    generation: u64,
    buffer_size: u64,
    mapped_range: Option<Range<u64>>,
    access: Option<BufferMapAccess>,
    views: Vec<ViewRecord>,
    max_view_records: usize,
    next_view_id: u64,
}

/// Thread-safe state machine and bounded view table for one buffer.
///
/// The validator only tracks logical mapping state and ranges. It never exposes
/// GPU or host pointers, so invalid state cannot cause this component to read
/// or write outside a range. Render layers should continue to use wgpu's mapped
/// handles for actual memory access and should check the returned tokens before
/// using cached pointers after a release or remap.
#[derive(Debug)]
pub struct BufferMapStateValidator {
    inner: Mutex<ValidatorInner>,
    metrics: BufferMapValidationMetrics,
}

#[inline]
fn validate_span(
    buffer_size: u64,
    start: u64,
    end: u64,
) -> Result<Range<u64>, BufferMapStateError> {
    if end < start || end > buffer_size {
        Err(BufferMapStateError::out_of_bounds(
            start,
            end.wrapping_sub(start),
            buffer_size,
        ))
    } else {
        Ok(start..end)
    }
}

#[inline(always)]
fn ranges_overlap(left: &Range<u64>, right: &Range<u64>) -> bool {
    left.start < right.end && right.start < left.end
}

#[inline]
fn ranges_contain(outer: &Range<u64>, inner: &Range<u64>) -> bool {
    outer.start <= inner.start && inner.end <= outer.end
}

#[inline]
fn views_may_share(existing: BufferMapAccess, requested: BufferMapAccess) -> bool {
    matches!(
        (existing, requested),
        (BufferMapAccess::Read, BufferMapAccess::Read)
    )
}

impl BufferMapStateValidator {
    /// Creates a validator for a buffer of `buffer_size` with default limits.
    pub fn new(buffer_size: u64) -> Arc<Self> {
        Arc::new(Self::new_owned(buffer_size))
    }

    /// Creates an owned validator for a buffer of `buffer_size` with default limits.
    pub fn new_owned(buffer_size: u64) -> Self {
        Self::with_limits_owned(buffer_size, BufferMapLimits::default())
    }

    /// Creates a validator with an explicit hard view-record limit.
    pub fn with_limits(buffer_size: u64, limits: BufferMapLimits) -> Arc<Self> {
        Arc::new(Self::with_limits_owned(buffer_size, limits))
    }

    /// Creates an owned validator with an explicit hard view-record limit.
    pub fn with_limits_owned(buffer_size: u64, limits: BufferMapLimits) -> Self {
        Self {
            inner: Mutex::new(ValidatorInner {
                phase: BufferMapPhase::Unmapped,
                generation: 0,
                buffer_size,
                mapped_range: None,
                access: None,
                views: Vec::new(),
                max_view_records: limits.max_view_records.max(1),
                next_view_id: 0,
            }),
            metrics: BufferMapValidationMetrics::default(),
        }
    }

    /// Creates a validator already in the mapped state, such as for a buffer
    /// created with `mapped_at_creation`.
    ///
    /// An invalid initial range is rejected into the metrics and leaves the
    /// validator unmapped instead of panicking.
    pub fn new_mapped(
        buffer_size: u64,
        mapped_range: Range<u64>,
        access: BufferMapAccess,
        limits: BufferMapLimits,
    ) -> Arc<Self> {
        let validator = Self::with_limits(buffer_size, limits);
        let start = mapped_range.start;
        let end = mapped_range.end;
        match validate_span(buffer_size, start, end) {
            Ok(range) => {
                let mut inner = validator.inner.lock();
                inner.phase = BufferMapPhase::Mapped;
                inner.generation = 1;
                inner.mapped_range = Some(range);
                inner.access = Some(access);
                validator.metrics.increment(&validator.metrics.map_starts);
                validator
                    .metrics
                    .increment(&validator.metrics.map_completions);
            }
            Err(_) => validator
                .metrics
                .increment(&validator.metrics.range_rejections),
        }
        validator
    }

    /// Returns the current lifecycle phase.
    pub fn phase(&self) -> BufferMapPhase {
        self.inner.lock().phase
    }

    /// Returns the current three-state classification.
    pub fn state(&self) -> BufferMapState {
        self.phase().into()
    }

    /// Returns the current mapping generation.
    pub fn generation(&self) -> u64 {
        self.inner.lock().generation
    }

    /// Returns the number of outstanding view records.
    pub fn view_count(&self) -> usize {
        self.inner.lock().views.len()
    }

    /// Returns the observable counters.
    pub fn metrics(&self) -> &BufferMapValidationMetrics {
        &self.metrics
    }

    /// Returns a point-in-time snapshot of the validator.
    pub fn snapshot(&self) -> BufferMapStateSnapshot {
        let inner = self.inner.lock();
        BufferMapStateSnapshot {
            phase: inner.phase,
            generation: inner.generation,
            buffer_size: inner.buffer_size,
            mapped_range: inner.mapped_range.clone(),
            access: inner.access,
            view_count: inner.views.len(),
        }
    }

    /// Accepts a mapping request and transitions from unmapped to mapping.
    #[inline]
    pub fn begin_map(
        &self,
        access: BufferMapAccess,
        range: Range<u64>,
    ) -> Result<BufferMapTicket, BufferMapStateError> {
        let mut inner = self.inner.lock();
        let range = match validate_span(inner.buffer_size, range.start, range.end) {
            Ok(range) => range,
            Err(error) => {
                self.metrics.increment(&self.metrics.range_rejections);
                return Err(error);
            }
        };

        match inner.phase {
            BufferMapPhase::Unmapped => {
                inner.generation = inner.generation.saturating_add(1);
                let generation = inner.generation;
                inner.phase = BufferMapPhase::Mapping;
                let ticket = BufferMapTicket {
                    generation,
                    access,
                    start: range.start,
                    end: range.end,
                };
                inner.mapped_range = Some(range);
                inner.access = Some(access);
                inner.views.clear();
                self.metrics.increment(&self.metrics.map_starts);
                Ok(ticket)
            }
            BufferMapPhase::Mapping => {
                self.metrics
                    .increment(&self.metrics.duplicate_map_rejections);
                Err(BufferMapStateError::DuplicateMapping {
                    current: BufferMapPhase::Mapping,
                    generation: inner.generation,
                })
            }
            BufferMapPhase::Mapped => {
                self.metrics
                    .increment(&self.metrics.duplicate_map_rejections);
                Err(BufferMapStateError::DuplicateMapping {
                    current: BufferMapPhase::Mapped,
                    generation: inner.generation,
                })
            }
        }
    }

    /// Marks an accepted mapping as active after the backend mapping completes.
    #[inline]
    pub fn complete_map(&self, ticket: BufferMapTicket) -> Result<(), BufferMapStateError> {
        let mut inner = self.inner.lock();
        if inner.phase != BufferMapPhase::Mapping || inner.generation != ticket.generation {
            self.metrics
                .increment(&self.metrics.stale_generation_rejections);
            return Err(BufferMapStateError::StaleGeneration {
                expected: ticket.generation,
                current: inner.generation,
            });
        }
        inner.phase = BufferMapPhase::Mapped;
        self.metrics.increment(&self.metrics.map_completions);
        Ok(())
    }

    /// Returns an accepted mapping to the unmapped state after a failed attempt.
    pub fn abort_map(&self, ticket: BufferMapTicket) -> Result<(), BufferMapStateError> {
        let mut inner = self.inner.lock();
        if inner.phase != BufferMapPhase::Mapping || inner.generation != ticket.generation {
            self.metrics
                .increment(&self.metrics.stale_generation_rejections);
            return Err(BufferMapStateError::StaleGeneration {
                expected: ticket.generation,
                current: inner.generation,
            });
        }
        inner.phase = BufferMapPhase::Unmapped;
        inner.mapped_range = None;
        inner.access = None;
        inner.views.clear();
        self.metrics.increment(&self.metrics.map_aborts);
        Ok(())
    }

    /// Releases the current generation and invalidates all outstanding views.
    #[inline]
    pub fn release_mapping(&self) -> BufferMapReleaseReport {
        let mut inner = self.inner.lock();
        let invalidated_views = inner.views.len();
        inner.phase = BufferMapPhase::Unmapped;
        inner.generation = inner.generation.saturating_add(1);
        inner.mapped_range = None;
        inner.access = None;
        inner.views.clear();
        self.metrics.increment(&self.metrics.releases);
        BufferMapReleaseReport {
            generation: inner.generation,
            invalidated_views,
        }
    }

    /// Validates and records one mapped view.
    #[inline(always)]
    pub fn register_view(
        &self,
        access: BufferMapAccess,
        offset: u64,
        length: u64,
    ) -> Result<BufferMapViewToken, BufferMapStateError> {
        let mut inner = self.inner.lock();
        let Some(end) = offset.checked_add(length) else {
            self.metrics.increment(&self.metrics.range_rejections);
            return Err(BufferMapStateError::out_of_bounds(
                offset,
                length,
                inner.buffer_size,
            ));
        };
        if end > inner.buffer_size {
            self.metrics.increment(&self.metrics.range_rejections);
            return Err(BufferMapStateError::out_of_bounds(
                offset,
                length,
                inner.buffer_size,
            ));
        }
        let requested = offset..end;

        match inner.phase {
            BufferMapPhase::Unmapped => {
                self.metrics.increment(&self.metrics.state_rejections);
                return Err(BufferMapStateError::NotMapped);
            }
            BufferMapPhase::Mapping => {
                self.metrics.increment(&self.metrics.state_rejections);
                return Err(BufferMapStateError::MappingInProgress {
                    generation: inner.generation,
                });
            }
            BufferMapPhase::Mapped => {}
        }

        let mapped = inner
            .mapped_range
            .as_ref()
            .expect("mapped phase must have a range");
        let expected_access = inner.access.expect("mapped phase must have an access mode");

        if expected_access != access {
            self.metrics.increment(&self.metrics.mode_rejections);
            return Err(BufferMapStateError::ModeMismatch {
                expected: expected_access,
                requested: access,
            });
        }

        if !ranges_contain(mapped, &requested) {
            self.metrics.increment(&self.metrics.range_rejections);
            return Err(BufferMapStateError::RangeOutsideMapping {
                requested,
                mapped: mapped.clone(),
            });
        }

        if inner.views.len() >= inner.max_view_records {
            self.metrics.increment(&self.metrics.capacity_rejections);
            return Err(BufferMapStateError::ViewTableFull {
                capacity: inner.max_view_records,
            });
        }

        for existing in &inner.views {
            if ranges_overlap(&existing.range, &requested)
                && !views_may_share(existing.access, access)
            {
                self.metrics.increment(&self.metrics.conflict_rejections);
                return Err(BufferMapStateError::ViewConflict {
                    requested,
                    existing: existing.range.clone(),
                    existing_access: existing.access,
                });
            }
        }

        inner.next_view_id = inner.next_view_id.saturating_add(1);
        let id = inner.next_view_id;
        let generation = inner.generation;
        let token = BufferMapViewToken { id, generation };
        inner.views.push(ViewRecord {
            id,
            range: requested,
            access,
        });
        Ok(token)
    }

    /// Removes a view record. Tokens from a released generation are harmless.
    #[inline(always)]
    pub fn release_view(&self, token: BufferMapViewToken) {
        let mut inner = self.inner.lock();
        if let Some(position) = inner.views.iter().position(|record| record.id == token.id) {
            inner.views.swap_remove(position);
        }
    }
}

#[derive(Debug)]
struct TableEntry {
    key: u64,
    validator: Arc<BufferMapStateValidator>,
}

/// Fixed-capacity registry of per-buffer mapping state validators.
///
/// The backing table is allocated with exactly `capacity` entries and never
/// grows. Registration of a new key after the table is full returns
/// [`BufferMapStateError::StateTableFull`].
#[derive(Debug)]
pub struct BufferMapStateTable {
    capacity: usize,
    entries: Mutex<Vec<TableEntry>>,
    metrics: BufferMapValidationMetrics,
}

impl BufferMapStateTable {
    /// Creates a table with a hard maximum of `capacity` buffer entries.
    pub fn with_capacity(capacity: usize) -> Result<Self, BufferMapStateError> {
        if capacity == 0 {
            return Err(BufferMapStateError::InvalidCapacity { capacity });
        }
        Ok(Self {
            capacity,
            entries: Mutex::new(Vec::with_capacity(capacity)),
            metrics: BufferMapValidationMetrics::default(),
        })
    }

    /// Creates a table using [`DEFAULT_BUFFER_MAP_TABLE_CAPACITY`].
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_BUFFER_MAP_TABLE_CAPACITY)
            .expect("default table capacity is nonzero")
    }

    /// Returns the hard table capacity.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the number of registered buffer validators.
    pub fn len(&self) -> usize {
        self.entries.lock().len()
    }

    /// Returns whether no buffer validators are registered.
    pub fn is_empty(&self) -> bool {
        self.entries.lock().is_empty()
    }

    /// Returns the table counters.
    pub fn metrics(&self) -> &BufferMapValidationMetrics {
        &self.metrics
    }

    /// Registers `key` or returns the existing validator for that key.
    pub fn register(
        &self,
        key: u64,
        buffer_size: u64,
    ) -> Result<Arc<BufferMapStateValidator>, BufferMapStateError> {
        let mut entries = self.entries.lock();
        if let Some(entry) = entries.iter().find(|entry| entry.key == key) {
            return Ok(entry.validator.clone());
        }
        if entries.len() >= self.capacity {
            self.metrics.increment(&self.metrics.capacity_rejections);
            return Err(BufferMapStateError::StateTableFull {
                capacity: self.capacity,
            });
        }
        let validator = BufferMapStateValidator::new(buffer_size);
        entries.push(TableEntry {
            key,
            validator: validator.clone(),
        });
        Ok(validator)
    }

    /// Looks up a registered validator without creating state for a forged key.
    pub fn get(&self, key: u64) -> Option<Arc<BufferMapStateValidator>> {
        self.entries
            .lock()
            .iter()
            .find(|entry| entry.key == key)
            .map(|entry| entry.validator.clone())
    }

    /// Removes and returns the validator for `key`.
    pub fn unregister(&self, key: u64) -> Option<Arc<BufferMapStateValidator>> {
        let mut entries = self.entries.lock();
        let position = entries.iter().position(|entry| entry.key == key)?;
        Some(entries.swap_remove(position).validator)
    }

    /// Begins a mapping for a registered key.
    pub fn begin_map(
        &self,
        key: u64,
        access: BufferMapAccess,
        range: Range<u64>,
    ) -> Result<BufferMapTicket, BufferMapStateError> {
        let validator = self.require(key)?;
        validator.begin_map(access, range)
    }

    /// Completes a mapping for a registered key.
    pub fn complete_map(
        &self,
        key: u64,
        ticket: BufferMapTicket,
    ) -> Result<(), BufferMapStateError> {
        let validator = self.require(key)?;
        validator.complete_map(ticket)
    }

    /// Releases a mapping for a registered key.
    pub fn release_mapping(&self, key: u64) -> Result<BufferMapReleaseReport, BufferMapStateError> {
        let validator = self.require(key)?;
        Ok(validator.release_mapping())
    }

    /// Acquires an RAII view lease for a registered key.
    pub fn acquire_view(
        &self,
        key: u64,
        access: BufferMapAccess,
        offset: u64,
        length: u64,
    ) -> Result<BufferMapViewLease, BufferMapStateError> {
        let validator = self.require(key)?;
        BufferMapViewLease::acquire(validator, access, offset, length)
    }

    fn require(&self, key: u64) -> Result<Arc<BufferMapStateValidator>, BufferMapStateError> {
        self.get(key).ok_or_else(|| {
            self.metrics.increment(&self.metrics.unknown_key_rejections);
            BufferMapStateError::UnknownBuffer { key }
        })
    }
}

impl Default for BufferMapStateTable {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::sync::Barrier;
    use std::thread;

    fn mapped_read(size: u64) -> Arc<BufferMapStateValidator> {
        let validator = BufferMapStateValidator::new(size);
        let ticket = validator.begin_map(BufferMapAccess::Read, 0..size).unwrap();
        validator.complete_map(ticket).unwrap();
        validator
    }

    #[test]
    fn four_states_and_duplicate_mapping_are_classified_correctly() {
        let validator = BufferMapStateValidator::new(64);
        assert_eq!(validator.state(), BufferMapState::Unmapped);

        let ticket = validator.begin_map(BufferMapAccess::Read, 0..64).unwrap();
        assert_eq!(validator.phase(), BufferMapPhase::Mapping);
        assert_eq!(validator.state(), BufferMapState::Mapping);

        let duplicate_pending = validator
            .begin_map(BufferMapAccess::Read, 0..64)
            .unwrap_err();
        assert_eq!(
            duplicate_pending.state_classification(),
            BufferMapState::DuplicateMapping
        );
        assert!(matches!(
            duplicate_pending,
            BufferMapStateError::DuplicateMapping {
                current: BufferMapPhase::Mapping,
                ..
            }
        ));

        validator.complete_map(ticket).unwrap();
        assert_eq!(validator.state(), BufferMapState::Mapped);

        let duplicate_active = validator
            .begin_map(BufferMapAccess::Write, 0..64)
            .unwrap_err();
        assert_eq!(
            duplicate_active.state_classification(),
            BufferMapState::DuplicateMapping
        );
        assert!(matches!(
            duplicate_active,
            BufferMapStateError::DuplicateMapping {
                current: BufferMapPhase::Mapped,
                ..
            }
        ));
        assert_eq!(validator.phase(), BufferMapPhase::Mapped);
        assert_eq!(validator.metrics().snapshot().duplicate_map_rejections, 2);
    }

    #[test]
    fn out_of_bounds_and_overflow_ranges_are_rejected_without_access() {
        let validator = BufferMapStateValidator::new(64);

        assert!(matches!(
            validator.begin_map(BufferMapAccess::Read, 0..65),
            Err(BufferMapStateError::OutOfBounds { .. })
        ));
        assert!(matches!(
            validator.begin_map(BufferMapAccess::Read, 64..65),
            Err(BufferMapStateError::OutOfBounds { .. })
        ));
        assert!(matches!(
            validator.begin_map(BufferMapAccess::Read, Range { start: 10, end: 5 }),
            Err(BufferMapStateError::OutOfBounds { .. })
        ));

        let ticket = validator.begin_map(BufferMapAccess::Read, 0..32).unwrap();
        validator.complete_map(ticket).unwrap();
        assert!(validator
            .register_view(BufferMapAccess::Read, 0, 32)
            .is_ok());

        assert!(matches!(
            validator.register_view(BufferMapAccess::Read, 32, 1),
            Err(BufferMapStateError::RangeOutsideMapping { .. })
        ));
        assert!(matches!(
            validator.register_view(BufferMapAccess::Read, u64::MAX, 1),
            Err(BufferMapStateError::OutOfBounds { .. })
        ));
        assert!(matches!(
            validator.register_view(BufferMapAccess::Read, 60, 5),
            Err(BufferMapStateError::OutOfBounds { .. })
        ));
        assert_eq!(validator.metrics().snapshot().range_rejections, 6);
    }

    #[test]
    fn modes_containment_and_aliasing_rules_match_rust_borrows() {
        let read = mapped_read(64);
        let first = read.register_view(BufferMapAccess::Read, 0, 32).unwrap();
        let second = read.register_view(BufferMapAccess::Read, 16, 32).unwrap();
        assert!(read.register_view(BufferMapAccess::Write, 0, 4).is_err());
        read.release_view(first);
        read.release_view(second);

        let write = mapped_read(64);
        write.release_mapping();
        let ticket = write.begin_map(BufferMapAccess::Write, 0..64).unwrap();
        write.complete_map(ticket).unwrap();

        let left = write.register_view(BufferMapAccess::Write, 0, 32).unwrap();
        assert!(matches!(
            write.register_view(BufferMapAccess::Read, 16, 16),
            Err(BufferMapStateError::ModeMismatch { .. })
        ));
        assert!(matches!(
            write.register_view(BufferMapAccess::Write, 24, 16),
            Err(BufferMapStateError::ViewConflict { .. })
        ));
        let adjacent = write.register_view(BufferMapAccess::Write, 32, 32).unwrap();
        write.release_view(left);
        write.release_view(adjacent);
    }

    #[test]
    fn early_release_invalidates_stale_tokens_and_remapping_works() {
        let validator = mapped_read(16);
        let view = validator
            .register_view(BufferMapAccess::Read, 0, 16)
            .unwrap();
        let report = validator.release_mapping();

        assert_eq!(report.invalidated_views, 1);
        assert_eq!(validator.view_count(), 0);
        validator.release_view(view);
        assert!(matches!(
            validator.register_view(BufferMapAccess::Read, 0, 16),
            Err(BufferMapStateError::NotMapped)
        ));

        let pending = validator.begin_map(BufferMapAccess::Read, 0..16).unwrap();
        validator.release_mapping();
        assert!(matches!(
            validator.complete_map(pending),
            Err(BufferMapStateError::StaleGeneration { .. })
        ));

        let next = validator.begin_map(BufferMapAccess::Write, 0..16).unwrap();
        validator.complete_map(next).unwrap();
        assert_eq!(validator.phase(), BufferMapPhase::Mapped);
        assert_eq!(
            validator.metrics().snapshot().stale_generation_rejections,
            1
        );
    }

    #[test]
    fn view_table_has_hard_limit() {
        let validator = BufferMapStateValidator::with_limits(
            8,
            BufferMapLimits {
                max_view_records: 2,
            },
        );
        let ticket = validator.begin_map(BufferMapAccess::Read, 0..8).unwrap();
        validator.complete_map(ticket).unwrap();

        let first = validator
            .register_view(BufferMapAccess::Read, 0, 1)
            .unwrap();
        let second = validator
            .register_view(BufferMapAccess::Read, 1, 1)
            .unwrap();
        assert!(matches!(
            validator.register_view(BufferMapAccess::Read, 2, 1),
            Err(BufferMapStateError::ViewTableFull { capacity: 2 })
        ));
        validator.release_view(first);
        let replacement = validator
            .register_view(BufferMapAccess::Read, 2, 1)
            .unwrap();
        validator.release_view(second);
        validator.release_view(replacement);
    }

    #[test]
    fn state_table_has_hard_capacity_and_rejects_forged_keys() {
        let table = BufferMapStateTable::with_capacity(2).unwrap();
        let first = table.register(1, 64).unwrap();
        let second = table.register(2, 64).unwrap();
        assert_eq!(table.len(), 2);

        assert!(matches!(
            table.register(3, 64),
            Err(BufferMapStateError::StateTableFull { capacity: 2 })
        ));
        assert!(Arc::ptr_eq(&table.register(1, 128).unwrap(), &first));

        assert!(matches!(
            table.begin_map(99, BufferMapAccess::Read, 0..1),
            Err(BufferMapStateError::UnknownBuffer { key: 99 })
        ));
        assert!(table.get(99).is_none());

        let removed = table.unregister(2).unwrap();
        assert!(Arc::ptr_eq(&removed, &second));
        let third = table.register(3, 64).unwrap();
        assert_eq!(table.len(), 2);
        assert!(table.get(3).is_some());
        assert!(third.generation() == 0);

        assert!(BufferMapStateTable::with_capacity(0).is_err());
        assert_eq!(table.metrics().snapshot().capacity_rejections, 1);
        assert_eq!(table.metrics().snapshot().unknown_key_rejections, 1);
    }

    #[test]
    fn concurrent_map_burst_has_exactly_one_winner_per_round() {
        const THREADS: usize = 32;
        const ROUNDS: usize = 64;

        for _ in 0..ROUNDS {
            let validator = Arc::new(BufferMapStateValidator::new(1024));
            let start = Arc::new(Barrier::new(THREADS));
            let attempt_done = Arc::new(Barrier::new(THREADS));
            let winners = Arc::new(AtomicUsize::new(0));

            let mut handles = Vec::new();
            for _ in 0..THREADS {
                let validator = Arc::clone(&validator);
                let start = Arc::clone(&start);
                let attempt_done = Arc::clone(&attempt_done);
                let winners = Arc::clone(&winners);
                handles.push(thread::spawn(move || {
                    start.wait();
                    let ticket = validator.begin_map(BufferMapAccess::Read, 0..1024).ok();
                    if ticket.is_some() {
                        winners.fetch_add(1, SeqCst);
                    }
                    attempt_done.wait();
                    if let Some(ticket) = ticket {
                        validator.complete_map(ticket).unwrap();
                        validator.release_mapping();
                    }
                }));
            }
            for handle in handles {
                handle.join().unwrap();
            }

            assert_eq!(winners.load(SeqCst), 1);
            assert_eq!(validator.phase(), BufferMapPhase::Unmapped);
            assert_eq!(validator.view_count(), 0);
        }
    }

    #[test]
    fn concurrent_read_views_and_table_registration_have_no_race() {
        let validator = mapped_read(1024);
        let barrier = Arc::new(Barrier::new(32));
        let mut handles = Vec::new();
        for _ in 0..32 {
            let validator = Arc::clone(&validator);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier.wait();
                for _ in 0..2_000 {
                    let token = validator
                        .register_view(BufferMapAccess::Read, 0, 1024)
                        .unwrap();
                    core::hint::black_box(token);
                    validator.release_view(token);
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        assert_eq!(validator.view_count(), 0);

        let table = Arc::new(BufferMapStateTable::with_capacity(256).unwrap());
        let barrier = Arc::new(Barrier::new(64));
        let mut handles = Vec::new();
        for thread in 0..64 {
            let table = Arc::clone(&table);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier.wait();
                for key in 0..4 {
                    let key = thread * 4 + key;
                    let validator = table.register(key, 64).unwrap();
                    let ticket = validator.begin_map(BufferMapAccess::Read, 0..64).unwrap();
                    validator.complete_map(ticket).unwrap();
                    let lease = BufferMapViewLease::acquire(
                        Arc::clone(&validator),
                        BufferMapAccess::Read,
                        0,
                        64,
                    )
                    .unwrap();
                    core::hint::black_box(lease.token());
                    drop(lease);
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        assert_eq!(table.len(), 256);
        for key in 0..256 {
            assert_eq!(table.get(key).unwrap().view_count(), 0);
        }
    }

    #[test]
    fn concurrent_same_table_key_returns_one_validator() {
        let table = Arc::new(BufferMapStateTable::with_capacity(16).unwrap());
        let barrier = Arc::new(Barrier::new(50));
        let mut handles = Vec::new();
        for _ in 0..50 {
            let table = Arc::clone(&table);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier.wait();
                table.register(76_675, 128).unwrap()
            }));
        }
        let validators: Vec<Arc<BufferMapStateValidator>> = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect();
        let expected = table.get(76_675).unwrap();
        assert!(validators
            .iter()
            .all(|validator| Arc::ptr_eq(validator, &expected)));
        assert_eq!(table.len(), 1);
    }
}
