//! Queue ownership and synchronization validation.
//!
//! A queue submission is only safe when every resource it uses is either
//! owned by that queue, has been made available through a fence wait, or has
//! been explicitly transferred to the destination queue family. This module
//! keeps the structural table
//! `resource / owning queue / using queue / synchronization point` and checks
//! submissions against it before they reach the HAL.
//!
//! The table is pure CPU-side bookkeeping. Resources are registered when they
//! are created and re-registered when tracker indices are reused. A submission
//! is validated transactionally: violations are reported without changing the
//! table, and only a successful validation commits the new usage rows.

use alloc::{vec, vec::Vec};
use core::fmt;

use smallvec::SmallVec;

use crate::FastHashMap;

/// Identifies a queue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QueueId(pub u32);

impl QueueId {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Identifies the family a queue belongs to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QueueFamilyId(pub u32);

impl QueueFamilyId {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Identifies a trackable resource.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceId(pub u32);

impl ResourceId {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

/// A queue timeline value used to order submissions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FenceValue(pub u64);

impl FenceValue {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

/// A point on a queue timeline that another submission can wait for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SyncPoint {
    pub queue: QueueId,
    pub fence: FenceValue,
}

impl SyncPoint {
    pub const fn new(queue: QueueId, fence: FenceValue) -> Self {
        Self { queue, fence }
    }

    pub const fn at(queue: QueueId, fence: u64) -> Self {
        Self {
            queue,
            fence: FenceValue(fence),
        }
    }
}

/// How a resource is accessed by a submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceAccess {
    Read,
    Write,
}

impl ResourceAccess {
    fn is_write(self) -> bool {
        matches!(self, Self::Write)
    }

    fn merge(self, other: Self) -> Self {
        if self.is_write() || other.is_write() {
            Self::Write
        } else {
            Self::Read
        }
    }
}

/// One resource usage within a submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceUse {
    pub resource: ResourceId,
    pub access: ResourceAccess,
    /// If set, the use only matches the resource if its current generation is
    /// this value.
    pub generation: Option<u64>,
}

impl ResourceUse {
    pub const fn new(resource: ResourceId, access: ResourceAccess) -> Self {
        Self {
            resource,
            access,
            generation: None,
        }
    }

    pub const fn with_generation(
        resource: ResourceId,
        access: ResourceAccess,
        generation: u64,
    ) -> Self {
        Self {
            resource,
            access,
            generation: Some(generation),
        }
    }

    pub const fn read(resource: ResourceId) -> Self {
        Self::new(resource, ResourceAccess::Read)
    }

    pub const fn write(resource: ResourceId) -> Self {
        Self::new(resource, ResourceAccess::Write)
    }
}

/// All resource uses and synchronization that belong to one queue submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueSubmission<'a> {
    pub queue: QueueId,
    pub family: QueueFamilyId,
    /// The point that becomes visible when this submission finishes.
    pub sync_point: SyncPoint,
    /// Points this submission waits for before executing.
    pub waits: &'a [SyncPoint],
    pub uses: &'a [ResourceUse],
}

impl<'a> QueueSubmission<'a> {
    pub const fn new(
        queue: QueueId,
        family: QueueFamilyId,
        sync_point: SyncPoint,
        waits: &'a [SyncPoint],
        uses: &'a [ResourceUse],
    ) -> Self {
        Self {
            queue,
            family,
            sync_point,
            waits,
            uses,
        }
    }
}

/// A row of the `resource / owning queue / using queue / synchronization point`
/// table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResourceQueueRow {
    pub resource: ResourceId,
    pub owner_queue: QueueId,
    pub owner_family: QueueFamilyId,
    pub using_queue: QueueId,
    pub using_family: QueueFamilyId,
    pub sync_point: SyncPoint,
    pub last_access: Option<ResourceAccess>,
    /// Outstanding read-only uses on each queue. A later write must wait for
    /// every entry that is not on its own queue.
    pub pending_readers: SmallVec<[(QueueId, FenceValue); 2]>,
    pub generation: u64,
}

/// The reason a queue ownership check failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViolationKind {
    /// Another queue in the same family last used the resource and no matching
    /// fence wait was supplied.
    MissingSynchronization,
    /// The resource would be used from a different queue family without an
    /// explicit ownership transfer.
    CrossQueueFamily,
    /// The resource has never been registered.
    UnknownResource,
    /// A use referred to a generation that has been replaced.
    StaleGeneration { expected: u64, found: u64 },
    /// The submission itself is malformed.
    InvalidSubmission { reason: &'static str },
    /// An ownership transfer did not refer to a valid release/acquire pair.
    InvalidTransfer { reason: &'static str },
}

/// A detailed queue ownership violation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueueOwnershipViolation {
    pub kind: ViolationKind,
    pub resource: ResourceId,
    pub owner_queue: QueueId,
    pub owner_family: QueueFamilyId,
    pub using_queue: QueueId,
    pub using_family: QueueFamilyId,
    pub last_use_queue: QueueId,
    pub last_sync_point: SyncPoint,
    pub signal: SyncPoint,
    pub access: ResourceAccess,
}

impl fmt::Display for QueueOwnershipViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            ViolationKind::MissingSynchronization => write!(
                f,
                "resource {} was last used by queue {} at fence {}; queue {} attempted a {:?} \
                 access without waiting on that synchronization point",
                self.resource.0,
                self.last_use_queue.0,
                self.last_sync_point.fence.0,
                self.using_queue.0,
                self.access
            ),
            ViolationKind::CrossQueueFamily => write!(
                f,
                "resource {} is owned by queue {} in family {}; queue {} in family {} cannot use \
                 it without an explicit ownership transfer",
                self.resource.0,
                self.owner_queue.0,
                self.owner_family.0,
                self.using_queue.0,
                self.using_family.0
            ),
            ViolationKind::UnknownResource => write!(
                f,
                "resource {} is not present in the ownership table",
                self.resource.0
            ),
            ViolationKind::StaleGeneration { expected, found } => write!(
                f,
                "resource {} was rebuilt: use refers to generation {expected}, but the current \
                 generation is {found}",
                self.resource.0
            ),
            ViolationKind::InvalidSubmission { reason } => {
                write!(f, "invalid queue submission: {reason}")
            }
            ViolationKind::InvalidTransfer { reason } => {
                write!(f, "invalid ownership transfer: {reason}")
            }
        }
    }
}

/// All violations found while checking one submission.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ViolationReport {
    pub violations: Vec<QueueOwnershipViolation>,
}

impl ViolationReport {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.violations.len()
    }

    pub fn is_empty(&self) -> bool {
        self.violations.is_empty()
    }

    pub fn iter(&self) -> core::slice::Iter<'_, QueueOwnershipViolation> {
        self.violations.iter()
    }
}

impl fmt::Display for ViolationReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} queue ownership violation(s)", self.violations.len())?;
        for violation in &self.violations {
            write!(f, "; {violation}")?;
        }
        Ok(())
    }
}

impl core::error::Error for ViolationReport {}

impl IntoIterator for ViolationReport {
    type Item = QueueOwnershipViolation;
    type IntoIter = vec::IntoIter<QueueOwnershipViolation>;

    fn into_iter(self) -> Self::IntoIter {
        self.violations.into_iter()
    }
}

/// The queue ownership table used to validate submissions before HAL work is
/// enqueued.
#[derive(Debug, Default)]
pub struct QueueOwnershipTable {
    rows: FastHashMap<ResourceId, ResourceQueueRow>,
    generations: FastHashMap<ResourceId, u64>,
}

impl QueueOwnershipTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a newly created resource. The return value is the generation
    /// that must be supplied when a later use wants to prove it refers to this
    /// incarnation of the resource.
    pub fn create_resource(
        &mut self,
        resource: ResourceId,
        queue: QueueId,
        family: QueueFamilyId,
    ) -> u64 {
        let generation = {
            let next = self.generations.entry(resource).or_insert(0);
            *next += 1;
            *next
        };

        self.rows.insert(
            resource,
            ResourceQueueRow {
                resource,
                owner_queue: queue,
                owner_family: family,
                using_queue: queue,
                using_family: family,
                sync_point: SyncPoint::new(queue, FenceValue(0)),
                last_access: None,
                pending_readers: SmallVec::new(),
                generation,
            },
        );

        generation
    }

    /// Re-registers an existing tracker slot after the resource behind it was
    /// rebuilt. The old row and generation are discarded.
    pub fn recreate_resource(
        &mut self,
        resource: ResourceId,
        queue: QueueId,
        family: QueueFamilyId,
    ) -> u64 {
        self.create_resource(resource, queue, family)
    }

    /// Removes a destroyed resource from the table. The generation counter is
    /// retained so stale uses of the old incarnation are still rejected.
    pub fn remove_resource(&mut self, resource: ResourceId) -> bool {
        self.rows.remove(&resource).is_some()
    }

    pub fn row(&self, resource: ResourceId) -> Option<&ResourceQueueRow> {
        self.rows.get(&resource)
    }

    pub fn rows(&self) -> impl Iterator<Item = &ResourceQueueRow> {
        self.rows.values()
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn clear(&mut self) {
        self.rows.clear();
        self.generations.clear();
    }

    /// Validates a submission without committing its use rows.
    pub fn check_submission(
        &self,
        submission: &QueueSubmission<'_>,
    ) -> Result<(), ViolationReport> {
        self.validate_uses(submission).map(|_| ())
    }

    /// Validates a submission and, on success, commits every use row.
    pub fn submit(&mut self, submission: QueueSubmission<'_>) -> Result<(), ViolationReport> {
        let pending = self.validate_uses(&submission)?;
        for (resource, row) in pending {
            self.rows.insert(resource, row);
        }
        Ok(())
    }

    /// Validates a submission before it is handed to the HAL.
    pub fn validate_submission(
        &mut self,
        submission: QueueSubmission<'_>,
    ) -> Result<(), ViolationReport> {
        self.submit(submission)
    }

    /// Moves the resource's ownership to another queue/family. The release and
    /// acquire points represent the two halves of a queue-family ownership
    /// transfer.
    pub fn transfer_ownership(
        &mut self,
        resource: ResourceId,
        to_queue: QueueId,
        to_family: QueueFamilyId,
        release: SyncPoint,
        acquire: SyncPoint,
    ) -> Result<(), ViolationReport> {
        let Some(mut row) = self.rows.get(&resource).cloned() else {
            return Err(ViolationReport {
                violations: vec![self.unknown_resource(resource, to_queue, to_family, acquire)],
            });
        };

        if release.queue != row.owner_queue {
            return Err(Self::invalid_transfer(
                row,
                to_queue,
                to_family,
                acquire,
                "release point must be on the owning queue",
            ));
        }
        if release.queue == row.sync_point.queue && release.fence < row.sync_point.fence {
            return Err(Self::invalid_transfer(
                row,
                to_queue,
                to_family,
                acquire,
                "release point is older than the resource's last use",
            ));
        }
        if acquire.queue != to_queue {
            return Err(Self::invalid_transfer(
                row,
                to_queue,
                to_family,
                acquire,
                "acquire point must be on the destination queue",
            ));
        }

        row.owner_queue = to_queue;
        row.owner_family = to_family;
        row.using_queue = to_queue;
        row.using_family = to_family;
        row.sync_point = acquire;
        row.last_access = None;
        row.pending_readers.clear();
        self.rows.insert(resource, row);

        Ok(())
    }

    fn validate_uses(
        &self,
        submission: &QueueSubmission<'_>,
    ) -> Result<FastHashMap<ResourceId, ResourceQueueRow>, ViolationReport> {
        if submission.sync_point.queue != submission.queue {
            return Err(ViolationReport {
                violations: vec![QueueOwnershipViolation {
                    kind: ViolationKind::InvalidSubmission {
                        reason: "signal point belongs to a different queue",
                    },
                    resource: ResourceId(0),
                    owner_queue: submission.queue,
                    owner_family: submission.family,
                    using_queue: submission.queue,
                    using_family: submission.family,
                    last_use_queue: submission.sync_point.queue,
                    last_sync_point: submission.sync_point,
                    signal: submission.sync_point,
                    access: ResourceAccess::Read,
                }],
            });
        }

        let mut pending = FastHashMap::<ResourceId, ResourceQueueRow>::default();
        let mut violations = Vec::new();

        for usage in submission.uses {
            let row = if let Some(row) = pending.get(&usage.resource) {
                row.clone()
            } else if let Some(row) = self.rows.get(&usage.resource) {
                row.clone()
            } else {
                violations.push(self.unknown_resource(
                    usage.resource,
                    submission.queue,
                    submission.family,
                    submission.sync_point,
                ));
                continue;
            };

            if let Some(expected) = usage.generation {
                if row.generation != expected {
                    violations.push(QueueOwnershipViolation {
                        kind: ViolationKind::StaleGeneration {
                            expected,
                            found: row.generation,
                        },
                        resource: usage.resource,
                        owner_queue: row.owner_queue,
                        owner_family: row.owner_family,
                        using_queue: submission.queue,
                        using_family: submission.family,
                        last_use_queue: row.using_queue,
                        last_sync_point: row.sync_point,
                        signal: submission.sync_point,
                        access: usage.access,
                    });
                    continue;
                }
            }

            if let Err(kind) = check_use(&row, submission, usage.access) {
                violations.push(QueueOwnershipViolation {
                    kind,
                    resource: usage.resource,
                    owner_queue: row.owner_queue,
                    owner_family: row.owner_family,
                    using_queue: submission.queue,
                    using_family: submission.family,
                    last_use_queue: row.using_queue,
                    last_sync_point: row.sync_point,
                    signal: submission.sync_point,
                    access: usage.access,
                });
                continue;
            }

            let mut updated = row;
            let access = if pending.contains_key(&usage.resource) {
                updated
                    .last_access
                    .unwrap_or(usage.access)
                    .merge(usage.access)
            } else {
                usage.access
            };
            updated.using_queue = submission.queue;
            updated.using_family = submission.family;
            updated.sync_point = submission.sync_point;
            updated.last_access = Some(access);
            match access {
                ResourceAccess::Read => {
                    set_reader(
                        &mut updated.pending_readers,
                        submission.queue,
                        submission.sync_point.fence,
                    );
                }
                ResourceAccess::Write => updated.pending_readers.clear(),
            }
            pending.insert(usage.resource, updated);
        }

        if violations.is_empty() {
            Ok(pending)
        } else {
            Err(ViolationReport { violations })
        }
    }

    fn unknown_resource(
        &self,
        resource: ResourceId,
        using_queue: QueueId,
        using_family: QueueFamilyId,
        signal: SyncPoint,
    ) -> QueueOwnershipViolation {
        QueueOwnershipViolation {
            kind: ViolationKind::UnknownResource,
            resource,
            owner_queue: using_queue,
            owner_family: using_family,
            using_queue,
            using_family,
            last_use_queue: using_queue,
            last_sync_point: SyncPoint::new(using_queue, FenceValue(0)),
            signal,
            access: ResourceAccess::Read,
        }
    }

    fn invalid_transfer(
        row: ResourceQueueRow,
        to_queue: QueueId,
        to_family: QueueFamilyId,
        acquire: SyncPoint,
        reason: &'static str,
    ) -> ViolationReport {
        ViolationReport {
            violations: vec![QueueOwnershipViolation {
                kind: ViolationKind::InvalidTransfer { reason },
                resource: row.resource,
                owner_queue: row.owner_queue,
                owner_family: row.owner_family,
                using_queue: to_queue,
                using_family: to_family,
                last_use_queue: row.using_queue,
                last_sync_point: row.sync_point,
                signal: acquire,
                access: ResourceAccess::Write,
            }],
        }
    }
}

fn check_use(
    row: &ResourceQueueRow,
    submission: &QueueSubmission<'_>,
    access: ResourceAccess,
) -> Result<(), ViolationKind> {
    if row.owner_family != submission.family {
        return Err(ViolationKind::CrossQueueFamily);
    }

    let same_queue = row.using_queue == submission.queue;

    if access == ResourceAccess::Write {
        if row.last_access == Some(ResourceAccess::Write)
            && !same_queue
            && !has_wait(submission.waits, row.sync_point)
        {
            return Err(ViolationKind::MissingSynchronization);
        }

        for &(queue, fence) in &row.pending_readers {
            if queue != submission.queue
                && !has_wait(submission.waits, SyncPoint::new(queue, fence))
            {
                return Err(ViolationKind::MissingSynchronization);
            }
        }
    } else if row.last_access == Some(ResourceAccess::Write)
        && !same_queue
        && !has_wait(submission.waits, row.sync_point)
    {
        return Err(ViolationKind::MissingSynchronization);
    }

    Ok(())
}

fn has_wait(waits: &[SyncPoint], point: SyncPoint) -> bool {
    waits
        .iter()
        .any(|wait| wait.queue == point.queue && wait.fence >= point.fence)
}

fn set_reader(
    readers: &mut SmallVec<[(QueueId, FenceValue); 2]>,
    queue: QueueId,
    fence: FenceValue,
) {
    if let Some(reader) = readers.iter_mut().find(|(id, _)| *id == queue) {
        reader.1 = reader.1.max(fence);
    } else {
        readers.push((queue, fence));
    }
}

/// Compatibility alias for callers that prefer the word "tracker".
pub type QueueOwnershipTracker = QueueOwnershipTable;

#[cfg(test)]
mod tests {
    #![allow(clippy::std_instead_of_core, clippy::std_instead_of_alloc)]

    use super::*;
    use std::println;
    use std::time::{Duration, Instant};

    fn q(value: u32) -> QueueId {
        QueueId::new(value)
    }

    fn f(value: u32) -> QueueFamilyId {
        QueueFamilyId::new(value)
    }

    fn r(value: u32) -> ResourceId {
        ResourceId::new(value)
    }

    fn submit(
        table: &mut QueueOwnershipTable,
        queue: QueueId,
        family: QueueFamilyId,
        fence: u64,
        waits: &[SyncPoint],
        uses: &[ResourceUse],
    ) -> Result<(), ViolationReport> {
        table.submit(QueueSubmission::new(
            queue,
            family,
            SyncPoint::at(queue, fence),
            waits,
            uses,
        ))
    }

    #[test]
    fn records_owner_use_queue_and_sync_point() {
        let mut table = QueueOwnershipTable::new();
        let resource = r(7);
        let generation = table.create_resource(resource, q(0), f(0));
        assert_eq!(generation, 1);

        let row = table.row(resource).unwrap();
        assert_eq!(row.owner_queue, q(0));
        assert_eq!(row.owner_family, f(0));
        assert_eq!(row.using_queue, q(0));
        assert_eq!(row.sync_point, SyncPoint::at(q(0), 0));
        assert_eq!(row.last_access, None);

        submit(
            &mut table,
            q(0),
            f(0),
            12,
            &[],
            &[ResourceUse::write(resource)],
        )
        .unwrap();

        let row = table.row(resource).unwrap();
        assert_eq!(row.owner_queue, q(0));
        assert_eq!(row.using_queue, q(0));
        assert_eq!(row.sync_point, SyncPoint::at(q(0), 12));
        assert_eq!(row.last_access, Some(ResourceAccess::Write));
    }

    #[test]
    fn cross_queue_use_requires_a_matching_fence_wait() {
        let mut table = QueueOwnershipTable::new();
        let resource = r(3);
        table.create_resource(resource, q(0), f(0));

        submit(
            &mut table,
            q(0),
            f(0),
            1,
            &[],
            &[ResourceUse::write(resource)],
        )
        .unwrap();

        let err = submit(
            &mut table,
            q(1),
            f(0),
            2,
            &[],
            &[ResourceUse::read(resource)],
        )
        .unwrap_err();
        assert_eq!(err.len(), 1);
        assert_eq!(
            err.violations[0].kind,
            ViolationKind::MissingSynchronization
        );
        assert_eq!(err.violations[0].last_use_queue, q(0));
        assert_eq!(err.violations[0].last_sync_point, SyncPoint::at(q(0), 1));

        let waits = [SyncPoint::at(q(0), 1)];
        submit(
            &mut table,
            q(1),
            f(0),
            3,
            &waits,
            &[ResourceUse::read(resource)],
        )
        .unwrap();

        let row = table.row(resource).unwrap();
        assert_eq!(row.using_queue, q(1));
        assert_eq!(row.sync_point, SyncPoint::at(q(1), 3));
    }

    #[test]
    fn read_only_sharing_is_allowed_after_the_writer_is_synchronized() {
        let mut table = QueueOwnershipTable::new();
        let resource = r(1);
        table.create_resource(resource, q(0), f(0));

        submit(
            &mut table,
            q(0),
            f(0),
            1,
            &[],
            &[ResourceUse::write(resource)],
        )
        .unwrap();

        let waits = [SyncPoint::at(q(0), 1)];
        submit(
            &mut table,
            q(1),
            f(0),
            2,
            &waits,
            &[ResourceUse::read(resource)],
        )
        .unwrap();

        // Once the last access is also read-only, another queue in the same
        // family can share it without an additional fence wait.
        submit(
            &mut table,
            q(2),
            f(0),
            3,
            &[],
            &[ResourceUse::read(resource)],
        )
        .unwrap();

        assert_eq!(table.row(resource).unwrap().using_queue, q(2));
    }

    #[test]
    fn first_cross_queue_read_needs_no_fence() {
        let mut table = QueueOwnershipTable::new();
        let resource = r(9);
        table.create_resource(resource, q(0), f(0));
        submit(
            &mut table,
            q(1),
            f(0),
            5,
            &[],
            &[ResourceUse::read(resource)],
        )
        .unwrap();
    }

    #[test]
    fn write_must_wait_for_every_shared_reader() {
        let mut table = QueueOwnershipTable::new();
        let resource = r(10);
        table.create_resource(resource, q(0), f(0));

        submit(
            &mut table,
            q(0),
            f(0),
            1,
            &[],
            &[ResourceUse::write(resource)],
        )
        .unwrap();

        let wait_for_writer = [SyncPoint::at(q(0), 1)];
        submit(
            &mut table,
            q(1),
            f(0),
            2,
            &wait_for_writer,
            &[ResourceUse::read(resource)],
        )
        .unwrap();
        submit(
            &mut table,
            q(2),
            f(0),
            3,
            &[],
            &[ResourceUse::read(resource)],
        )
        .unwrap();

        let only_first_reader = [SyncPoint::at(q(1), 2)];
        let err = submit(
            &mut table,
            q(3),
            f(0),
            4,
            &only_first_reader,
            &[ResourceUse::write(resource)],
        )
        .unwrap_err();
        assert_eq!(
            err.violations[0].kind,
            ViolationKind::MissingSynchronization
        );

        let all_readers = [SyncPoint::at(q(1), 2), SyncPoint::at(q(2), 3)];
        submit(
            &mut table,
            q(3),
            f(0),
            5,
            &all_readers,
            &[ResourceUse::write(resource)],
        )
        .unwrap();
        assert!(table.row(resource).unwrap().pending_readers.is_empty());
    }

    #[test]
    fn cross_family_use_requires_an_explicit_transfer() {
        let mut table = QueueOwnershipTable::new();
        let resource = r(4);
        table.create_resource(resource, q(0), f(0));

        let err = submit(
            &mut table,
            q(1),
            f(1),
            1,
            &[SyncPoint::at(q(0), 0)],
            &[ResourceUse::write(resource)],
        )
        .unwrap_err();
        assert_eq!(err.violations[0].kind, ViolationKind::CrossQueueFamily);
        assert_eq!(err.violations[0].owner_family, f(0));
        assert_eq!(err.violations[0].using_family, f(1));

        table
            .transfer_ownership(
                resource,
                q(1),
                f(1),
                SyncPoint::at(q(0), 1),
                SyncPoint::at(q(1), 2),
            )
            .unwrap();

        let row = table.row(resource).unwrap();
        assert_eq!(row.owner_queue, q(1));
        assert_eq!(row.owner_family, f(1));
        assert_eq!(row.sync_point, SyncPoint::at(q(1), 2));

        submit(
            &mut table,
            q(1),
            f(1),
            3,
            &[],
            &[ResourceUse::write(resource)],
        )
        .unwrap();
    }

    #[test]
    fn rebuilt_resources_reset_ownership_and_reject_stale_generations() {
        let mut table = QueueOwnershipTable::new();
        let resource = r(5);
        let first_generation = table.create_resource(resource, q(0), f(0));
        submit(
            &mut table,
            q(0),
            f(0),
            1,
            &[],
            &[ResourceUse::write(resource)],
        )
        .unwrap();

        let second_generation = table.recreate_resource(resource, q(1), f(1));
        assert_eq!(second_generation, first_generation + 1);

        let row = table.row(resource).unwrap();
        assert_eq!(row.owner_queue, q(1));
        assert_eq!(row.owner_family, f(1));
        assert_eq!(row.using_queue, q(1));
        assert_eq!(row.sync_point, SyncPoint::at(q(1), 0));
        assert_eq!(row.last_access, None);

        submit(
            &mut table,
            q(1),
            f(1),
            2,
            &[],
            &[ResourceUse::write(resource)],
        )
        .unwrap();

        let err = submit(
            &mut table,
            q(1),
            f(1),
            3,
            &[],
            &[ResourceUse::with_generation(
                resource,
                ResourceAccess::Read,
                first_generation,
            )],
        )
        .unwrap_err();
        assert!(matches!(
            err.violations[0].kind,
            ViolationKind::StaleGeneration {
                expected,
                found
            } if expected == first_generation && found == second_generation
        ));

        table.remove_resource(resource);
        let third_generation = table.create_resource(resource, q(0), f(0));
        assert_eq!(third_generation, second_generation + 1);
    }

    #[test]
    fn same_queue_submissions_are_ordered_without_fence_waits() {
        let mut table = QueueOwnershipTable::new();
        let resource = r(2);
        table.create_resource(resource, q(0), f(0));

        for fence in 1..=4 {
            let access = if fence % 2 == 0 {
                ResourceAccess::Read
            } else {
                ResourceAccess::Write
            };
            submit(
                &mut table,
                q(0),
                f(0),
                fence,
                &[],
                &[ResourceUse::new(resource, access)],
            )
            .unwrap();
        }
    }

    #[test]
    fn duplicate_uses_are_merged_before_validation() {
        let mut table = QueueOwnershipTable::new();
        let resource = r(8);
        table.create_resource(resource, q(0), f(0));

        submit(
            &mut table,
            q(0),
            f(0),
            1,
            &[],
            &[ResourceUse::read(resource), ResourceUse::write(resource)],
        )
        .unwrap();
        assert_eq!(
            table.row(resource).unwrap().last_access,
            Some(ResourceAccess::Write)
        );
    }

    #[test]
    fn malformed_submission_is_reported() {
        let table = QueueOwnershipTable::new();
        let err = table
            .check_submission(&QueueSubmission::new(
                q(0),
                f(0),
                SyncPoint::at(q(1), 1),
                &[],
                &[],
            ))
            .unwrap_err();
        assert!(matches!(
            err.violations[0].kind,
            ViolationKind::InvalidSubmission { .. }
        ));
    }

    #[test]
    fn checking_a_submission_is_transactional() {
        let mut table = QueueOwnershipTable::new();
        let resource = r(11);
        table.create_resource(resource, q(0), f(0));
        submit(
            &mut table,
            q(0),
            f(0),
            1,
            &[],
            &[ResourceUse::write(resource)],
        )
        .unwrap();

        let bad_uses = [ResourceUse::read(resource)];
        let bad = QueueSubmission::new(q(1), f(0), SyncPoint::at(q(1), 2), &[], &bad_uses);
        assert!(table.check_submission(&bad).is_err());
        assert_eq!(table.row(resource).unwrap().using_queue, q(0));
        assert_eq!(
            table.row(resource).unwrap().sync_point,
            SyncPoint::at(q(0), 1)
        );

        let waits = [SyncPoint::at(q(0), 1)];
        let good_uses = [ResourceUse::read(resource)];
        let good = QueueSubmission::new(q(1), f(0), SyncPoint::at(q(1), 3), &waits, &good_uses);
        table.check_submission(&good).unwrap();
        assert_eq!(table.row(resource).unwrap().using_queue, q(0));
        assert_eq!(
            table.row(resource).unwrap().sync_point,
            SyncPoint::at(q(0), 1)
        );
    }

    #[test]
    fn validation_of_10000_resources_stays_within_budget() {
        const RESOURCE_COUNT: usize = 10_000;
        const BUDGET: Duration = Duration::from_millis(5);

        let mut table = QueueOwnershipTable::new();
        let resources: Vec<ResourceId> = (0..RESOURCE_COUNT).map(|index| r(index as u32)).collect();
        for &resource in &resources {
            table.create_resource(resource, q(0), f(0));
        }

        let uses: Vec<ResourceUse> = resources
            .iter()
            .map(|&resource| ResourceUse::write(resource))
            .collect();
        let waits = [SyncPoint::at(q(0), 1)];

        for fence in 0..8 {
            table
                .submit(QueueSubmission::new(
                    q(1),
                    f(0),
                    SyncPoint::at(q(1), fence + 1),
                    &waits,
                    &uses,
                ))
                .unwrap();
        }

        let mut best = Duration::MAX;
        let mut samples = Vec::with_capacity(9);
        for iteration in 0..9 {
            let start = Instant::now();
            table
                .submit(QueueSubmission::new(
                    q(1),
                    f(0),
                    SyncPoint::at(q(1), 100 + iteration),
                    &waits,
                    &uses,
                ))
                .unwrap();
            let elapsed = start.elapsed();
            samples.push(elapsed);
            best = best.min(elapsed);
        }

        println!(
            "validate {RESOURCE_COUNT} resources: best={best:?} samples={samples:?} \
             target=5ms"
        );
        if cfg!(debug_assertions) {
            assert!(
                best < Duration::from_millis(10),
                "debug validation of {RESOURCE_COUNT} resources took {best:?}"
            );
        } else {
            assert!(
                best <= BUDGET,
                "validation of {RESOURCE_COUNT} resources took {best:?}, exceeding the 5ms budget"
            );
        }
    }
}
