//! Multisample resolve timing, ordering and usage validation.
//!
//! Rendering into a multisampled color attachment only produces a usable
//! image at the resolve point. In WebGPU the resolve happens when the render
//! pass ends, after every draw/subpass phase; the resolved pixels land in the
//! single-sample resolve target supplied by the caller. Binding the
//! unresolved multisampled attachment through an ordinary sampler reaches
//! implementation-defined subsample values ("random subsample points"), so
//! the post-processing chain must bind the resolve target instead.
//!
//! This module keeps the structural table
//! `target / sample count / resolved / allowed usages`. Every bind and every
//! resolve decision goes through [`MsaaResolveTable::check_binding`] or
//! [`MsaaResolveTable::resolve`], which enforce:
//!
//! - the resolve point runs only after all subpasses have finished;
//! - a target is resolved at most once per render generation;
//! - a resolved target is not written again inside the same ordering epoch;
//! - binding a multisampled target with a non-multisampled layout is rejected;
//! - a resolve destination is only readable after it has been resolved;
//! - every requested usage bit must be part of the row's allowed usages;
//! - the same target row is shared across passes, with a new pass generation
//!   re-arming a target that is rendered into again.
//!
//! The table is pure CPU-side bookkeeping. It does not touch the HAL and is
//! safe to use from the command recording path.

use alloc::vec::Vec;
use core::fmt;

use crate::FastHashMap;

/// The texture usage mask stored in a table row.
pub use wgt::TextureUsages;

/// Identifies a render target tracked by the resolve table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MsaaTargetId(pub u32);

impl MsaaTargetId {
    /// Creates a target identifier from its raw index.
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    /// Returns the raw index.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Identifies a render pass ordering epoch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PassId(pub u64);

impl PassId {
    /// Creates a pass identifier from its raw value.
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Returns the raw value.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// The role of a tracked target in a multisample resolve chain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MsaaTargetRole {
    /// The multisampled color attachment itself (`sample_count > 1`).
    MultisampledSource,
    /// The single-sample view that receives the resolved output.
    ResolveDestination,
    /// A single-sample target that does not participate in a resolve.
    #[default]
    SingleSample,
}

/// The kind of access a binding or recorded use performs on a target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetUseKind {
    /// Shader texture sampling. `multisampled` mirrors the bind-group layout
    /// flag (`BindingType::Texture::multisampled`).
    TextureSample { multisampled: bool },
    /// Shader storage texture access.
    StorageTexture { write: bool },
    /// The target is used as a render pass attachment.
    RenderAttachment,
    /// The target is copied to (`destination = true`) or from.
    Copy { destination: bool },
}

/// A single binding/use checked against the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetUse {
    /// The access kind.
    pub kind: TargetUseKind,
    /// The texture usage bits required by this access.
    pub requested_usages: TextureUsages,
}

impl TargetUse {
    /// An ordinary or multisampled shader texture sample.
    pub const fn texture_sample(multisampled: bool) -> Self {
        Self {
            kind: TargetUseKind::TextureSample { multisampled },
            requested_usages: TextureUsages::TEXTURE_BINDING,
        }
    }

    /// A read-only storage texture binding.
    pub const fn storage_read() -> Self {
        Self {
            kind: TargetUseKind::StorageTexture { write: false },
            requested_usages: TextureUsages::STORAGE_BINDING,
        }
    }

    /// A write-capable storage texture binding.
    pub const fn storage_write() -> Self {
        Self {
            kind: TargetUseKind::StorageTexture { write: true },
            requested_usages: TextureUsages::STORAGE_BINDING,
        }
    }

    /// A render pass attachment use.
    pub const fn render_attachment() -> Self {
        Self {
            kind: TargetUseKind::RenderAttachment,
            requested_usages: TextureUsages::RENDER_ATTACHMENT,
        }
    }

    /// A copy destination use (`COPY_DST`).
    pub const fn copy_to() -> Self {
        Self {
            kind: TargetUseKind::Copy { destination: true },
            requested_usages: TextureUsages::COPY_DST,
        }
    }

    /// A copy source use (`COPY_SRC`).
    pub const fn copy_from() -> Self {
        Self {
            kind: TargetUseKind::Copy { destination: false },
            requested_usages: TextureUsages::COPY_SRC,
        }
    }

    /// Overrides the requested usage mask.
    pub const fn with_requested_usages(mut self, usages: TextureUsages) -> Self {
        self.requested_usages = usages;
        self
    }

    fn is_write(self) -> bool {
        match self.kind {
            TargetUseKind::TextureSample { .. } => false,
            TargetUseKind::StorageTexture { write } => write,
            TargetUseKind::RenderAttachment => true,
            TargetUseKind::Copy { destination } => destination,
        }
    }
}

/// One row of the `target / sample count / resolved / allowed usages` table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MsaaTargetRow {
    /// The tracked target.
    pub target: MsaaTargetId,
    /// Number of samples of the underlying texture. `1` means
    /// non-multisampled.
    pub sample_count: u32,
    /// Whether the target currently holds resolved output for the active pass
    /// generation.
    pub resolved: bool,
    /// Texture usages the target is permitted to be bound/used with.
    pub allowed_usages: TextureUsages,
    /// The role of the target in the resolve chain.
    pub role: MsaaTargetRole,
    /// Number of successful resolve points recorded for this row.
    pub resolve_count: u32,
    /// Pass generation in which [`Self::resolved`] was set.
    pub resolved_in_pass: Option<PassId>,
    /// For a multisampled source, the resolve destination it resolves into.
    pub resolve_destination: Option<MsaaTargetId>,
}

/// The reason a resolve ordering or binding check failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsaaResolveErrorKind {
    /// The target is not registered in the table.
    UnknownTarget { target: MsaaTargetId },
    /// The requested usage bits are not all allowed for the target.
    UsageNotAllowed {
        target: MsaaTargetId,
        requested: TextureUsages,
        allowed: TextureUsages,
    },
    /// A single-sample view was bound with a multisampled layout.
    MultisampleFlagMismatch {
        target: MsaaTargetId,
        sample_count: u32,
        layout_multisampled: bool,
    },
    /// A multisampled target was bound as an ordinary sampled texture.
    UnresolvedMultisampledBinding {
        target: MsaaTargetId,
        sample_count: u32,
        resolved: bool,
    },
    /// A resolve destination was read before its resolve point completed.
    ResolveOutputNotReady { target: MsaaTargetId },
    /// The resolve point was reached while subpasses were still open.
    SubpassesStillActive {
        target: MsaaTargetId,
        remaining: u32,
    },
    /// A target was resolved more than once in the same generation.
    AlreadyResolved {
        target: MsaaTargetId,
        resolve_count: u32,
        pass: PassId,
    },
    /// A resolved target was written again inside the same pass generation.
    WriteAfterResolve { target: MsaaTargetId, pass: PassId },
    /// A resolve pair's source is not multisampled.
    ResolveRequiresMultisampledSource {
        source: MsaaTargetId,
        source_samples: u32,
    },
    /// A resolve pair's destination is multisampled.
    ResolveDestinationMustBeSingleSample {
        destination: MsaaTargetId,
        destination_samples: u32,
    },
    /// `end_subpass` was called more times than `begin_subpass`.
    SubpassUnderflow,
    /// A multisampled source has no linked resolve destination.
    NoResolveDestination { source: MsaaTargetId },
}

/// A resolve table validation error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MsaaResolveError {
    /// The detailed failure kind.
    pub kind: MsaaResolveErrorKind,
}

impl MsaaResolveError {
    fn new(kind: MsaaResolveErrorKind) -> Self {
        Self { kind }
    }
}

impl fmt::Display for MsaaResolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            MsaaResolveErrorKind::UnknownTarget { target } => write!(
                f,
                "MSAA resolve table has no row for target {}",
                target.0
            ),
            MsaaResolveErrorKind::UsageNotAllowed {
                target,
                requested,
                allowed,
            } => write!(
                f,
                "target {} does not allow requested usages {requested:?}; allowed usages are {allowed:?}",
                target.0
            ),
            MsaaResolveErrorKind::MultisampleFlagMismatch {
                target,
                sample_count,
                layout_multisampled,
            } => write!(
                f,
                "target {} has {sample_count} sample(s) but the bind group layout declares \
                 multisampled = {layout_multisampled}",
                target.0
            ),
            MsaaResolveErrorKind::UnresolvedMultisampledBinding {
                target,
                sample_count,
                resolved,
            } => write!(
                f,
                "multisampled target {} ({sample_count} samples, resolved = {resolved}) is bound \
                 as an ordinary sampled texture; sampling the unresolved attachment reads \
                 implementation-defined subsamples, bind its resolve target instead",
                target.0
            ),
            MsaaResolveErrorKind::ResolveOutputNotReady { target } => write!(
                f,
                "resolve target {} has not completed its resolve point yet; the resolve must run \
                 after all subpasses before the post-processing chain binds it",
                target.0
            ),
            MsaaResolveErrorKind::SubpassesStillActive { target, remaining } => write!(
                f,
                "resolve point for target {} cannot run: {remaining} subpass(es) are still active; \
                 resolve must happen after every subpass",
                target.0
            ),
            MsaaResolveErrorKind::AlreadyResolved {
                target,
                resolve_count,
                pass,
            } => write!(
                f,
                "target {} was already resolved (resolve #{resolve_count} in pass {}); resolving \
                 it again is an out-of-order operation",
                target.0,
                pass.0
            ),
            MsaaResolveErrorKind::WriteAfterResolve { target, pass } => write!(
                f,
                "target {} was written after it was resolved in pass {}; the resolved contents are \
                 invalidated, re-render the target in a new pass and resolve again",
                target.0,
                pass.0
            ),
            MsaaResolveErrorKind::ResolveRequiresMultisampledSource {
                source,
                source_samples,
            } => write!(
                f,
                "resolve source {} must be multisampled but has {source_samples} sample(s)",
                source.0
            ),
            MsaaResolveErrorKind::ResolveDestinationMustBeSingleSample {
                destination,
                destination_samples,
            } => write!(
                f,
                "resolve destination {} must have exactly 1 sample but has {destination_samples}",
                destination.0
            ),
            MsaaResolveErrorKind::SubpassUnderflow => {
                write!(f, "end_subpass called without a matching begin_subpass")
            }
            MsaaResolveErrorKind::NoResolveDestination { source } => write!(
                f,
                "multisampled source {} has no linked resolve destination",
                source.0
            ),
        }
    }
}

impl core::error::Error for MsaaResolveError {}

/// The outcome of a resolve point call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolveOutcome {
    /// The resolve destination was finalized.
    Resolved {
        /// The resolve destination that now holds resolved output.
        destination: MsaaTargetId,
        /// The linked multisampled source, if any.
        source: Option<MsaaTargetId>,
    },
    /// The target has one sample and needs no resolve.
    NotMultisampled,
}

/// The decision the table makes for one target during a resolve adjudication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolveAction {
    /// `sample_count == 1` and the target does not participate in a resolve.
    NotMultisampled,
    /// All subpasses are finished and the target can be resolved now.
    ReadyToResolve,
    /// The target is already resolved in the current generation.
    AlreadyResolved,
    /// Resolve is blocked by open subpasses.
    BlockedBySubpasses { remaining: u32 },
    /// The target is not registered.
    Unknown,
}

/// A per-target resolve decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolveDecision {
    /// The target the decision applies to.
    pub target: MsaaTargetId,
    /// The target's sample count.
    pub sample_count: u32,
    /// Whether the target is currently marked resolved.
    pub resolved: bool,
    /// The adjudicated action.
    pub action: ResolveAction,
}

/// The `target / sample count / resolved / allowed usages` table with the
/// ordering state needed to validate multisample resolve chains.
///
/// Rows are keyed by [`MsaaTargetId`]. The insertion order is retained so a
/// batch resolve adjudication visits targets deterministically and stays
/// linear in the number of targets.
#[derive(Debug, Default)]
pub struct MsaaResolveTable {
    rows: FastHashMap<MsaaTargetId, MsaaTargetRow>,
    order: Vec<MsaaTargetId>,
    current_pass: PassId,
    subpass_depth: u32,
}

impl MsaaResolveTable {
    /// Creates an empty table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty table with room for `capacity` targets.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            rows: FastHashMap::default(),
            order: Vec::with_capacity(capacity),
            current_pass: PassId::default(),
            subpass_depth: 0,
        }
    }

    /// Registers a target row. The role is inferred from the sample count:
    /// more than one sample makes the target a multisampled source, one sample
    /// makes it a plain single-sample target.
    pub fn register_target(
        &mut self,
        target: MsaaTargetId,
        sample_count: u32,
        allowed_usages: TextureUsages,
    ) -> &MsaaTargetRow {
        if !self.rows.contains_key(&target) {
            self.order.push(target);
        }
        let role = if sample_count > 1 {
            MsaaTargetRole::MultisampledSource
        } else {
            MsaaTargetRole::SingleSample
        };
        self.rows.insert(
            target,
            MsaaTargetRow {
                target,
                sample_count,
                resolved: false,
                allowed_usages,
                role,
                resolve_count: 0,
                resolved_in_pass: None,
                resolve_destination: None,
            },
        );
        self.rows.get(&target).expect("just inserted")
    }

    /// Registers a linked multisampled source and its single-sample resolve
    /// destination, enforcing the resolve sample-count constraints.
    pub fn register_resolve_pair(
        &mut self,
        source: MsaaTargetId,
        source_samples: u32,
        source_usages: TextureUsages,
        destination: MsaaTargetId,
        destination_samples: u32,
        destination_usages: TextureUsages,
    ) -> Result<(), MsaaResolveError> {
        if source_samples <= 1 {
            return Err(MsaaResolveError::new(
                MsaaResolveErrorKind::ResolveRequiresMultisampledSource {
                    source,
                    source_samples,
                },
            ));
        }
        if destination_samples != 1 {
            return Err(MsaaResolveError::new(
                MsaaResolveErrorKind::ResolveDestinationMustBeSingleSample {
                    destination,
                    destination_samples,
                },
            ));
        }

        self.register_target(source, source_samples, source_usages);
        self.register_target(destination, destination_samples, destination_usages);
        if let Some(source_row) = self.rows.get_mut(&source) {
            source_row.role = MsaaTargetRole::MultisampledSource;
            source_row.resolve_destination = Some(destination);
        }
        if let Some(destination_row) = self.rows.get_mut(&destination) {
            destination_row.role = MsaaTargetRole::ResolveDestination;
        }
        Ok(())
    }

    /// Links an already registered multisampled source to its resolve
    /// destination.
    pub fn link_resolve(
        &mut self,
        source: MsaaTargetId,
        destination: MsaaTargetId,
    ) -> Result<(), MsaaResolveError> {
        if !self.rows.contains_key(&source) {
            return Err(MsaaResolveError::new(MsaaResolveErrorKind::UnknownTarget {
                target: source,
            }));
        }
        if !self.rows.contains_key(&destination) {
            return Err(MsaaResolveError::new(MsaaResolveErrorKind::UnknownTarget {
                target: destination,
            }));
        }
        let source_row = self.rows.get_mut(&source).expect("source row exists");
        if source_row.sample_count <= 1 {
            return Err(MsaaResolveError::new(
                MsaaResolveErrorKind::ResolveRequiresMultisampledSource {
                    source,
                    source_samples: source_row.sample_count,
                },
            ));
        }
        source_row.resolve_destination = Some(destination);
        let destination_row = self
            .rows
            .get_mut(&destination)
            .expect("destination row exists");
        destination_row.role = MsaaTargetRole::ResolveDestination;
        Ok(())
    }

    /// Returns the row for a target.
    pub fn row(&self, target: MsaaTargetId) -> Option<&MsaaTargetRow> {
        self.rows.get(&target)
    }

    /// Returns all rows in registration order.
    pub fn rows(&self) -> impl Iterator<Item = &MsaaTargetRow> {
        self.order
            .iter()
            .filter_map(move |target| self.rows.get(target))
    }

    /// Returns the number of tracked targets.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Returns whether the table has no targets.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Removes every row and resets the ordering state.
    pub fn clear(&mut self) {
        self.rows.clear();
        self.order.clear();
        self.current_pass = PassId::default();
        self.subpass_depth = 0;
    }

    /// Starts a new pass generation. Resets the open-subpass count; rows keep
    /// their resolved state until a write re-arms them.
    pub fn begin_pass(&mut self, pass: PassId) {
        self.current_pass = pass;
        self.subpass_depth = 0;
    }

    /// Returns the active pass generation.
    pub fn current_pass(&self) -> PassId {
        self.current_pass
    }

    /// Opens a subpass inside the current pass.
    pub fn begin_subpass(&mut self) {
        self.subpass_depth = self.subpass_depth.saturating_add(1);
    }

    /// Closes the innermost open subpass.
    pub fn end_subpass(&mut self) -> Result<(), MsaaResolveError> {
        self.subpass_depth = self
            .subpass_depth
            .checked_sub(1)
            .ok_or(MsaaResolveError::new(
                MsaaResolveErrorKind::SubpassUnderflow,
            ))?;
        Ok(())
    }

    /// Returns the number of currently open subpasses.
    pub fn subpass_depth(&self) -> u32 {
        self.subpass_depth
    }

    /// Returns whether every subpass of the current pass has finished.
    pub fn all_subpasses_finished(&self) -> bool {
        self.subpass_depth == 0
    }

    /// Validates a single binding/use against the table without mutating it.
    ///
    /// This is the per-binding check for a bind group entry, attachment or
    /// transfer use; the command recording path calls it once per binding.
    pub fn check_binding(
        &self,
        target: MsaaTargetId,
        use_: TargetUse,
    ) -> Result<(), MsaaResolveError> {
        let row = self.rows.get(&target).ok_or(MsaaResolveError::new(
            MsaaResolveErrorKind::UnknownTarget { target },
        ))?;

        if !use_.requested_usages.is_empty() && !row.allowed_usages.contains(use_.requested_usages)
        {
            return Err(MsaaResolveError::new(
                MsaaResolveErrorKind::UsageNotAllowed {
                    target,
                    requested: use_.requested_usages,
                    allowed: row.allowed_usages,
                },
            ));
        }

        match use_.kind {
            TargetUseKind::TextureSample { multisampled } => {
                let is_multisampled = row.sample_count > 1;
                if !multisampled && is_multisampled {
                    return Err(MsaaResolveError::new(
                        MsaaResolveErrorKind::UnresolvedMultisampledBinding {
                            target,
                            sample_count: row.sample_count,
                            resolved: row.resolved,
                        },
                    ));
                }
                if multisampled && !is_multisampled {
                    return Err(MsaaResolveError::new(
                        MsaaResolveErrorKind::MultisampleFlagMismatch {
                            target,
                            sample_count: row.sample_count,
                            layout_multisampled: multisampled,
                        },
                    ));
                }
                if !multisampled && row.role == MsaaTargetRole::ResolveDestination && !row.resolved
                {
                    return Err(MsaaResolveError::new(
                        MsaaResolveErrorKind::ResolveOutputNotReady { target },
                    ));
                }
            }
            TargetUseKind::StorageTexture { write } => {
                if write {
                    Self::check_write_order(row, self.current_pass)?;
                } else if row.role == MsaaTargetRole::ResolveDestination && !row.resolved {
                    return Err(MsaaResolveError::new(
                        MsaaResolveErrorKind::ResolveOutputNotReady { target },
                    ));
                }
            }
            TargetUseKind::RenderAttachment | TargetUseKind::Copy { destination: true } => {
                Self::check_write_order(row, self.current_pass)?;
            }
            TargetUseKind::Copy { destination: false } => {
                if row.role == MsaaTargetRole::ResolveDestination && !row.resolved {
                    return Err(MsaaResolveError::new(
                        MsaaResolveErrorKind::ResolveOutputNotReady { target },
                    ));
                }
            }
        }

        Ok(())
    }

    /// Validates a batch of bindings in order, returning the first violation.
    pub fn check_bindings(
        &self,
        bindings: impl IntoIterator<Item = (MsaaTargetId, TargetUse)>,
    ) -> Result<(), MsaaResolveError> {
        for (target, use_) in bindings {
            self.check_binding(target, use_)?;
        }
        Ok(())
    }

    /// Validates a binding and, for a write in a newer pass generation,
    /// re-arms the target so it can be rendered and resolved again.
    pub fn record_binding(
        &mut self,
        target: MsaaTargetId,
        use_: TargetUse,
    ) -> Result<(), MsaaResolveError> {
        self.check_binding(target, use_)?;
        if use_.is_write() {
            if let Some(row) = self.rows.get_mut(&target) {
                if row.resolved && row.resolved_in_pass != Some(self.current_pass) {
                    row.resolved = false;
                    row.resolved_in_pass = None;
                }
            }
        }
        Ok(())
    }

    fn check_write_order(
        row: &MsaaTargetRow,
        current_pass: PassId,
    ) -> Result<(), MsaaResolveError> {
        if row.resolved && row.resolved_in_pass == Some(current_pass) {
            return Err(MsaaResolveError::new(
                MsaaResolveErrorKind::WriteAfterResolve {
                    target: row.target,
                    pass: current_pass,
                },
            ));
        }
        Ok(())
    }

    /// Runs the resolve point for a resolve destination (or for the source
    /// linked to one).
    ///
    /// The resolve point is only accepted once every subpass of the current
    /// pass has finished. A target that already holds resolved output in the
    /// current generation is rejected as a double resolve.
    pub fn resolve(&mut self, target: MsaaTargetId) -> Result<ResolveOutcome, MsaaResolveError> {
        if self.subpass_depth != 0 {
            return Err(MsaaResolveError::new(
                MsaaResolveErrorKind::SubpassesStillActive {
                    target,
                    remaining: self.subpass_depth,
                },
            ));
        }

        let destination = {
            let row = self.rows.get(&target).ok_or(MsaaResolveError::new(
                MsaaResolveErrorKind::UnknownTarget { target },
            ))?;
            if row.role == MsaaTargetRole::MultisampledSource {
                row.resolve_destination.ok_or(MsaaResolveError::new(
                    MsaaResolveErrorKind::NoResolveDestination { source: target },
                ))?
            } else {
                target
            }
        };

        let source = self
            .rows
            .iter()
            .find_map(|(id, row)| (row.resolve_destination == Some(destination)).then_some(*id));

        {
            let row = self.rows.get(&destination).ok_or(MsaaResolveError::new(
                MsaaResolveErrorKind::UnknownTarget {
                    target: destination,
                },
            ))?;
            if row.sample_count == 1 && row.role == MsaaTargetRole::SingleSample {
                return Ok(ResolveOutcome::NotMultisampled);
            }
            if row.resolved {
                return Err(MsaaResolveError::new(
                    MsaaResolveErrorKind::AlreadyResolved {
                        target: destination,
                        resolve_count: row.resolve_count,
                        pass: row.resolved_in_pass.unwrap_or(self.current_pass),
                    },
                ));
            }
        }

        let pass = self.current_pass;
        if let Some(destination_row) = self.rows.get_mut(&destination) {
            destination_row.resolved = true;
            destination_row.resolve_count = destination_row.resolve_count.saturating_add(1);
            destination_row.resolved_in_pass = Some(pass);
        }
        if let Some(source_id) = source {
            if let Some(source_row) = self.rows.get_mut(&source_id) {
                source_row.resolved = true;
                source_row.resolved_in_pass = Some(pass);
            }
        }

        Ok(ResolveOutcome::Resolved {
            destination,
            source,
        })
    }

    /// Adjudicates the resolve action for one target without mutating state.
    pub fn resolve_decision(&self, target: MsaaTargetId) -> ResolveDecision {
        let Some(row) = self.rows.get(&target) else {
            return ResolveDecision {
                target,
                sample_count: 0,
                resolved: false,
                action: ResolveAction::Unknown,
            };
        };
        let action = if self.subpass_depth != 0 {
            ResolveAction::BlockedBySubpasses {
                remaining: self.subpass_depth,
            }
        } else if row.sample_count == 1 && row.role == MsaaTargetRole::SingleSample {
            ResolveAction::NotMultisampled
        } else if row.resolved {
            ResolveAction::AlreadyResolved
        } else {
            ResolveAction::ReadyToResolve
        };
        ResolveDecision {
            target,
            sample_count: row.sample_count,
            resolved: row.resolved,
            action,
        }
    }

    /// Adjudicates the resolve action for every registered target in
    /// registration order.
    ///
    /// This is the linear `N`-target resolve adjudication used by the
    /// performance gate.
    pub fn resolve_decisions(&self) -> Vec<ResolveDecision> {
        self.order
            .iter()
            .map(|&target| self.resolve_decision(target))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::std_instead_of_core, clippy::std_instead_of_alloc)]

    use super::*;
    use std::hint::black_box;
    use std::println;
    use std::time::{Duration, Instant};

    fn usages() -> TextureUsages {
        TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING
    }

    fn target(value: u32) -> MsaaTargetId {
        MsaaTargetId::new(value)
    }

    fn pass(value: u64) -> PassId {
        PassId::new(value)
    }

    fn setup_resolved_pair(
        table: &mut MsaaResolveTable,
        allowed_usages: TextureUsages,
    ) -> (MsaaTargetId, MsaaTargetId) {
        let source = target(1);
        let destination = target(2);
        table
            .register_resolve_pair(source, 4, allowed_usages, destination, 1, allowed_usages)
            .unwrap();
        table.begin_pass(pass(1));
        table.begin_subpass();
        table.end_subpass().unwrap();
        table.resolve(destination).unwrap();
        (source, destination)
    }

    fn resolved_pair(table: &mut MsaaResolveTable) -> (MsaaTargetId, MsaaTargetId) {
        setup_resolved_pair(table, usages())
    }

    #[test]
    fn table_row_has_target_sample_count_resolved_and_allowed_usages() {
        let mut table = MsaaResolveTable::new();
        let row = table.register_target(target(7), 4, usages());
        assert_eq!(row.target, target(7));
        assert_eq!(row.sample_count, 4);
        assert!(!row.resolved);
        assert_eq!(row.allowed_usages, usages());
        assert_eq!(row.role, MsaaTargetRole::MultisampledSource);
        assert_eq!(table.len(), 1);
        assert_eq!(table.rows().count(), 1);
    }

    #[test]
    fn sample_count_one_is_unconstrained() {
        let mut table = MsaaResolveTable::new();
        let plain = target(10);
        table.register_target(
            plain,
            1,
            TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_SRC,
        );

        let outcome = table.resolve(plain).unwrap();
        assert_eq!(outcome, ResolveOutcome::NotMultisampled);
        assert!(!table.row(plain).unwrap().resolved);

        table
            .check_binding(plain, TargetUse::texture_sample(false))
            .unwrap();
        table
            .check_binding(plain, TargetUse::render_attachment())
            .unwrap();
        table.check_binding(plain, TargetUse::copy_from()).unwrap();

        let error = table
            .check_binding(plain, TargetUse::storage_write())
            .unwrap_err();
        assert!(matches!(
            error.kind,
            MsaaResolveErrorKind::UsageNotAllowed { .. }
        ));

        let mut pair_table = MsaaResolveTable::new();
        let error = pair_table
            .register_resolve_pair(target(1), 1, usages(), target(2), 1, usages())
            .unwrap_err();
        assert!(matches!(
            error.kind,
            MsaaResolveErrorKind::ResolveRequiresMultisampledSource {
                source_samples: 1,
                ..
            }
        ));
    }

    #[test]
    fn resolve_point_waits_for_all_subpasses() {
        let mut table = MsaaResolveTable::new();
        let source = target(1);
        let destination = target(2);
        table
            .register_resolve_pair(source, 4, usages(), destination, 1, usages())
            .unwrap();
        table.begin_pass(pass(1));

        table.begin_subpass();
        let error = table.resolve(destination).unwrap_err();
        assert!(matches!(
            error.kind,
            MsaaResolveErrorKind::SubpassesStillActive { remaining: 1, .. }
        ));

        table.begin_subpass();
        assert_eq!(table.subpass_depth(), 2);
        table.end_subpass().unwrap();
        let error = table.resolve(destination).unwrap_err();
        assert!(matches!(
            error.kind,
            MsaaResolveErrorKind::SubpassesStillActive { remaining: 1, .. }
        ));

        table.end_subpass().unwrap();
        assert!(table.all_subpasses_finished());
        let outcome = table.resolve(destination).unwrap();
        assert_eq!(
            outcome,
            ResolveOutcome::Resolved {
                destination,
                source: Some(source),
            }
        );

        let underflow = table.end_subpass().unwrap_err();
        assert!(matches!(
            underflow.kind,
            MsaaResolveErrorKind::SubpassUnderflow
        ));
    }

    #[test]
    fn resolving_twice_is_detected() {
        let mut table = MsaaResolveTable::new();
        let (source, destination) = resolved_pair(&mut table);

        let error = table.resolve(destination).unwrap_err();
        assert!(matches!(
            error.kind,
            MsaaResolveErrorKind::AlreadyResolved {
                target,
                resolve_count: 1,
                pass: resolved_pass,
            } if target == destination && resolved_pass == PassId::new(1)
        ));

        let error = table.resolve(source).unwrap_err();
        assert!(matches!(
            error.kind,
            MsaaResolveErrorKind::AlreadyResolved {
                target,
                resolve_count: 1,
                ..
            } if target == destination
        ));
        assert_eq!(table.row(destination).unwrap().resolve_count, 1);
        assert!(table.row(source).unwrap().resolved);
    }

    #[test]
    fn write_after_resolve_is_rejected() {
        let mut table = MsaaResolveTable::new();
        let write_usages = usages()
            | TextureUsages::STORAGE_BINDING
            | TextureUsages::COPY_DST
            | TextureUsages::COPY_SRC;
        let (_, destination) = setup_resolved_pair(&mut table, write_usages);

        table
            .check_binding(destination, TargetUse::texture_sample(false))
            .unwrap();

        for use_ in [
            TargetUse::render_attachment(),
            TargetUse::storage_write(),
            TargetUse::copy_to(),
        ] {
            let error = table.check_binding(destination, use_).unwrap_err();
            assert!(
                matches!(
                    error.kind,
                    MsaaResolveErrorKind::WriteAfterResolve {
                        target,
                        pass: write_pass
                    } if target == destination && write_pass == PassId::new(1)
                ),
                "expected WriteAfterResolve for {use_:?}, got {error}"
            );
        }

        let read = table.check_binding(destination, TargetUse::copy_from());
        assert!(read.is_ok());
    }

    #[test]
    fn cross_pass_sharing_tracks_resolve_lifecycle() {
        let mut table = MsaaResolveTable::new();
        let source = target(1);
        let destination = target(2);
        table
            .register_resolve_pair(source, 4, usages(), destination, 1, usages())
            .unwrap();

        table.begin_pass(pass(1));
        table.begin_subpass();
        table.end_subpass().unwrap();
        table.resolve(destination).unwrap();

        table.begin_pass(pass(2));
        table
            .check_binding(destination, TargetUse::texture_sample(false))
            .expect("the resolved target is shared with the post-processing pass");
        let error = table
            .check_binding(source, TargetUse::texture_sample(false))
            .unwrap_err();
        assert!(matches!(
            error.kind,
            MsaaResolveErrorKind::UnresolvedMultisampledBinding { .. }
        ));
        let error = table.resolve(destination).unwrap_err();
        assert!(matches!(
            error.kind,
            MsaaResolveErrorKind::AlreadyResolved { .. }
        ));

        table.begin_pass(pass(3));
        table
            .record_binding(destination, TargetUse::render_attachment())
            .expect("a new pass may render into the shared target again");
        assert!(!table.row(destination).unwrap().resolved);
        let error = table
            .check_binding(destination, TargetUse::texture_sample(false))
            .unwrap_err();
        assert!(matches!(
            error.kind,
            MsaaResolveErrorKind::ResolveOutputNotReady { .. }
        ));

        table.resolve(destination).unwrap();
        assert_eq!(table.row(destination).unwrap().resolve_count, 2);
        table
            .check_binding(destination, TargetUse::texture_sample(false))
            .unwrap();
    }

    #[test]
    fn unresolved_multisampled_target_cannot_be_ordinarily_sampled() {
        let mut table = MsaaResolveTable::new();
        let source = target(21);
        let destination = target(22);
        table
            .register_resolve_pair(source, 8, usages(), destination, 1, usages())
            .unwrap();

        let error = table
            .check_binding(source, TargetUse::texture_sample(false))
            .unwrap_err();
        match error.kind {
            MsaaResolveErrorKind::UnresolvedMultisampledBinding {
                target,
                sample_count,
                resolved,
            } => {
                assert_eq!(target, source);
                assert_eq!(sample_count, 8);
                assert!(!resolved);
            }
            other => panic!("unexpected error: {other:?}"),
        }

        table
            .check_binding(source, TargetUse::texture_sample(true))
            .expect("explicit multisampled textureLoad binding is supported");

        let error = table
            .check_binding(destination, TargetUse::texture_sample(false))
            .unwrap_err();
        assert!(matches!(
            error.kind,
            MsaaResolveErrorKind::ResolveOutputNotReady { .. }
        ));
    }

    #[test]
    fn usage_and_multisample_flags_are_validated_at_every_binding() {
        let mut table = MsaaResolveTable::new();
        let plain = target(31);
        table.register_target(plain, 1, TextureUsages::TEXTURE_BINDING);

        let error = table
            .check_binding(plain, TargetUse::render_attachment())
            .unwrap_err();
        assert!(matches!(
            error.kind,
            MsaaResolveErrorKind::UsageNotAllowed { .. }
        ));

        let error = table
            .check_binding(plain, TargetUse::texture_sample(true))
            .unwrap_err();
        assert!(matches!(
            error.kind,
            MsaaResolveErrorKind::MultisampleFlagMismatch {
                layout_multisampled: true,
                ..
            }
        ));

        let missing = table
            .check_binding(target(999), TargetUse::texture_sample(false))
            .unwrap_err();
        assert!(matches!(
            missing.kind,
            MsaaResolveErrorKind::UnknownTarget {
                target: MsaaTargetId(999)
            }
        ));
    }

    #[test]
    fn binding_chain_is_checked_entry_by_entry() {
        let mut table = MsaaResolveTable::new();
        let source = target(41);
        let destination = target(42);
        table
            .register_resolve_pair(
                source,
                4,
                usages() | TextureUsages::COPY_SRC,
                destination,
                1,
                usages() | TextureUsages::COPY_SRC,
            )
            .unwrap();
        table.begin_pass(pass(1));
        table.resolve(destination).unwrap();

        let chain = [
            (destination, TargetUse::texture_sample(false)),
            (destination, TargetUse::copy_from()),
            (source, TargetUse::texture_sample(true)),
        ];
        table.check_bindings(chain).unwrap();

        let bad_chain = [
            (destination, TargetUse::texture_sample(false)),
            (source, TargetUse::texture_sample(false)),
        ];
        let error = table.check_bindings(bad_chain).unwrap_err();
        assert!(matches!(
            error.kind,
            MsaaResolveErrorKind::UnresolvedMultisampledBinding {
                target: MsaaTargetId(41),
                ..
            }
        ));
    }

    #[test]
    fn resolve_pair_rejects_bad_sample_counts() {
        let mut table = MsaaResolveTable::new();
        let error = table
            .register_resolve_pair(target(1), 2, usages(), target(2), 4, usages())
            .unwrap_err();
        assert!(matches!(
            error.kind,
            MsaaResolveErrorKind::ResolveDestinationMustBeSingleSample {
                destination_samples: 4,
                ..
            }
        ));

        table.register_target(target(3), 4, usages());
        let error = table.link_resolve(target(3), target(99)).unwrap_err();
        assert!(matches!(
            error.kind,
            MsaaResolveErrorKind::UnknownTarget {
                target: MsaaTargetId(99)
            }
        ));
    }

    #[test]
    fn resolve_decisions_for_1000_targets_stay_within_one_millisecond() {
        const TARGET_COUNT: usize = 1_000;
        const BUDGET: Duration = Duration::from_millis(1);

        let mut table = MsaaResolveTable::with_capacity(TARGET_COUNT);
        for index in 0..TARGET_COUNT {
            let sample_count = if index % 4 == 0 { 4 } else { 1 };
            table.register_target(MsaaTargetId::new(index as u32), sample_count, usages());
        }
        assert_eq!(table.len(), TARGET_COUNT);

        for _ in 0..20 {
            black_box(table.resolve_decisions());
        }

        let mut samples = Vec::with_capacity(30);
        for _ in 0..30 {
            let start = Instant::now();
            let decisions = table.resolve_decisions();
            black_box(&decisions);
            samples.push(start.elapsed());
        }
        samples.sort();
        let best = samples[0];
        let median = samples[15];
        println!(
            "resolve decisions for {TARGET_COUNT} targets: best={best:?} median={median:?} \
             budget=1ms"
        );

        if cfg!(debug_assertions) {
            assert!(
                best < Duration::from_millis(10),
                "debug resolve adjudication for {TARGET_COUNT} targets took {best:?}"
            );
        } else {
            assert!(
                best <= BUDGET,
                "resolve adjudication for {TARGET_COUNT} targets took {best:?}, exceeding 1ms"
            );
            assert!(
                median <= BUDGET,
                "median resolve adjudication for {TARGET_COUNT} targets took {median:?}, exceeding 1ms"
            );
        }
    }
}
