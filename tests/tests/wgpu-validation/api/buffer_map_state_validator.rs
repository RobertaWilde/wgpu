use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::Arc;
use std::sync::Barrier;

use wgpu::util::{
    BufferMapAccess, BufferMapState, BufferMapStateError, BufferMapStateTable,
    BufferMapStateValidator, BufferMapViewLease,
};

#[test]
fn public_validator_tracks_unmapped_mapping_mapped_and_duplicate() {
    let validator = BufferMapStateValidator::new(128);
    assert_eq!(validator.state(), BufferMapState::Unmapped);

    let ticket = validator.begin_map(BufferMapAccess::Read, 0..128).unwrap();
    assert_eq!(validator.state(), BufferMapState::Mapping);
    assert!(matches!(
        validator.begin_map(BufferMapAccess::Read, 0..128),
        Err(BufferMapStateError::DuplicateMapping { .. })
    ));

    validator.complete_map(ticket).unwrap();
    assert_eq!(validator.state(), BufferMapState::Mapped);
    assert!(matches!(
        validator.begin_map(BufferMapAccess::Write, 0..128),
        Err(BufferMapStateError::DuplicateMapping {
            current: wgpu::util::BufferMapPhase::Mapped,
            ..
        })
    ));

    let view =
        BufferMapViewLease::acquire(validator.clone(), BufferMapAccess::Read, 16, 32).unwrap();
    assert_eq!(view.token().generation(), validator.generation());
    drop(view);
    assert_eq!(validator.view_count(), 0);

    let report = validator.release_mapping();
    assert_eq!(report.invalidated_views, 0);
    assert_eq!(validator.state(), BufferMapState::Unmapped);
}

#[test]
fn public_table_rejects_oob_forged_keys_and_excess_entries() {
    let table = BufferMapStateTable::with_capacity(3).unwrap();
    let first = table.register(1, 64).unwrap();
    let second = table.register(2, 64).unwrap();
    let third = table.register(3, 64).unwrap();

    assert!(matches!(
        first.begin_map(BufferMapAccess::Read, 0..65),
        Err(BufferMapStateError::OutOfBounds { .. })
    ));
    assert!(matches!(
        table.register(4, 64),
        Err(BufferMapStateError::StateTableFull { capacity: 3 })
    ));
    assert!(matches!(
        table.begin_map(42, BufferMapAccess::Read, 0..1),
        Err(BufferMapStateError::UnknownBuffer { key: 42 })
    ));

    table.unregister(2).unwrap();
    let replacement = table.register(2, 64).unwrap();
    assert!(!Arc::ptr_eq(&replacement, &second));
    assert!(table
        .get(3)
        .is_some_and(|value| Arc::ptr_eq(&value, &third)));
    assert_eq!(table.len(), 3);
}

#[test]
fn stale_mapping_generation_cannot_publish_previous_readback() {
    let validator = BufferMapStateValidator::new(4);
    let previous = validator.begin_map(BufferMapAccess::Read, 0..4).unwrap();
    validator.complete_map(previous).unwrap();
    let previous_view = validator
        .register_view(BufferMapAccess::Read, 0, 4)
        .unwrap();
    validator.release_mapping();
    validator.release_view(previous_view);

    let current = validator.begin_map(BufferMapAccess::Write, 0..4).unwrap();
    assert!(matches!(
        validator.complete_map(previous),
        Err(BufferMapStateError::StaleGeneration { .. })
    ));
    validator.complete_map(current).unwrap();

    let current_view = validator
        .register_view(BufferMapAccess::Write, 0, 4)
        .unwrap();
    assert_eq!(current_view.generation(), validator.generation());
    validator.release_view(current_view);
}

#[test]
fn one_hundred_threads_use_same_table_without_duplicate_registration() {
    const THREADS: usize = 100;
    const KEY: u64 = 76_675;

    let table = Arc::new(BufferMapStateTable::with_capacity(1).unwrap());
    let barrier = Arc::new(Barrier::new(THREADS));
    let successes = Arc::new(AtomicUsize::new(0));
    let shared_validator = table.register(KEY, 256).unwrap();
    let ticket = shared_validator
        .begin_map(BufferMapAccess::Read, 0..256)
        .unwrap();
    shared_validator.complete_map(ticket).unwrap();

    let mut handles = Vec::new();
    for _ in 0..THREADS {
        let table = Arc::clone(&table);
        let barrier = Arc::clone(&barrier);
        let successes = Arc::clone(&successes);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            let validator = table.register(KEY, 256).unwrap();
            successes.fetch_add(1, SeqCst);
            for _ in 0..100 {
                let lease = BufferMapViewLease::acquire(
                    Arc::clone(&validator),
                    BufferMapAccess::Read,
                    0,
                    256,
                )
                .unwrap();
                std::hint::black_box(lease.token());
            }
        }));
    }

    for handle in handles {
        handle.join().unwrap();
    }

    assert_eq!(successes.load(SeqCst), THREADS);
    assert_eq!(table.len(), 1);
    assert_eq!(table.get(KEY).unwrap().view_count(), 0);
}
