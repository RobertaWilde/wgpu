use resource_description_loader::cache::DescriptionCache;
use resource_description_loader::descriptor::{
    DescriptorError, OutputFormat, Vertex, sample_description, varied_description,
};
use resource_description_loader::verification::run_verification;
use std::sync::Arc;

#[test]
fn same_input_has_canonical_result_and_hash() {
    let first = sample_description();
    let second = sample_description();

    assert_eq!(first, second);
    assert_eq!(
        first.canonical_bytes().unwrap(),
        second.canonical_bytes().unwrap()
    );
    assert_eq!(
        first.content_hash().unwrap(),
        second.content_hash().unwrap()
    );
}

#[test]
fn every_semantic_field_changes_canonical_key() {
    let base = sample_description();
    let base_bytes = base.canonical_bytes().unwrap();

    let mut changed_id = base.clone();
    changed_id.resource_id += 1;
    assert_ne!(changed_id.canonical_bytes().unwrap(), base_bytes);

    let mut changed_size = base.clone();
    changed_size.width = 65;
    assert_ne!(changed_size.canonical_bytes().unwrap(), base_bytes);

    let mut changed_format = base.clone();
    changed_format.format = OutputFormat::Bgra8Unorm;
    assert_ne!(changed_format.canonical_bytes().unwrap(), base_bytes);

    let mut changed_clear = base.clone();
    changed_clear.clear_color[0] = 0.25;
    assert_ne!(changed_clear.canonical_bytes().unwrap(), base_bytes);

    let mut changed_vertex = base.clone();
    changed_vertex.vertices[0].color[1] = 0.75;
    assert_ne!(changed_vertex.canonical_bytes().unwrap(), base_bytes);
}

#[test]
fn invalid_descriptions_are_rejected_without_panicking() {
    let mut unsupported_version = sample_description();
    unsupported_version.schema_version = 2;
    assert!(matches!(
        unsupported_version.validate(),
        Err(DescriptorError::UnsupportedVersion(2))
    ));

    let mut bad_dimension = sample_description();
    bad_dimension.width = 0;
    assert!(matches!(
        bad_dimension.validate(),
        Err(DescriptorError::InvalidDimension { field: "width", .. })
    ));

    let mut nan_color = sample_description();
    nan_color.clear_color[3] = f32::NAN;
    assert!(matches!(
        nan_color.validate(),
        Err(DescriptorError::InvalidColor {
            field: "clear_color"
        })
    ));

    let mut out_of_range_vertex = sample_description();
    out_of_range_vertex.vertices[0].position[0] = 2.0;
    assert!(matches!(
        out_of_range_vertex.validate(),
        Err(DescriptorError::InvalidVertex { .. })
    ));

    let mut wrong_count = sample_description();
    wrong_count.vertices.pop();
    assert!(matches!(
        wrong_count.validate(),
        Err(DescriptorError::VertexCountNotTriangleMultiple(2))
    ));

    assert_eq!(
        OutputFormat::from_u8(9),
        Err(DescriptorError::InvalidFormat(9))
    );
}

#[test]
fn cache_returns_same_prepared_value_for_equal_description() {
    let mut cache: DescriptionCache<u64> = DescriptionCache::new();
    let description = varied_description(3);

    cache.insert(description.clone(), Arc::new(42));
    let first = cache.get(&description).expect("cached value");
    let second = cache.get(&description).expect("cached value");
    assert_eq!(*first, 42);
    assert!(Arc::ptr_eq(&first, &second));

    let other = varied_description(4);
    assert!(cache.get(&other).is_none());
    assert_eq!(cache.stats().entries, 1);
}

#[test]
fn vertex_layout_matches_repr_c_size() {
    assert_eq!(std::mem::size_of::<Vertex>(), 28);
    assert_eq!(std::mem::align_of::<Vertex>(), 4);
}

#[test]
fn gpu_two_loads_pixels_memory_and_time_gates_pass() {
    let report = run_verification().expect("full resource loader verification");
    assert!(report.passed, "{report:#?}");
    assert!(report.two_loads_pixels_identical);
    assert!(report.independent_load_pixels_identical);
    assert!(report.memory_gate);
    assert!(report.performance_gate);
    assert!(report.time_ratio <= 1.10);
}
