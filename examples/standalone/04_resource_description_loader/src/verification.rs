use std::sync::Arc;
use std::time::Instant;

use crate::descriptor::{ResourceDescription, sample_description, varied_description};
use crate::gpu::{
    GpuContext, LoaderError, ResourceLoader, corners_match_clear, count_logical_color, image_hash,
    load_direct, quantized_color, render_resource,
};

pub const REPEAT_LOADS: u32 = 512;
pub const BENCH_ROUNDS: u32 = 5;
pub const BENCH_ITEMS: u32 = 32;
pub const WARM_LOADS: u32 = 1_000;
const MIN_FILL_PIXELS: usize = 80;
const RSS_GROWTH_LIMIT_KIB: i64 = 64 * 1024;

#[derive(Debug, Clone)]
pub struct VerificationReport {
    pub adapter_name: String,
    pub backend: String,
    pub first_image_hash: u64,
    pub second_image_hash: u64,
    pub two_loads_pixels_identical: bool,
    pub independent_load_pixels_identical: bool,
    pub changed_description_render_differs: bool,
    pub clear_corners_match_description: bool,
    pub fill_pixel_count: usize,
    pub changed_fill_pixel_count: usize,
    pub repeated_loads: u32,
    pub cache_entries_after_repeats: usize,
    pub cache_hits_after_repeats: u64,
    pub tracked_vertex_bytes: u64,
    pub rss_before_kib: i64,
    pub rss_after_kib: i64,
    pub rss_growth_kib: i64,
    pub baseline_median_ns: u128,
    pub loader_median_ns: u128,
    pub warm_cache_median_ns: u128,
    pub time_ratio: f64,
    pub correctness_gate: bool,
    pub memory_gate: bool,
    pub performance_gate: bool,
    pub passed: bool,
}

impl VerificationReport {
    pub fn render(&self) -> String {
        format!(
            "Resource description loader verification\n\
             adapter: {} ({})\n\
             pixels: first={:#018x} second={:#018x} identical={}\n\
             independent load identical: {}\n\
             changed description differs: {}\n\
             description fidelity: clear_corners={} fill_pixels={} changed_fill_pixels={}\n\
             repeat loads: count={} cache_entries={} cache_hits={} tracked_vertex_bytes={}\n\
             RSS KiB: before={} after={} growth={}\n\
             timing median ns: baseline_full_load={} deterministic_loader_cold={} warm_cache={}\n\
             time ratio deterministic/baseline={:.4} (limit 1.1000)\n\
             gates: correctness={} memory={} performance={}\n\
             VERIFICATION_{}",
            self.adapter_name,
            self.backend,
            self.first_image_hash,
            self.second_image_hash,
            self.two_loads_pixels_identical,
            self.independent_load_pixels_identical,
            self.changed_description_render_differs,
            self.clear_corners_match_description,
            self.fill_pixel_count,
            self.changed_fill_pixel_count,
            self.repeated_loads,
            self.cache_entries_after_repeats,
            self.cache_hits_after_repeats,
            self.tracked_vertex_bytes,
            self.rss_before_kib,
            self.rss_after_kib,
            self.rss_growth_kib,
            self.baseline_median_ns,
            self.loader_median_ns,
            self.warm_cache_median_ns,
            self.time_ratio,
            self.correctness_gate,
            self.memory_gate,
            self.performance_gate,
            if self.passed { "PASS" } else { "FAIL" },
        )
    }
}

#[derive(Debug)]
pub enum VerificationError {
    Gpu(LoaderError),
    Assertion(String),
}

impl std::fmt::Display for VerificationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gpu(error) => write!(f, "{error}"),
            Self::Assertion(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for VerificationError {}

impl From<LoaderError> for VerificationError {
    fn from(value: LoaderError) -> Self {
        Self::Gpu(value)
    }
}

pub fn run_verification() -> Result<VerificationReport, VerificationError> {
    let context = GpuContext::new()?;
    let shared_context = context.clone();
    let description = sample_description();

    let mut loader = ResourceLoader::new(context);
    let first = loader.load(&description)?;
    let second = loader.load(&description)?;
    if !Arc::ptr_eq(&first, &second) {
        return Err(VerificationError::Assertion(
            "repeated load did not return the cached prepared resource".into(),
        ));
    }

    let first_image = render_resource(loader.context(), &first)?;
    let second_image = render_resource(loader.context(), &second)?;
    let first_hash = image_hash(&first_image);
    let second_hash = image_hash(&second_image);
    let two_loads_pixels_identical = first_image.pixels == second_image.pixels;
    assert_eq!(first_image.width, description.width);
    assert_eq!(first_image.height, description.height);
    assert_eq!(
        first_image.pixels.len(),
        (description.width * description.height * 4) as usize
    );

    let fill_color = quantized_color(description.vertices[0].color);
    let all_vertices_use_one_fill = description
        .vertices
        .iter()
        .all(|vertex| vertex.color == description.vertices[0].color);
    if !all_vertices_use_one_fill {
        return Err(VerificationError::Assertion(
            "sample description must use one fill color for exact pixel counting".into(),
        ));
    }
    let fill_pixel_count = count_logical_color(&first_image, fill_color);
    let clear_corners_match_description = corners_match_clear(&first_image, &description);

    let mut independent_loader = ResourceLoader::new(shared_context.clone());
    let independent = independent_loader.load(&description)?;
    if Arc::ptr_eq(&first, &independent) {
        return Err(VerificationError::Assertion(
            "independent loader unexpectedly shared an Arc with the first loader".into(),
        ));
    }
    let independent_image = render_resource(&shared_context, &independent)?;
    let independent_load_pixels_identical = independent_image.pixels == first_image.pixels;

    let mut changed = description.clone();
    changed.resource_id += 1;
    let changed_fill = [0.25_f32, 0.75, 0.125, 1.0];
    for vertex in &mut changed.vertices {
        vertex.color = changed_fill;
    }
    let changed_loaded = loader.load(&changed)?;
    let changed_image = render_resource(loader.context(), &changed_loaded)?;
    let changed_description_render_differs = changed_image.pixels != first_image.pixels;
    let changed_fill_pixel_count =
        count_logical_color(&changed_image, quantized_color(changed_fill));

    let correctness_gate = two_loads_pixels_identical
        && independent_load_pixels_identical
        && changed_description_render_differs
        && clear_corners_match_description
        && fill_pixel_count >= MIN_FILL_PIXELS
        && changed_fill_pixel_count >= MIN_FILL_PIXELS;
    if !correctness_gate {
        return Err(VerificationError::Assertion(format!(
            "correctness gate failed: identical={two_loads_pixels_identical}, independent={independent_load_pixels_identical}, changed_differs={changed_description_render_differs}, clear={clear_corners_match_description}, fill={fill_pixel_count}, changed_fill={changed_fill_pixel_count}"
        )));
    }

    let mut memory_loader = ResourceLoader::new(shared_context.clone());
    let memory_first = memory_loader.load(&description)?;
    let before_stats = memory_loader.stats();
    let rss_before_kib = read_rss_kib();
    let mut retained_loads = Vec::with_capacity(REPEAT_LOADS as usize);
    for _ in 0..REPEAT_LOADS {
        let repeated = memory_loader.load(&description)?;
        if !Arc::ptr_eq(&memory_first, &repeated) {
            return Err(VerificationError::Assertion(
                "memory repeat load changed the cached resource identity".into(),
            ));
        }
        retained_loads.push(repeated);
    }
    assert_eq!(retained_loads.len(), REPEAT_LOADS as usize);
    assert!(
        retained_loads
            .iter()
            .all(|repeated| Arc::ptr_eq(repeated, &memory_first))
    );
    let after_stats = memory_loader.stats();
    let rss_after_kib = read_rss_kib();
    let rss_growth_kib = rss_after_kib.saturating_sub(rss_before_kib);
    let memory_gate = after_stats.cached_entries == 1
        && after_stats.cache_misses == 1
        && after_stats.cache_hits == u64::from(REPEAT_LOADS)
        && after_stats.tracked_vertex_bytes == before_stats.tracked_vertex_bytes
        && after_stats.canonical_bytes == before_stats.canonical_bytes
        && rss_growth_kib <= RSS_GROWTH_LIMIT_KIB;
    if !memory_gate {
        return Err(VerificationError::Assertion(format!(
            "memory gate failed: before={before_stats:?}, after={after_stats:?}, rss_growth={rss_growth_kib} KiB"
        )));
    }
    drop(retained_loads);

    let descriptors: Vec<ResourceDescription> = (0..BENCH_ITEMS).map(varied_description).collect();
    let mut baseline_rounds = Vec::with_capacity(BENCH_ROUNDS as usize);
    for _ in 0..BENCH_ROUNDS {
        let start = Instant::now();
        for descriptor in &descriptors {
            let direct = load_direct(&shared_context, descriptor)?;
            drop(direct);
        }
        baseline_rounds.push(start.elapsed().as_nanos());
    }

    let mut loader_rounds = Vec::with_capacity(BENCH_ROUNDS as usize);
    for _ in 0..BENCH_ROUNDS {
        let mut benchmark_loader = ResourceLoader::new(shared_context.clone());
        let start = Instant::now();
        for descriptor in &descriptors {
            let loaded = benchmark_loader.load(descriptor)?;
            drop(loaded);
        }
        loader_rounds.push(start.elapsed().as_nanos());
    }

    let baseline_median_ns = median_ns(&baseline_rounds);
    let loader_median_ns = median_ns(&loader_rounds);
    let time_ratio = loader_median_ns as f64 / baseline_median_ns as f64;
    let performance_gate = loader_median_ns * 10 <= baseline_median_ns * 11;
    if !performance_gate {
        return Err(VerificationError::Assertion(format!(
            "performance gate failed: loader median {loader_median_ns} ns > 1.10 * baseline median {baseline_median_ns} ns"
        )));
    }

    let mut warm_loader = ResourceLoader::new(shared_context.clone());
    let warm_first = warm_loader.load(&description)?;
    let mut warm_times = Vec::with_capacity(WARM_LOADS as usize);
    for _ in 0..WARM_LOADS {
        let start = Instant::now();
        let repeated = warm_loader.load(&description)?;
        warm_times.push(start.elapsed().as_nanos());
        drop(repeated);
    }
    drop(warm_first);
    let warm_cache_median_ns = median_ns(&warm_times);

    Ok(VerificationReport {
        adapter_name: shared_context.adapter_name.clone(),
        backend: shared_context.backend.clone(),
        first_image_hash: first_hash,
        second_image_hash: second_hash,
        two_loads_pixels_identical,
        independent_load_pixels_identical,
        changed_description_render_differs,
        clear_corners_match_description,
        fill_pixel_count,
        changed_fill_pixel_count,
        repeated_loads: REPEAT_LOADS,
        cache_entries_after_repeats: after_stats.cached_entries,
        cache_hits_after_repeats: after_stats.cache_hits,
        tracked_vertex_bytes: after_stats.tracked_vertex_bytes,
        rss_before_kib,
        rss_after_kib,
        rss_growth_kib,
        baseline_median_ns,
        loader_median_ns,
        warm_cache_median_ns,
        time_ratio,
        correctness_gate,
        memory_gate,
        performance_gate,
        passed: true,
    })
}

fn median_ns(values: &[u128]) -> u128 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    sorted[sorted.len() / 2]
}

fn read_rss_kib() -> i64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(value) = line.strip_prefix("VmRSS:") {
            let digits: String = value
                .trim()
                .chars()
                .take_while(|character| character.is_ascii_digit())
                .collect();
            if let Ok(kib) = digits.parse::<i64>() {
                return kib;
            }
        }
    }
    0
}
