use bytemuck::Zeroable;

use crate::benchmark::{benchmark, BenchmarkReport};
use crate::stats::{
    expected_stats, generate_particles, Distribution, ParticleStats, Stats, BIN_COUNT,
};

#[derive(Clone, Debug)]
pub struct CheckReport {
    pub adapter_info: String,
    pub particle_count: u32,
    pub deterministic_runs: u32,
    pub naive_runs: u32,
    pub first_stats: Stats,
    pub expected: ExpectedReport,
    pub naive_unique_sums: usize,
    pub single_bin_hi: u32,
    pub performance: Option<BenchmarkReport>,
    pub errors: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct ExpectedReport {
    pub total_count: u64,
    pub total_weight: u64,
}

impl CheckReport {
    pub fn passes(&self) -> bool {
        self.errors.is_empty()
    }
}

impl std::fmt::Display for CheckReport {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(formatter, "adapter: {}", self.adapter_info)?;
        writeln!(
            formatter,
            "particles: {} | deterministic runs: {} | naive runs: {}",
            self.particle_count, self.deterministic_runs, self.naive_runs
        )?;
        writeln!(
            formatter,
            "total count: {} (expected {})",
            self.first_stats.total_count(),
            self.expected.total_count
        )?;
        writeln!(
            formatter,
            "total fixed-point weight: {} (expected {})",
            (0..BIN_COUNT).map(|bin| self.first_stats.sum(bin)).sum::<u64>(),
            self.expected.total_weight
        )?;
        writeln!(
            formatter,
            "single-bin high word: {} (must be non-zero for 1M particles)",
            self.single_bin_hi
        )?;
        writeln!(
            formatter,
            "distinct naive f32 sum results: {}",
            self.naive_unique_sums
        )?;
        if let Some(performance) = &self.performance {
            writeln!(
                formatter,
                "performance: baseline {:.3} ms | deterministic {:.3} ms | ratio {:.4} ({} timestamp)",
                performance.baseline_ns / 1_000_000.0,
                performance.deterministic_ns / 1_000_000.0,
                performance.ratio(),
                if performance.measured_with_timestamps {
                    "GPU"
                } else {
                    "wall-clock"
                }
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

pub fn run_check(particle_count: u32, repetitions: u32, measure_performance: bool) -> CheckReport {
    let mut errors = Vec::new();
    let spread = generate_particles(particle_count, 0x5eed_5eed_5eed_5eed, Distribution::Spread);
    let expected = expected_stats(&spread);

    let Some(gpu) = ParticleStats::new(&spread) else {
        return CheckReport {
            adapter_info: "no compatible adapter".into(),
            particle_count,
            deterministic_runs: 0,
            naive_runs: 0,
            first_stats: Stats::zeroed(),
            expected: ExpectedReport {
                total_count: expected.total_count(),
                total_weight: expected.sums.iter().sum(),
            },
            naive_unique_sums: 0,
            single_bin_hi: 0,
            performance: None,
            errors: vec!["failed to create a wgpu adapter/device".into()],
        };
    };

    let first_stats = gpu.run_deterministic();
    check_against_reference(&first_stats, &expected, &mut errors);
    if first_stats.total_count() != u64::from(particle_count) {
        errors.push(format!(
            "total count {} does not equal particle count {}",
            first_stats.total_count(),
            particle_count
        ));
    }

    for run in 1..repetitions {
        let stats = gpu.run_deterministic();
        if stats != first_stats {
            errors.push(format!(
                "deterministic run {} differs from run 0",
                run + 1
            ));
        }
        check_against_reference(&stats, &expected, &mut errors);
    }

    let single_bin =
        generate_particles(particle_count, 0x5eed_5eed_5eed_5eed, Distribution::SingleBin);
    let single_bin_expected = expected_stats(&single_bin);
    gpu.overwrite_particles(&single_bin);
    let single_bin_stats = gpu.run_deterministic();
    check_against_reference(&single_bin_stats, &single_bin_expected, &mut errors);
    let single_bin_hi = single_bin_stats.sum_hi[0];
    if single_bin_hi == 0 {
        errors.push("single-bin 1M-particle sum did not exercise the high word".into());
    }

    gpu.overwrite_particles(&spread);
    let mut unique_naive_sums = std::collections::BTreeSet::new();
    for _ in 0..repetitions.min(4) {
        let naive = gpu.run_naive();
        if naive.total_count() != u64::from(particle_count) {
            errors.push(format!(
                "naive count {} does not equal particle count {}",
                naive.total_count(),
                particle_count
            ));
        }
        for bin in 0..BIN_COUNT {
            if naive.counts[bin] != expected.counts[bin] {
                errors.push(format!(
                    "naive count for bin {bin} is {}, expected {}",
                    naive.counts[bin], expected.counts[bin]
                ));
            }
        }
        unique_naive_sums.insert(naive.sum_bits());
    }

    let performance = measure_performance.then(|| benchmark(&gpu, 12));

    CheckReport {
        adapter_info: format!(
            "{} ({:?}, {:?})",
            gpu.adapter_info.name, gpu.adapter_info.backend, gpu.adapter_info.device_type
        ),
        particle_count,
        deterministic_runs: repetitions.max(1),
        naive_runs: repetitions.min(4),
        first_stats,
        expected: ExpectedReport {
            total_count: expected.total_count(),
            total_weight: expected.sums.iter().sum(),
        },
        naive_unique_sums: unique_naive_sums.len(),
        single_bin_hi,
        performance,
        errors,
    }
}

fn check_against_reference(
    stats: &Stats,
    expected: &crate::stats::ExpectedStats,
    errors: &mut Vec<String>,
) {
    for bin in 0..BIN_COUNT {
        if stats.counts[bin] != expected.counts[bin] {
            errors.push(format!(
                "count for bin {bin} is {}, expected {}",
                stats.counts[bin], expected.counts[bin]
            ));
        }
        if stats.sum(bin) != expected.sums[bin] {
            errors.push(format!(
                "fixed-point sum for bin {bin} is {}, expected {}",
                stats.sum(bin),
                expected.sums[bin]
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_gpu_runs_are_bit_identical() {
        let Some(gpu) = ParticleStats::new(&generate_particles(
            4096,
            0x1234_5678,
            Distribution::Spread,
        )) else {
            eprintln!("skipping GPU determinism test: no compatible adapter");
            return;
        };
        let first = gpu.run_deterministic();
        for _ in 0..5 {
            assert_eq!(gpu.run_deterministic(), first);
        }
    }

    #[test]
    fn one_million_particle_gpu_run_loses_nothing() {
        let particles = generate_particles(1_000_000, 0xabcd, Distribution::Spread);
        let expected = expected_stats(&particles);
        let Some(gpu) = ParticleStats::new(&particles) else {
            eprintln!("skipping 1M GPU check: no compatible adapter");
            return;
        };
        let stats = gpu.run_deterministic();
        for bin in 0..BIN_COUNT {
            assert_eq!(stats.counts[bin], expected.counts[bin]);
            assert_eq!(stats.sum(bin), expected.sums[bin]);
        }
        assert_eq!(stats.total_count(), 1_000_000);
    }

    #[test]
    fn one_million_particles_in_one_bin_do_not_overflow() {
        let particles = generate_particles(1_000_000, 0xabcd, Distribution::SingleBin);
        let expected = expected_stats(&particles);
        assert!(expected.sums[0] > u64::from(u32::MAX));
        let Some(gpu) = ParticleStats::new(&particles) else {
            eprintln!("skipping 1M single-bin GPU check: no compatible adapter");
            return;
        };
        let stats = gpu.run_deterministic();
        assert_eq!(stats.counts[0], 1_000_000);
        assert_eq!(stats.sum(0), expected.sums[0]);
        assert_ne!(stats.sum_hi[0], 0);
    }
}
