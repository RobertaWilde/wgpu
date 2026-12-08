use std::process::ExitCode;

use particle_statistics::benchmark::benchmark;
use particle_statistics::stats::{generate_particles, Distribution, ParticleStats};
use particle_statistics::verification::run_check;

fn print_help() {
    println!("wgpu deterministic particle-statistics checker");
    println!();
    println!("USAGE:");
    println!("  particle_statistics check [particles] [repetitions] [--bench]");
    println!("  particle_statistics bench [particles] [iterations]");
    println!("  particle_statistics help");
    println!();
    println!("check exits with status 1 when repeated runs diverge or counts are lost.");
    println!("bench exits with status 1 when deterministic time exceeds 1.1x the naive baseline.");
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().collect();
    let command = arguments.get(1).map(String::as_str).unwrap_or("check");

    match command {
        "check" => {
            let mut positional = arguments.iter().skip(2);
            let particle_count = positional
                .next()
                .and_then(|value| value.parse().ok())
                .unwrap_or(1_000_000);
            let repetitions = positional
                .next()
                .and_then(|value| value.parse().ok())
                .unwrap_or(6);
            let measure_performance = arguments.iter().any(|argument| argument == "--bench");
            let report = run_check(particle_count, repetitions, measure_performance);
            println!("{report}");
            if report.passes()
                && report
                    .performance
                    .as_ref()
                    .is_none_or(|performance| performance.passes_budget())
            {
                ExitCode::SUCCESS
            } else {
                eprintln!("particle statistics acceptance gate failed");
                ExitCode::FAILURE
            }
        }
        "bench" => {
            let particle_count = arguments
                .get(2)
                .and_then(|value| value.parse().ok())
                .unwrap_or(1_000_000);
            let iterations = arguments
                .get(3)
                .and_then(|value| value.parse().ok())
                .unwrap_or(16);
            let particles =
                generate_particles(particle_count, 0x5eed_5eed_5eed_5eed, Distribution::Spread);
            let Some(gpu) = ParticleStats::new(&particles) else {
                eprintln!("failed to create a wgpu adapter/device");
                return ExitCode::FAILURE;
            };
            let report = benchmark(&gpu, iterations);
            println!(
                "particles={} iterations={} measured_with_timestamps={}",
                particle_count, report.iterations, report.measured_with_timestamps
            );
            println!(
                "baseline_ns_per_run={:.3}",
                report.baseline_ns
            );
            println!(
                "deterministic_ns_per_run={:.3}",
                report.deterministic_ns
            );
            println!("deterministic_over_baseline_ratio={:.4}", report.ratio());
            if report.passes_budget() {
                println!("result: PASS (<= 1.1x baseline)");
                ExitCode::SUCCESS
            } else {
                println!("result: FAIL (> 1.1x baseline)");
                ExitCode::FAILURE
            }
        }
        "help" | "-h" | "--help" => {
            print_help();
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("unknown command: {other}");
            print_help();
            ExitCode::FAILURE
        }
    }
}
