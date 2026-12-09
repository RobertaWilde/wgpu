use std::process::ExitCode;

use overlay_color_validation::verification::{benchmark, run_check};

fn print_help() {
    println!("wgpu overlay color validation checker");
    println!();
    println!("USAGE:");
    println!("  overlay_color_validation check [iterations] [--bench]");
    println!("  overlay_color_validation bench [iterations]");
    println!("  overlay_color_validation help");
    println!();
    println!(
        "check exits with status 1 when compositing, rejection, stability, or thread gates fail."
    );
    println!("bench exits with status 1 when validated frame cost exceeds 1.1x the baseline.");
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().collect();
    let command = arguments.get(1).map(String::as_str).unwrap_or("check");

    match command {
        "check" => {
            let iterations = arguments
                .get(2)
                .and_then(|value| value.parse().ok())
                .unwrap_or(200_000);
            let measure_performance = arguments.iter().any(|argument| argument == "--bench");
            let report = run_check(iterations, measure_performance);
            println!("{report}");
            if report.passes()
                && report
                    .performance
                    .as_ref()
                    .is_none_or(|performance| performance.passes_budget())
            {
                ExitCode::SUCCESS
            } else {
                eprintln!("overlay color validation acceptance gate failed");
                ExitCode::FAILURE
            }
        }
        "bench" => {
            let iterations = arguments
                .get(2)
                .and_then(|value| value.parse().ok())
                .unwrap_or(500_000);
            let report = benchmark(iterations);
            println!("layers=10 iterations={}", report.iterations);
            println!("unvalidated_ns_per_frame={:.3}", report.unvalidated_ns);
            println!("validated_ns_per_frame={:.3}", report.validated_ns);
            println!("validated_over_unvalidated_ratio={:.4}", report.ratio());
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
