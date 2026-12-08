use std::process::ExitCode;

use large_world_precision::verification::{benchmark_preparation, run_check};

fn print_help() {
    println!("wgpu large-world precision checker");
    println!();
    println!("USAGE:");
    println!("  large_world_precision check");
    println!("  large_world_precision bench [frames] [draw_calls]");
    println!("  large_world_precision help");
    println!();
    println!("The check command exits with status 1 when the pixel or drift gates fail.");
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().collect();
    let command = arguments.get(1).map(String::as_str).unwrap_or("check");

    match command {
        "check" => {
            let report = run_check();
            println!("{report}");
            if report.passes() {
                ExitCode::SUCCESS
            } else {
                eprintln!("large-world precision acceptance gate failed");
                ExitCode::FAILURE
            }
        }
        "bench" => {
            let frames = arguments
                .get(2)
                .and_then(|value| value.parse().ok())
                .unwrap_or(2_000);
            let draw_calls = arguments
                .get(3)
                .and_then(|value| value.parse().ok())
                .unwrap_or(10_000);
            let benchmark = benchmark_preparation(frames, draw_calls);
            println!(
                "frames={} draw_calls={} measured_cpu_frame_preparation",
                benchmark.frames, benchmark.draw_calls
            );
            println!(
                "naive_ns_per_frame={:.3}",
                benchmark.naive_nanoseconds_per_frame
            );
            println!(
                "camera_relative_ns_per_frame={:.3}",
                benchmark.precise_nanoseconds_per_frame
            );
            println!(
                "camera_relative_over_naive_ratio={:.4}",
                benchmark.precise_over_naive_ratio
            );
            ExitCode::SUCCESS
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
