use resource_description_loader::verification::run_verification;

fn main() {
    match run_verification() {
        Ok(report) => {
            println!("{}", report.render());
            println!("RESOURCE_LOADER_VERIFICATION_OK");
        }
        Err(error) => {
            eprintln!("RESOURCE_LOADER_VERIFICATION_ERROR: {error}");
            std::process::exit(1);
        }
    }
}
