use std::env;

fn main() {
    // the two lines of BLAS.md, behind the feature
    if env::var_os("CARGO_FEATURE_RPATH").is_some()
        && let Ok(dir) = env::var("DEP_FASTLCA_BLAS_DIR")
    {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
    if env::var_os("CARGO_FEATURE_OWN_BLAS").is_some() {
        if env::var("CARGO_CFG_TARGET_OS").unwrap() == "macos" {
            println!("cargo:rustc-link-lib=framework=Accelerate");
        } else {
            // a link argument comes after the solver on the line, as GNU ld needs
            println!("cargo:rustc-link-arg=-lopenblas");
        }
    }
}
