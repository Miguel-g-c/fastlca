//! The crate reads no environment variable at run time: a setting is an argument
//! (`Options`, `Tuning`, `CacheConfig`) or a call (`platform`). The test is this search:
//! `grep -rnE 'env::|getenv|GetEnvironmentVariable' src`.
//!
//! It reads the sources, comments included. `option_env!` is searched too: a value taken
//! from the environment of the build, with a fallback when it is not set, is a setting the
//! caller cannot give. `env!`, which the compiler expands when the crate is built, is
//! allowed: a missing variable is a compile error, not a fallback (`FASTLCA_BLAS_KIND`).

use std::path::Path;

const READS: [&str; 4] = ["env::", "getenv", "GetEnvironmentVariable", "option_env!"];

/// Every line under `dir` that names a way to read the environment, as `file:line: text`.
fn reads(dir: &Path, found: &mut Vec<String>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            reads(&path, found);
        } else if path.extension().is_some_and(|e| e == "rs") {
            for (number, line) in std::fs::read_to_string(&path).unwrap().lines().enumerate() {
                if READS.iter().any(|read| line.contains(read)) {
                    found.push(format!("{}:{}: {}", path.display(), number + 1, line.trim()));
                }
            }
        }
    }
}

#[test]
fn the_sources_read_no_environment_variable() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut found = Vec::new();
    reads(&src, &mut found);
    assert!(found.is_empty(), "the library reads the environment:\n{}", found.join("\n"));
}
