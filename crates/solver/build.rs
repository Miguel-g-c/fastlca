// Links the BLAS and LAPACK that the dense kernels call. Nothing is compiled here. The
// variables and what each choice links are in BLAS.md (a section of the crate docs).
//
// Windows has no system BLAS. The import libraries in FASTLCA_BLAS_DIR, by FASTLCA_BLAS:
//   openblas  libopenblas.lib (the release archives) or openblas.lib (vcpkg); MinGW
//             openblas (libopenblas.dll.a)
//   mkl       mkl_rt.lib
//   blis      AOCL-LibBlis-Win-MT-dll.lib + AOCL-LibFlame-Win-MT-dll.lib (AMD's AOCL), or
//             libblis.lib + lapack.lib (conda-forge)
use std::env;
use std::path::{Path, PathBuf};

// Every name a user or another crate sees, in one place. The `links` key of Cargo.toml
// (fastlca_blas) and a key printed as cargo:<key> reach the build scripts of dependent
// crates as DEP_FASTLCA_BLAS_<KEY>.
/// The library to link.
const BLAS: &str = "FASTLCA_BLAS";
/// A directory to search.
const DIR: &str = "FASTLCA_BLAS_DIR";
/// Library names that replace the default ones.
const LIBS: &str = "FASTLCA_BLAS_LIBS";
/// Windows: the directory of the DLLs.
const DLL_DIR: &str = "FASTLCA_BLAS_DLL_DIR";
/// The choice, for the tests (`env!`).
const KIND: &str = "FASTLCA_BLAS_KIND";
/// The choice, for the thread control (src/blas_threads.rs).
const KIND_CFG: &str = "fastlca_blas_kind";
/// For dependent crates: the choice, the values of cargo:rustc-link-lib separated by `;`,
/// and the directory searched.
const DEP_KIND: &str = "kind";
const DEP_LIBS: &str = "libs";
const DEP_DIR: &str = "dir";

fn main() {
    for var in [BLAS, DIR, LIBS, DLL_DIR] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!(
        "cargo:rustc-check-cfg=cfg({KIND_CFG}, values(\"accelerate\", \"openblas\", \"mkl\", \"blis\", \"none\"))"
    );

    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let kind = env::var(BLAS)
        .unwrap_or_else(|_| if os == "macos" { "accelerate".into() } else { "openblas".into() });
    println!("cargo:rustc-env={KIND}={kind}");
    println!("cargo:rustc-cfg={KIND_CFG}=\"{kind}\"");
    println!("cargo:{DEP_KIND}={kind}");
    if kind == "none" {
        let set: Vec<&str> =
            [DIR, LIBS, DLL_DIR].into_iter().filter(|v| env::var_os(v).is_some()).collect();
        let (has, it) = if set.len() == 1 { ("has", "it") } else { ("have", "them") };
        assert!(
            set.is_empty(),
            "{BLAS}=none links no library, so {} {has} no meaning: unset {it}, or name a BLAS in {BLAS}",
            set.join(" and ")
        );
        return;
    }

    let mut dir = env::var(DIR).ok().map(PathBuf::from);
    let mut libs: Vec<String> = match (os.as_str(), kind.as_str()) {
        ("macos", "accelerate") => vec!["framework=Accelerate".into()],
        ("macos", "openblas") => {
            dir.get_or_insert_with(|| PathBuf::from("/opt/homebrew/opt/openblas/lib"));
            vec!["dylib=openblas".into()]
        }
        ("macos", k) => panic!(
            "{BLAS}={k} is not a BLAS this crate links on macOS: set accelerate, openblas or none"
        ),
        ("windows", k) => windows_libs(k, dir.as_deref()),
        (_, "openblas") => vec!["dylib=openblas".into()],
        (_, "mkl") => vec!["dylib=mkl_rt".into()],
        (_, "blis") => vec!["dylib=blis".into(), "dylib=lapack".into()],
        (_, k) => {
            panic!("{BLAS}={k} is not a BLAS this crate links: set openblas, mkl, blis or none")
        }
    };
    if let Ok(names) = env::var(LIBS) {
        libs = names
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| format!("dylib={s}"))
            .collect();
        assert!(
            !libs.is_empty(),
            "{LIBS}={names:?} names no library: give the names separated by commas, or set {BLAS}=none to link none"
        );
    }
    if let Some(d) = &dir {
        println!("cargo:rustc-link-search=native={}", d.display());
        if os != "windows" {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", d.display());
        }
    }
    for lib in &libs {
        println!("cargo:rustc-link-lib={lib}");
    }
    if os == "windows" {
        note_dll_directory(dir.as_deref());
    }

    println!("cargo:{DEP_LIBS}={}", libs.join(";"));
    if let Some(d) = &dir {
        println!("cargo:{DEP_DIR}={}", d.display());
    }
}

/// Windows has no system BLAS: the import libraries of a BLAS DLL, by the names its
/// distributions use.
fn windows_libs(kind: &str, dir: Option<&Path>) -> Vec<String> {
    let gnu = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu");
    let has = |name: &str| dir.is_some_and(|d| d.join(format!("{name}.lib")).exists());
    let names: &[&str] = match kind {
        // MinGW's -lopenblas finds libopenblas.dll.a
        "openblas" if gnu || (has("openblas") && !has("libopenblas")) => &["openblas"],
        "openblas" => &["libopenblas"],
        "mkl" => &["mkl_rt"],
        "blis" if has("AOCL-LibBlis-Win-MT-dll") => {
            &["AOCL-LibBlis-Win-MT-dll", "AOCL-LibFlame-Win-MT-dll"]
        }
        "blis" => &["libblis", "lapack"],
        k => panic!(
            "{BLAS}={k} is not a BLAS this crate links on Windows: set openblas, mkl, blis or none"
        ),
    };
    names.iter().map(|s| format!("dylib={s}")).collect()
}

/// Where the BLAS DLLs are, for whoever starts an executable of this build:
/// target/<profile>/fastlca_blas_dll_dir.txt, a directory to add to PATH.
fn note_dll_directory(dir: Option<&Path>) {
    let bin = env::var(DLL_DIR).ok().map(PathBuf::from).or_else(|| {
        let d = dir?;
        let sibling = d.parent()?.join("bin");
        Some(if sibling.is_dir() { sibling } else { d.to_path_buf() })
    });
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    // OUT_DIR is <profile>/build/<package>/.../out
    let profile = out
        .ancestors()
        .find(|p| p.file_name().is_some_and(|n| n == "build"))
        .and_then(|p| p.parent());
    if let (Some(bin), Some(profile)) = (bin, profile) {
        let _ = std::fs::write(profile.join("fastlca_blas_dll_dir.txt"), bin.display().to_string());
    }
}
