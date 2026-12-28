// Links the SuiteSparse of the comparators (KLU, UMFPACK). The BLAS is the one the solver
// crate links (FASTLCA_BLAS, see crates/solver/build.rs): the comparators must run on the same
// BLAS as fastLCA's kernels.
//
// Which SuiteSparse:
//   macOS    SS_VARIANT =
//              accelerate  built from source, static, in third_party/suitesparse-install of
//                          benchmarks/ (default; with FASTLCA_BLAS=accelerate)
//              openblas    built from source, static, in third_party/suitesparse-openblas
//                          (default with FASTLCA_BLAS=openblas)
//              brew        Homebrew's prebuilt one, dynamic (with FASTLCA_BLAS=openblas)
//            FASTLCA_THIRD_PARTY_DIR names another directory in place of third_party
//   Linux    the distribution's (libsuitesparse-dev, dynamic); SUITESPARSE_INCLUDE if its
//            headers are not in /usr/include/suitesparse. Also SS_VARIANT=system on macOS.
//   Windows  MSVC: static libraries under SUITESPARSE_DIR (a vcpkg
//            `installed/x64-windows-static-md` tree), so that KLU and UMFPACK call
//            whichever BLAS this build names (a DLL imports its BLAS by file name and
//            could not be re-bound). MinGW (MSYS2, target x86_64-pc-windows-gnu):
//            SUITESPARSE_DIR is the MSYS2 prefix (<msys64>/ucrt64) and its DLLs are used.
// Build each combination into its own target directory, e.g.
//   FASTLCA_BLAS=openblas CARGO_TARGET_DIR=target/openblas cargo build --release -p fastlca-benchmark
use std::env;
use std::path::PathBuf;

const SUITESPARSE: [&str; 9] =
    ["umfpack", "klu", "btf", "cholmod", "amd", "camd", "colamd", "ccolamd", "suitesparseconfig"];

/// The BLAS of the solver crate, as its build script announced it.
struct Blas {
    kind: String,
    /// values of cargo:rustc-link-lib
    libs: Vec<String>,
    dir: Option<String>,
}

impl Blas {
    fn search(&self) {
        if let Some(dir) = &self.dir {
            println!("cargo:rustc-link-search=native={dir}");
        }
    }
    fn link(&self) {
        for lib in &self.libs {
            println!("cargo:rustc-link-lib={lib}");
        }
    }
}

fn main() {
    for var in ["SS_VARIANT", "SUITESPARSE_INCLUDE", "SUITESPARSE_DIR", "FASTLCA_THIRD_PARTY_DIR"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rerun-if-changed=csrc/shim.c");
    println!("cargo:rustc-check-cfg=cfg(dense_lapack)");
    println!("cargo:rustc-check-cfg=cfg(mkl_pardiso)");
    let blas = Blas {
        kind: env::var("DEP_FASTLCA_BLAS_KIND")
            .expect("the build script of fastlca-solver names the BLAS"),
        libs: env::var("DEP_FASTLCA_BLAS_LIBS")
            .unwrap_or_default()
            .split(';')
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect(),
        dir: env::var("DEP_FASTLCA_BLAS_DIR").ok(),
    };
    assert!(
        blas.kind != "none",
        "FASTLCA_BLAS=none: the benchmark links its comparators (KLU, UMFPACK, dense LAPACK) to the BLAS the solver links, \
         so the solver must link one. Unset FASTLCA_BLAS or name a BLAS (accelerate on macOS, openblas, mkl, blis)"
    );
    println!("cargo:rustc-env=BENCHMARK_BLAS={}", blas.kind);
    if blas.kind == "mkl" {
        println!("cargo:rustc-cfg=mkl_pardiso");
    }
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    if os == "windows" {
        return windows(&blas);
    }
    let default = match (os.as_str(), blas.kind.as_str()) {
        ("macos", "accelerate") => "accelerate",
        ("macos", _) => "openblas",
        _ => "system",
    };
    let variant = env::var("SS_VARIANT").unwrap_or_else(|_| default.into());
    if variant == "system" {
        return system(&blas);
    }
    macos(&variant, &blas);
}

fn shim(include: PathBuf) {
    assert!(
        include.join("umfpack.h").exists(),
        "no SuiteSparse headers in {}: the benchmarks need SuiteSparse (KLU, UMFPACK), see benchmarks/README.md. \
         The libraries build without it: cargo build -p fastlca-solver -p fastlca",
        include.display()
    );
    cc::Build::new().file("csrc/shim.c").include(include).opt_level(3).compile("ssshim");
}

/// macOS: a SuiteSparse built for one BLAS.
fn macos(variant: &str, blas: &Blas) {
    // FASTLCA_THIRD_PARTY_DIR: the directory that holds suitesparse-install and
    // suitesparse-openblas, for a checkout without its own third_party (a git worktree)
    let third_party = match env::var_os("FASTLCA_THIRD_PARTY_DIR") {
        Some(dir) => PathBuf::from(dir),
        None => PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("../third_party"),
    };
    let (prefix, static_link, built_for) = match variant {
        "accelerate" => (third_party.join("suitesparse-install"), true, "accelerate"),
        "openblas" => (third_party.join("suitesparse-openblas"), true, "openblas"),
        "brew" => (PathBuf::from("/opt/homebrew/opt/suite-sparse"), false, "openblas"),
        v => panic!("unknown SS_VARIANT {v}"),
    };
    assert_eq!(
        blas.kind, built_for,
        "SS_VARIANT={variant} is a SuiteSparse built for {built_for}: set FASTLCA_BLAS={built_for}"
    );
    shim(prefix.join("include/suitesparse"));
    if static_link {
        // macOS ld prefers .dylib over .a for -l: copy the archives to a directory
        // without dylibs so that plain static -l links them (and propagates to
        // dependent crates and test binaries)
        let dir = PathBuf::from(env::var("OUT_DIR").unwrap()).join("sslibs");
        std::fs::create_dir_all(&dir).unwrap();
        for lib in SUITESPARSE {
            let name = format!("lib{lib}.a");
            std::fs::copy(prefix.join("lib").join(&name), dir.join(&name)).unwrap();
            println!("cargo:rerun-if-changed={}", prefix.join("lib").join(&name).display());
        }
        println!("cargo:rustc-link-search=native={}", dir.display());
        for lib in SUITESPARSE {
            println!("cargo:rustc-link-lib=static={lib}");
        }
    } else {
        println!("cargo:rustc-link-search=native={}", prefix.join("lib").display());
        for lib in SUITESPARSE {
            println!("cargo:rustc-link-lib=dylib={lib}");
        }
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", prefix.join("lib").display());
    }
    blas.search();
    blas.link();
    if let Some(dir) = &blas.dir {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
    if blas.kind == "accelerate" {
        println!("cargo:rustc-cfg=dense_lapack");
    }
    println!("cargo:rustc-env=SS_VARIANT={variant}");
}

/// Linux (or any system with SuiteSparse and a CBLAS + LAPACK in the linker path).
/// The BLAS comes first on the link line, so the SuiteSparse shared libraries (which
/// ask for the generic libblas.so.3) bind to the same BLAS as fastLCA's kernels.
fn system(blas: &Blas) {
    let include =
        env::var("SUITESPARSE_INCLUDE").unwrap_or_else(|_| "/usr/include/suitesparse".into());
    shim(PathBuf::from(include));
    blas.search();
    if let Some(dir) = &blas.dir {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
    // the BLAS must stay a direct dependency of every binary even where only the
    // SuiteSparse libraries would need it
    println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
    blas.link();
    for lib in SUITESPARSE {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
    println!("cargo:rustc-cfg=dense_lapack");
    println!("cargo:rustc-env=SS_VARIANT=system-{}", blas.kind);
}

/// Windows. There is no system SuiteSparse and no rpath: with MSVC SuiteSparse is linked
/// statically and the BLAS is a DLL found through PATH.
fn windows(blas: &Blas) {
    let ss = PathBuf::from(env::var("SUITESPARSE_DIR").expect(
        "SUITESPARSE_DIR: the prefix of a static SuiteSparse (e.g. <vcpkg>/installed/x64-windows-static-md). \
         The libraries build without it: cargo build -p fastlca-solver -p fastlca",
    ));
    shim(
        env::var("SUITESPARSE_INCLUDE")
            .map(PathBuf::from)
            .unwrap_or_else(|_| ss.join("include").join("suitesparse")),
    );
    let gnu = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu");
    let libdir = ss.join("lib");
    // the BLAS directory goes first: with MinGW both it and the SuiteSparse prefix may hold a libopenblas
    blas.search();
    println!("cargo:rustc-link-search=native={}", libdir.display());
    for lib in SUITESPARSE {
        if gnu {
            // MSYS2's SuiteSparse: DLLs, which import MSYS2's libopenblas.dll by name
            println!("cargo:rustc-link-lib=dylib={lib}");
            continue;
        }
        // SuiteSparse's CMake names its MSVC static libraries <name>_static.lib
        let name = [format!("{lib}_static"), lib.to_string(), format!("lib{lib}")]
            .into_iter()
            .find(|n| libdir.join(format!("{n}.lib")).exists())
            .unwrap_or_else(|| panic!("{lib}: no static library in {}", libdir.display()));
        println!("cargo:rustc-link-lib=static={name}");
    }
    blas.link();
    println!("cargo:rustc-cfg=dense_lapack");
    println!("cargo:rustc-env=SS_VARIANT=windows-{}{}", blas.kind, if gnu { "-gnu" } else { "" });
}
