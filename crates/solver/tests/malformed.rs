//! A matrix that is not one cannot be made: `Csc::new` and `Csc::read_matrix_market` say
//! what is wrong with it, and no solver entry ever sees one.

use fastlca_solver::{Csc, Error, Options, Precision, Symbolic};

/// The arrays of a matrix, before `Csc::new` checks them.
struct Parts {
    n: usize,
    colptr: Vec<usize>,
    rowidx: Vec<usize>,
    vals: Vec<f64>,
}

impl Parts {
    fn csc(self) -> Result<Csc, Error> {
        Csc::new(self.n, self.colptr, self.rowidx, self.vals)
    }
}

/// A = [ 1.0 -0.5  0.0 ]
///     [-0.2  1.0 -0.1 ]
///     [ 0.0 -0.3  1.0 ]
fn good_parts() -> Parts {
    Parts {
        n: 3,
        colptr: vec![0, 2, 5, 7],
        rowidx: vec![0, 1, 0, 1, 2, 1, 2],
        vals: vec![1.0, -0.2, -0.5, 1.0, -0.3, -0.1, 1.0],
    }
}

fn good() -> Csc {
    good_parts().csc().unwrap()
}

/// Ways of breaking it, each with a word its message must hold.
fn broken() -> Vec<(&'static str, Parts)> {
    let edit = |f: &dyn Fn(&mut Parts)| {
        let mut a = good_parts();
        f(&mut a);
        a
    };
    vec![
        ("row 3", edit(&|a| a.rowidx[1] = 3)),
        ("column pointers", edit(&|a| a.colptr[0] = 1)),
        ("column pointers", edit(&|a| a.colptr[1] = 6)),
        ("column pointers", edit(&|a| a.colptr.truncate(3))),
        ("column pointers", edit(&|a| a.colptr[3] = 9)),
        ("row indices", edit(&|a| a.rowidx.push(0))),
        ("values", edit(&|a| a.vals.truncate(6))),
        ("values", edit(&|a| a.vals.push(9.0))),
        // the arrays of a good matrix under another size
        ("column pointers", edit(&|a| a.n = 2)),
        ("column pointers", edit(&|a| a.n = 4)),
        ("twice", edit(&|a| a.rowidx[1] = 0)),
        // twice in a column that is not sorted either: rows 2, 1, 2
        ("row 2 twice", edit(&|a| a.rowidx[2] = 2)),
    ]
}

/// Every way of breaking the arrays is refused where the matrix would be made, with what
/// is wrong. So the analysis, the factorization, the one-shot solve of a cache and GMRES
/// never get a malformed matrix.
#[test]
fn new_says_what_is_wrong() {
    let a = good();
    let g = good_parts();
    assert_eq!(
        (a.n(), a.colptr(), a.rowidx(), a.values()),
        (g.n, &g.colptr[..], &g.rowidx[..], &g.vals[..])
    );
    assert_eq!(format!("{a:?}"), "Csc { n: 3, nnz: 7, .. }");
    for (word, parts) in broken() {
        let Err(Error::Malformed(why)) = parts.csc() else {
            panic!("{word}: not refused as malformed")
        };
        assert!(why.starts_with("malformed matrix") && why.contains(word), "{word}: {why}");
    }
}

/// A size that no array can go with: the largest `usize`, for which "one column pointer
/// more than columns" cannot be computed. An error like any other wrong count.
#[test]
fn the_largest_size_is_refused_without_arithmetic_on_it() {
    for colptr in [vec![], vec![0]] {
        let Err(Error::Malformed(why)) = Csc::new(usize::MAX, colptr, vec![], vec![]) else {
            panic!("not refused as malformed")
        };
        assert!(why.contains("column pointers"), "{why}");
    }
}

#[test]
fn columns_need_not_be_sorted() {
    let a = Csc::new(
        3,
        vec![0, 2, 5, 7],
        vec![1, 0, 2, 0, 1, 2, 1],
        vec![-0.2, 1.0, -0.3, -0.5, 1.0, 1.0, -0.1],
    )
    .unwrap();
    let lu = Symbolic::new(&a, &Options::new(Precision::F64)).unwrap().factor(&a).unwrap();
    let mut x = vec![1.0, 0.0, 0.0];
    lu.solve(&mut x).unwrap();
    assert!((x[0] - 97.0 / 87.0).abs() < 1e-12, "{x:?}");
}

/// A file in the temporary directory, removed when dropped.
struct TempFile(std::path::PathBuf);

impl TempFile {
    fn with(name: &str, bytes: &[u8]) -> TempFile {
        let path =
            std::env::temp_dir().join(format!("fastlca-malformed-{}-{name}", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        TempFile(path)
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn invalid_data<T>(r: std::io::Result<T>, label: &str) {
    match r {
        Err(e) => assert_eq!(e.kind(), std::io::ErrorKind::InvalidData, "{label}: {e}"),
        Ok(_) => panic!("{label}: read as a matrix"),
    }
}

#[test]
fn a_file_that_is_not_a_matrix_is_an_error() {
    let mtx = |label: &str, text: &str| {
        let f = TempFile::with("m.mtx", text.as_bytes());
        invalid_data(Csc::read_matrix_market(&f.0), label);
    };
    let head = "%%MatrixMarket matrix coordinate real general\n";
    mtx("empty", "");
    mtx("no size line", head);
    mtx("only comments", &format!("{head}% a comment\n\n"));
    mtx("size line of two numbers", &format!("{head}3 3\n1 1 1.0\n"));
    mtx("size line not a number", &format!("{head}3 x 2\n1 1 1.0\n"));
    mtx("not square", &format!("{head}3 4 1\n1 1 1.0\n"));
    mtx("row not a number", &format!("{head}3 3 1\nx 1 1.0\n"));
    mtx("value not a number", &format!("{head}3 3 1\n1 1 one\n"));
    mtx("no column", &format!("{head}3 3 1\n1\n"));
    mtx("row 0", &format!("{head}3 3 1\n0 1 1.0\n"));
    mtx("column 0", &format!("{head}3 3 1\n1 0 1.0\n"));
    mtx("row above n", &format!("{head}3 3 1\n4 1 1.0\n"));
    mtx("column above n", &format!("{head}3 3 1\n1 4 1.0\n"));
    mtx("not coordinate", "%%MatrixMarket matrix array real general\n2 2\n1.0\n0.0\n0.0\n1.0\n");
    mtx("cut off after 2 of 3 entries", &format!("{head}2 2 3\n1 1 1.0\n2 1 -0.2\n"));
    mtx("more entries than declared", &format!("{head}2 2 1\n1 1 1.0\n2 2 1.0\n"));
    // the entry count of the size line is not trusted for an allocation
    mtx("more entries than fit in memory", &format!("{head}3 3 1152921504606846976\n1 1 1.0\n"));
    for kind in ["real skew-symmetric", "complex general", "complex hermitian"] {
        let head = format!("%%MatrixMarket matrix coordinate {kind}\n");
        mtx(kind, &format!("{head}2 2 1\n2 1 3.0 0.0\n"));
    }
    // and a good one
    let f = TempFile::with(
        "good.mtx",
        format!("{head}% A\n2 2 3\n1 1 1.0\n2 1 -0.2\n2 2 1\n").as_bytes(),
    );
    let a = Csc::read_matrix_market(&f.0).unwrap();
    assert_eq!(
        (a.n(), a.colptr(), a.rowidx(), a.values()),
        (2, &[0, 2, 3][..], &[0, 1, 1][..], &[1.0, -0.2, 1.0][..])
    );
    // the entries of a symmetric one stand for two each, and count once
    let head = "%%MatrixMarket matrix coordinate real symmetric\n";
    let f = TempFile::with("symmetric.mtx", format!("{head}2 2 2\n1 1 1.0\n2 1 3\n").as_bytes());
    let a = Csc::read_matrix_market(&f.0).unwrap();
    assert_eq!((a.colptr(), a.values()), (&[0, 2, 3][..], &[1.0, 3.0, 3.0][..]));
}

#[test]
#[should_panic(expected = "row 5")]
fn from_triplets_refuses_a_row_outside() {
    Csc::from_triplets(2, vec![(0, 0, 1.0), (5, 1, 1.0)]);
}

#[test]
#[should_panic(expected = "column 7")]
fn from_triplets_refuses_a_column_outside() {
    Csc::from_triplets(2, vec![(0, 0, 1.0), (1, 7, 1.0)]);
}
