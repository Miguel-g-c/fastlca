//! The binary file of a matrix (`.csc`), in which the tests and the benchmarks keep the
//! matrices of real datasets: the bytes `FLCACSC1`, n and the number of entries (u64),
//! the n + 1 column pointers (u64), the row of each entry (u32) and its value (f64), all
//! little-endian.

use fastlca_solver::Csc;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

/// Writes `a` to `path` in the format [`read_binary`] reads.
pub fn write_binary(a: &Csc, path: &Path) -> std::io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    w.write_all(b"FLCACSC1")?;
    w.write_all(&(a.n() as u64).to_le_bytes())?;
    w.write_all(&(a.nnz() as u64).to_le_bytes())?;
    for &x in a.colptr() {
        w.write_all(&(x as u64).to_le_bytes())?;
    }
    for &x in a.rowidx() {
        w.write_all(&(x as u32).to_le_bytes())?;
    }
    for &x in a.values() {
        w.write_all(&x.to_le_bytes())?;
    }
    w.flush()
}

/// Reads a matrix written by [`write_binary`]. A file that is not one (another magic, a
/// header whose sizes do not match the length of the file, a truncated file) is an
/// error of kind `InvalidData`; nothing is allocated from the header before that
/// check. So is a file whose arrays are not a valid matrix, with the message of
/// [`Csc::new`].
pub fn read_binary(path: &Path) -> std::io::Result<Csc> {
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut r = BufReader::new(file);
    let bad = |what: String| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {what}", path.display()))
    };
    if len < 24 {
        return Err(bad(format!("not a fastLCA CSC file ({len} bytes, the header alone has 24)")));
    }
    let mut buffer8 = [0u8; 8];
    r.read_exact(&mut buffer8)?;
    if &buffer8 != b"FLCACSC1" {
        return Err(bad("not a fastLCA CSC file".into()));
    }
    let mut read_u64 = |r: &mut BufReader<File>| -> std::io::Result<u64> {
        r.read_exact(&mut buffer8)?;
        Ok(u64::from_le_bytes(buffer8))
    };
    let (n, nnz) = (read_u64(&mut r)?, read_u64(&mut r)?);
    // header, n + 1 column pointers of 8 bytes, a row (4) and a value (8) per entry
    let expected = 24 + 8 * (n as u128 + 1) + 12 * nnz as u128;
    if expected != len as u128 {
        return Err(bad(format!(
            "the header says {n} columns and {nnz} entries, {expected} bytes, and the file has {len}"
        )));
    }
    // (both fit in the file, so in memory)
    let (n, nnz) = (n as usize, nnz as usize);
    let mut colptr = Vec::with_capacity(n + 1);
    for _ in 0..=n {
        colptr.push(read_u64(&mut r)? as usize);
    }
    let mut buffer4 = [0u8; 4];
    let mut rowidx = Vec::with_capacity(nnz);
    for _ in 0..nnz {
        r.read_exact(&mut buffer4)?;
        rowidx.push(u32::from_le_bytes(buffer4) as usize);
    }
    let mut vals = Vec::with_capacity(nnz);
    for _ in 0..nnz {
        r.read_exact(&mut buffer8)?;
        vals.push(f64::from_le_bytes(buffer8));
    }
    Csc::new(n, colptr, rowidx, vals).map_err(|why| bad(why.to_string()))
}

#[cfg(test)]
mod tests {
    use super::{read_binary, write_binary};
    use fastlca_solver::Csc;

    /// A file in the temporary directory, removed when dropped.
    struct TempFile(std::path::PathBuf);

    impl TempFile {
        fn with(name: &str, bytes: &[u8]) -> TempFile {
            let path = std::env::temp_dir()
                .join(format!("fastlca-matrix-file-{}-{name}", std::process::id()));
            std::fs::write(&path, bytes).unwrap();
            TempFile(path)
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// A = [ 1.0 -0.5  0.0 ]
    ///     [-0.2  1.0 -0.1 ]
    ///     [ 0.0 -0.3  1.0 ]
    fn good() -> Csc {
        Csc::new(
            3,
            vec![0, 2, 5, 7],
            vec![0, 1, 0, 1, 2, 1, 2],
            vec![1.0, -0.2, -0.5, 1.0, -0.3, -0.1, 1.0],
        )
        .unwrap()
    }

    #[test]
    fn a_file_that_is_not_a_matrix_is_an_error() {
        let ok = TempFile::with("good.csc", &[]);
        write_binary(&good(), &ok.0).unwrap();
        let bytes = std::fs::read(&ok.0).unwrap();
        let back = read_binary(&ok.0).unwrap();
        assert_eq!(
            (back.n(), back.colptr(), back.rowidx(), back.values()),
            (good().n(), good().colptr(), good().rowidx(), good().values())
        );

        let mut other_magic = bytes.clone();
        other_magic[0] = b'X';
        let mut huge = bytes.clone();
        huge[8..16].copy_from_slice(&(1u64 << 60).to_le_bytes()); // n: nothing may be allocated from it
        let mut more_entries = bytes.clone();
        more_entries[16..24].copy_from_slice(&8u64.to_le_bytes());
        for (label, b) in [
            ("empty", &b""[..]),
            ("other magic", &other_magic[..]),
            ("header only", &bytes[..24]),
            ("truncated", &bytes[..bytes.len() - 1]),
            ("a byte more", &[&bytes[..], &[0u8][..]].concat()[..]),
            ("n of 2^60", &huge[..]),
            ("one entry more in the header", &more_entries[..]),
        ] {
            let f = TempFile::with("bad.csc", b);
            match read_binary(&f.0) {
                Err(e) => assert_eq!(e.kind(), std::io::ErrorKind::InvalidData, "{label}: {e}"),
                Ok(_) => panic!("{label}: read as a matrix"),
            }
        }
        // a header that matches the length of the file, and arrays that are not a matrix:
        // the error says what `Csc::new` says
        let row = |p: usize| 24 + 8 * (good().n() + 1) + 4 * p; // where the row of entry p is
        let pointer = |j: usize| 24 + 8 * j;
        let mut row_3 = bytes.clone();
        row_3[row(1)..row(1) + 4].copy_from_slice(&3u32.to_le_bytes());
        let mut twice = bytes.clone();
        twice[row(1)..row(1) + 4].copy_from_slice(&0u32.to_le_bytes());
        let mut decreasing = bytes.clone();
        decreasing[pointer(1)..pointer(1) + 8].copy_from_slice(&6u64.to_le_bytes());
        for (word, b) in
            [("row 3", row_3), ("twice", twice), ("column pointers decrease", decreasing)]
        {
            let f = TempFile::with("bad.csc", &b);
            let e = read_binary(&f.0).unwrap_err();
            assert_eq!(e.kind(), std::io::ErrorKind::InvalidData, "{word}: {e}");
            assert!(
                e.to_string().contains("malformed matrix: ") && e.to_string().contains(word),
                "{word}: {e}"
            );
        }
    }
}
