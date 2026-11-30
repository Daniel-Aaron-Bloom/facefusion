//! File operations the standard library leaves to the caller.

use std::{fs, io, path::Path};

/// Move a file: a rename, or a copy and delete where a rename cannot cross filesystems.
pub fn move_file(from: &Path, to: &Path) -> io::Result<()> {
    fs::rename(from, to).or_else(|_| {
        fs::copy(from, to)?;
        fs::remove_file(from)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_file_is_at_the_new_place_and_gone_from_the_old() {
        let dir = tempfile::tempdir().unwrap();
        let (from, to) = (dir.path().join("a"), dir.path().join("b"));
        fs::write(&from, "x").unwrap();
        move_file(&from, &to).unwrap();
        assert_eq!(fs::read_to_string(&to).unwrap(), "x");
        assert!(!from.exists());
        assert!(move_file(&from, &to).is_err(), "a missing file is an error");
    }
}
