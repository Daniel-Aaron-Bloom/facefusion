//! The name of one file inside a folder the server serves from (an output of a run, a file of a stored job).
//!
//! Such names come back from the browser in a URL, so a name can only be built from text that cannot leave the
//! folder: no separators, no `..`. Parsing happens where the name enters the program.

use serde::{Deserialize, Serialize};
use std::{ffi::OsStr, fmt, path::Path, str::FromStr};

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(transparent)]
pub struct FileName(String);

#[derive(Debug, thiserror::Error)]
#[error("not a plain file name")]
pub struct InvalidFileName;

impl FileName {
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The part after the last dot, if there is one.
    pub fn extension(&self) -> Option<&str> {
        Path::new(&self.0).extension().and_then(OsStr::to_str)
    }
}

impl FromStr for FileName {
    type Err = InvalidFileName;

    fn from_str(s: &str) -> Result<Self, InvalidFileName> {
        let plain =
            !s.is_empty() && s.len() <= 255 && !s.contains(['/', '\\', '\0']) && !s.contains("..");
        if plain {
            Ok(Self(s.to_string()))
        } else {
            Err(InvalidFileName)
        }
    }
}

/// A client id is a plain file name by construction.
impl From<&crate::client_id::ClientId> for FileName {
    fn from(id: &crate::client_id::ClientId) -> Self {
        Self(id.as_str().to_string())
    }
}

impl<'de> Deserialize<'de> for FileName {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        String::deserialize(d)?
            .parse()
            .map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for FileName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<Path> for FileName {
    fn as_ref(&self) -> &Path {
        Path::new(&self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_names_that_stay_in_their_folder_parse() {
        for good in [
            "a.png",
            "6f1c2a9e-0b1d.video.mp4",
            "step 2 (final).jpg",
            ".hidden",
        ] {
            assert!(good.parse::<FileName>().is_ok(), "{good:?}");
        }
        for bad in [
            "",
            "..",
            "../x",
            "a/b",
            "a\\b",
            "a..b",
            "/etc/passwd",
            "a\0b",
            &"x".repeat(256),
        ] {
            assert!(bad.parse::<FileName>().is_err(), "{bad:?} must be refused");
        }
        assert!(serde_json::from_str::<FileName>("\"../x\"").is_err());
        assert_eq!(
            "clip.final.mp4".parse::<FileName>().unwrap().extension(),
            Some("mp4")
        );
    }
}
