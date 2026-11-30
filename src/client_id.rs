//! An id the browser chose for an upload or a run (it sends a UUID).
//!
//! Ids end up in file names (`uploads/<id>.<ext>`, `outputs/<id>.<ext>`), so one can only be built from a string that
//! is safe to use as a file name. Parsing happens where the id enters the program, so `../` tricks cannot get further.

use serde::{Deserialize, Serialize};
use std::{fmt, str::FromStr};

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct ClientId(String);

#[derive(Debug, thiserror::Error)]
#[error("ids may only contain letters, digits and dashes (up to 128 of them)")]
pub struct InvalidClientId;

impl ClientId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl FromStr for ClientId {
    type Err = InvalidClientId;

    fn from_str(s: &str) -> Result<Self, InvalidClientId> {
        let valid = !s.is_empty()
            && s.len() <= 128
            && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '-');
        if valid {
            Ok(Self(s.to_string()))
        } else {
            Err(InvalidClientId)
        }
    }
}

impl<'de> Deserialize<'de> for ClientId {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        String::deserialize(d)?
            .parse()
            .map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for ClientId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for ClientId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_file_name_safe_ids_parse() {
        assert!(
            "6f1c2a9e-0b1d-4c7e-9a52-3d8f1b2c4e60"
                .parse::<ClientId>()
                .is_ok()
        );
        for bad in [
            "",
            "..",
            "../x",
            "a/b",
            "a b",
            "a.png",
            "a_b",
            "job:x",
            &"x".repeat(129),
        ] {
            assert!(bad.parse::<ClientId>().is_err(), "{bad:?} must be refused");
        }
    }

    #[test]
    fn deserialising_validates_too() {
        assert!(serde_json::from_str::<ClientId>("\"abc-1\"").is_ok());
        assert!(serde_json::from_str::<ClientId>("\"../abc\"").is_err());
    }
}
