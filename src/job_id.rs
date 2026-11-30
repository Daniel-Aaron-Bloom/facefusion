//! The name of a stored job.
//!
//! A job id names files and folders under `.jobs/`, so it can only be built from a string that is safe to
//! use as a file name. Every route that takes an id parses it first, which makes `../` tricks unrepresentable.

use serde::{Deserialize, Serialize};
use std::{fmt, str::FromStr};

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct JobId(String);

#[derive(Debug, thiserror::Error)]
#[error("job ids may only contain letters, digits, dashes and underscores (up to 128 of them)")]
pub struct InvalidJobId;

impl JobId {
    /// `<prefix>-<timestamp>`: the id offered when the user doesn't pick one.
    pub fn suggest(prefix: &str) -> Self {
        Self(format!(
            "{prefix}-{}",
            chrono::Local::now().format("%Y-%m-%d-%H-%M-%S")
        ))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl FromStr for JobId {
    type Err = InvalidJobId;

    fn from_str(s: &str) -> Result<Self, InvalidJobId> {
        let valid = !s.is_empty()
            && s.len() <= 128
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
        if valid {
            Ok(Self(s.to_string()))
        } else {
            Err(InvalidJobId)
        }
    }
}

impl<'de> Deserialize<'de> for JobId {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for JobId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for JobId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl AsRef<std::path::Path> for JobId {
    fn as_ref(&self) -> &std::path::Path {
        self.0.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_file_name_safe_ids_parse() {
        assert!("job-2026_11_29".parse::<JobId>().is_ok());
        for bad in [
            "",
            "..",
            "../x",
            "a/b",
            "a b",
            "a.json",
            "é",
            &"x".repeat(129),
        ] {
            assert!(bad.parse::<JobId>().is_err(), "{bad:?} must be refused");
        }
    }

    #[test]
    fn deserialising_validates_too() {
        assert_eq!(
            serde_json::from_str::<JobId>("\"abc\"").unwrap().as_str(),
            "abc"
        );
        assert!(serde_json::from_str::<JobId>("\"../abc\"").is_err());
        assert_eq!(
            serde_json::to_string(&JobId::suggest("job"))
                .unwrap()
                .chars()
                .filter(|c| *c == '"')
                .count(),
            2
        );
    }
}
