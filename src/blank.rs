//! Optional fields where an empty string means "not given".
//!
//! A form field left empty arrives as `""` (or `null`, from the web UI). Reading either as `None` at the
//! edge keeps `Some("")` from ever existing inside the program.

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use std::{
    fmt::Display,
    path::{Path, PathBuf},
    str::FromStr,
};

/// A path the user may have left blank. Blank is stored as the empty path, but only this type knows that:
/// everything else asks [`as_path`](Self::as_path) and gets an `Option`.
///
/// On the wire it is a string, or `null` for blank; `""` reads as blank too.
/// Anything else is kept exactly as written: a trailing `/` survives, and so does a name made of spaces.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PathBufOrEmpty(PathBuf);

impl PathBufOrEmpty {
    /// The path, unless it was left blank.
    pub fn as_path(&self) -> Option<&Path> {
        (!self.0.as_os_str().is_empty()).then_some(self.0.as_path())
    }
}

impl From<PathBuf> for PathBufOrEmpty {
    fn from(path: PathBuf) -> Self {
        Self(path)
    }
}

impl Serialize for PathBufOrEmpty {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_path().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for PathBufOrEmpty {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(Option::<PathBuf>::deserialize(deserializer)?
            .map(Self::from)
            .unwrap_or_default())
    }
}

/// `deserialize_with` for `Option<T>`: `null`, a missing value and the empty string are all `None`;
/// anything else must parse as `T`.
pub fn none_if_blank<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: FromStr,
    T::Err: Display,
{
    match Option::<String>::deserialize(deserializer)? {
        Some(text) if !text.is_empty() => text.parse().map(Some).map_err(de::Error::custom),
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Deserialize)]
    struct Form {
        #[serde(default)]
        path: PathBufOrEmpty,
        #[serde(default, deserialize_with = "none_if_blank")]
        count: Option<u8>,
    }

    fn read(json: &str) -> Form {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn blank_null_and_missing_are_none() {
        for json in [r"{}", r#"{"path":null}"#, r#"{"path":""}"#] {
            assert_eq!(read(json).path.as_path(), None, "{json}");
        }
    }

    #[test]
    fn anything_else_is_kept_exactly_as_written() {
        assert_eq!(
            read(r#"{"path":"out/"}"#)
                .path
                .as_path()
                .unwrap()
                .as_os_str(),
            "out/"
        );
        assert_eq!(
            read(r#"{"path":" a b "}"#)
                .path
                .as_path()
                .unwrap()
                .as_os_str(),
            " a b "
        );
        assert_eq!(
            read(r#"{"path":" "}"#).path.as_path().unwrap().as_os_str(),
            " ",
            "a space is a legal name"
        );
        assert_eq!(read(r#"{"count":"7"}"#).count, Some(7));
    }

    #[test]
    fn blank_is_written_as_null() {
        let blank = serde_json::to_string(&PathBufOrEmpty::default()).unwrap();
        assert_eq!(blank, "null");
        assert_eq!(
            serde_json::to_string(&PathBufOrEmpty::from(PathBuf::from("out/"))).unwrap(),
            "\"out/\""
        );
    }

    #[test]
    fn text_that_does_not_parse_is_an_error() {
        assert!(serde_json::from_str::<Form>(r#"{"count":"seven"}"#).is_err());
    }
}
