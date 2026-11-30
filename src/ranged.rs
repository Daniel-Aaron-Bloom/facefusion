//! Numbers that only mean something inside a range (a quality of 0 to 100, a weight of 0 to 1).
//!
//! On the wire they are plain numbers, as the UI and stored jobs have always had them. A value outside the range is
//! refused where it enters the program, with a message that says which range was expected, instead of reaching a
//! processor as a scale of 1e9 or a quality of 255.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;

/// A number that is not in the range its type allows.
#[derive(Debug, PartialEq)]
pub struct OutOfRange {
    kind: &'static str,
    value: String,
    range: String,
}

impl fmt::Display for OutOfRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "`{}` is not a valid {} ({})",
            self.value, self.kind, self.range
        )
    }
}

impl std::error::Error for OutOfRange {}

/// Declares a number type checked against `min..=max` (NaN is never in a range), with the wire format of its inner
/// number.
macro_rules! ranged {
    ($(#[$meta:meta])* $vis:vis $name:ident($inner:ty) = $min:literal..=$max:literal) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
        $vis struct $name($inner);

        impl $name {
            /// For values known to be in range, such as defaults: out of range is a mistake in the program, and in a
            /// constant it does not compile.
            #[allow(unused_comparisons)] // a lower bound of 0 on an unsigned number
            pub const fn of(value: $inner) -> Self {
                assert!(value >= $min && value <= $max, concat!("out of the range of ", stringify!($name)));
                Self(value)
            }

            pub const fn get(self) -> $inner {
                self.0
            }
        }

        impl TryFrom<$inner> for $name {
            type Error = OutOfRange;

            #[allow(unused_comparisons)]
            fn try_from(value: $inner) -> Result<Self, OutOfRange> {
                if ($min..=$max).contains(&value) {
                    Ok(Self(value))
                } else {
                    Err(OutOfRange { kind: stringify!($name), value: value.to_string(), range: format!("{} to {}", $min, $max) })
                }
            }
        }

        impl From<$name> for $inner {
            fn from(value: $name) -> $inner {
                value.0
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                self.0.serialize(serializer)
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                Self::try_from(<$inner>::deserialize(deserializer)?).map_err(serde::de::Error::custom)
            }
        }
    };
}

ranged! {
    /// A share, in whole percent: a quality, a blend, a volume.
    pub Percent(u8) = 0..=100
}

ranged! {
    /// A share that may be negative: how far to push in one direction or the other.
    pub SignedPercent(i8) = -100..=100
}

ranged! {
    /// A fraction: a score, a weight, a blur.
    pub Unit(f32) = 0.0..=1.0
}

ranged! {
    /// A fraction that may be negative: how far to move a feature in either direction.
    pub SignedUnit(f32) = -1.0..=1.0
}

ranged! {
    /// How much larger or smaller than the original an output is made.
    pub Scale(f32) = 0.25..=8.0
}

impl Percent {
    /// As a factor, 0 to 1.
    pub fn fraction(self) -> f32 {
        f32::from(self.0) / 100.0
    }
}

impl SignedUnit {
    pub const ZERO: Self = Self(0.0);
}

impl SignedPercent {
    pub const ZERO: Self = Self(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_outside_the_range_are_refused_with_the_range_in_the_message() {
        assert_eq!(serde_json::from_str::<Percent>("80").unwrap().get(), 80);
        assert_eq!(
            Percent::try_from(101).unwrap_err().to_string(),
            "`101` is not a valid Percent (0 to 100)"
        );
        assert!(
            serde_json::from_str::<Percent>("101")
                .unwrap_err()
                .to_string()
                .starts_with("`101` is not a valid Percent")
        );
        assert!(serde_json::from_str::<Percent>("-1").is_err());
        assert!(serde_json::from_str::<Unit>("1.5").is_err());
        assert!(serde_json::from_str::<Scale>("0").is_err());
        assert!(serde_json::from_str::<SignedUnit>("-1.0").is_ok());
        assert!(Unit::try_from(f32::NAN).is_err(), "NaN is in no range");
    }

    #[test]
    fn the_wire_format_is_the_plain_number() {
        assert_eq!(serde_json::to_string(&Percent::of(80)).unwrap(), "80");
        assert_eq!(serde_json::to_string(&Unit::of(0.5)).unwrap(), "0.5");
        assert_eq!(
            serde_json::to_string(&SignedPercent::of(-30)).unwrap(),
            "-30"
        );
    }
}
