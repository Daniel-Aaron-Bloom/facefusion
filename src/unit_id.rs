//! The identity of one model in the registry: which module it belongs to and its name there.

use crate::options::{Module, UnknownValue};
use serde::{Serialize, Serializer};
use std::{fmt, str::FromStr, sync::Arc};

/// Written (and shown to the UI) as `module:model`, e.g. `face_swapper:hyperswap_1a_256`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct UnitId {
    module: Module,
    model: Arc<str>,
}

impl UnitId {
    pub fn new(module: Module, model: impl fmt::Display) -> Self {
        Self {
            module,
            model: model.to_string().into(),
        }
    }

    pub fn module(&self) -> Module {
        self.module
    }

    pub fn model(&self) -> &str {
        &self.model
    }
}

impl fmt::Display for UnitId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.module, self.model)
    }
}

impl FromStr for UnitId {
    type Err = UnknownValue;

    fn from_str(text: &str) -> Result<Self, UnknownValue> {
        let (module, model) = text
            .split_once(':')
            .ok_or_else(|| UnknownValue::new("model id (module:model)", text))?;
        Ok(Self::new(module.parse()?, model))
    }
}

impl Serialize for UnitId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_through_its_text_form() {
        let id = UnitId::new(Module::FaceSwapper, "hyperswap_1a_256");
        assert_eq!(id.to_string(), "face_swapper:hyperswap_1a_256");
        assert_eq!(
            "face_swapper:hyperswap_1a_256".parse::<UnitId>().unwrap(),
            id
        );
        assert_eq!(
            serde_json::to_string(&id).unwrap(),
            "\"face_swapper:hyperswap_1a_256\""
        );
        assert_eq!(id.module(), Module::FaceSwapper);
        assert_eq!(id.model(), "hyperswap_1a_256");
    }

    #[test]
    fn rejects_unknown_modules_and_missing_models() {
        assert!("nonsense:x".parse::<UnitId>().is_err());
        assert!("face_swapper".parse::<UnitId>().is_err());
    }

    #[test]
    fn model_names_may_contain_colons_and_slashes() {
        let id: UnitId = "deep_swapper:iperov/elon_musk_224".parse().unwrap();
        assert_eq!(id.model(), "iperov/elon_musk_224");
    }

    #[test]
    fn analysers_are_the_modules_a_strict_release_adds() {
        assert!(
            Module::FaceDetector.is_analyser()
                && Module::ContentAnalyser.is_analyser()
                && Module::VoiceExtractor.is_analyser()
        );
        assert!(!Module::FaceSwapper.is_analyser() && !Module::LipSyncer.is_analyser());
        assert!(Module::ContentAnalyser.cpu_only() && !Module::FaceDetector.cpu_only());
    }
}
