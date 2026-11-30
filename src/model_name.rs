//! The name of a model as the settings carry it, e.g. the face swapper's `hyperswap_1a_256`.
//!
//! A name is only ever one of the models `models.json` lists for its module, and that is checked where the name
//! enters the program (the settings sent by the UI, a stored job), so a misspelt or foreign model is refused there
//! instead of failing later, or being waited for for ever. The module is part of the type: a face swapper's name
//! cannot be given to the face enhancer.

use crate::{options::Module, registry, unit_id::UnitId};
use serde::{Deserialize, Serialize};
use std::{fmt, marker::PhantomData, ops::Deref};

/// Which module a [`Model`] belongs to.
pub trait Family {
    const MODULE: Module;
}

macro_rules! families {
    ($($name:ident),+ $(,)?) => {
        /// One marker type per module that has models the user picks.
        pub mod family {
            use super::{Family, Module};
            $(
                #[derive(Clone, Copy, Debug, PartialEq, Eq)]
                pub struct $name;
                impl Family for $name {
                    const MODULE: Module = Module::$name;
                }
            )+
        }
    };
}

families!(
    AgeModifier,
    BackgroundRemover,
    DeepSwapper,
    ExpressionRestorer,
    FaceEditor,
    FaceEnhancer,
    FaceSwapper,
    FrameColorizer,
    FrameEnhancer,
    LipSyncer,
    VoiceExtractor
);

#[derive(Debug, thiserror::Error)]
#[error("unknown {module} model `{name}`")]
pub struct UnknownModel {
    module: Module,
    name: String,
}

pub struct Model<F> {
    name: String,
    family: PhantomData<fn() -> F>,
}

impl<F: Family> Model<F> {
    /// `name`, if `models.json` lists it for this module.
    pub fn new(name: &str) -> Result<Self, UnknownModel> {
        if registry::is_known(F::MODULE, name) {
            Ok(Self {
                name: name.to_string(),
                family: PhantomData,
            })
        } else {
            Err(UnknownModel {
                module: F::MODULE,
                name: name.to_string(),
            })
        }
    }

    /// A model the program itself names (the defaults). A name that is not in `models.json` is a bug in the program,
    /// and the tests build every default.
    pub fn builtin(name: &'static str) -> Self {
        Self::new(name).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn unit_id(&self) -> UnitId {
        UnitId::new(F::MODULE, &self.name)
    }
}

impl<F> Model<F> {
    pub fn as_str(&self) -> &str {
        &self.name
    }
}

impl<F> Deref for Model<F> {
    type Target = str;

    fn deref(&self) -> &str {
        &self.name
    }
}

impl<F> Clone for Model<F> {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            family: PhantomData,
        }
    }
}

impl<F> fmt::Debug for Model<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.name.fmt(f)
    }
}

impl<F> fmt::Display for Model<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name)
    }
}

impl<F> PartialEq for Model<F> {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}

impl<F> PartialEq<str> for Model<F> {
    fn eq(&self, other: &str) -> bool {
        self.name == other
    }
}

impl<F> PartialEq<&str> for Model<F> {
    fn eq(&self, other: &&str) -> bool {
        self.name == *other
    }
}

impl<F> Serialize for Model<F> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.name)
    }
}

impl<'de, F: Family> Deserialize<'de> for Model<F> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::new(&String::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::{family::*, *};

    #[test]
    fn only_models_of_the_right_module_parse() {
        assert!(serde_json::from_str::<Model<FaceSwapper>>("\"hyperswap_1a_256\"").is_ok());
        assert!(serde_json::from_str::<Model<FaceEnhancer>>("\"gfpgan_1.4\"").is_ok());
        // a real model, but of another module
        let error =
            serde_json::from_str::<Model<FaceEnhancer>>("\"hyperswap_1a_256\"").unwrap_err();
        assert_eq!(
            error.to_string(),
            "unknown face_enhancer model `hyperswap_1a_256`"
        );
        assert!(serde_json::from_str::<Model<FaceSwapper>>("\"nope\"").is_err());
    }

    #[test]
    fn a_model_names_its_unit_and_writes_itself_as_a_plain_string() {
        let model = Model::<LipSyncer>::builtin("wav2lip_gan_96");
        assert_eq!(model.unit_id().to_string(), "lip_syncer:wav2lip_gan_96");
        assert_eq!(serde_json::to_string(&model).unwrap(), "\"wav2lip_gan_96\"");
        assert_eq!(model, "wav2lip_gan_96");
        assert_eq!(&*model, "wav2lip_gan_96");
    }
}
