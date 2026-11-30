//! Model registry. `models.json` lists every model unit: download URLs per provider, file names, sizes and options.

use crate::{
    options::{DownloadProvider, FileKey, Module, Size, Template},
    unit_id::UnitId,
};
use anyhow::{Context, Result, anyhow};
use parking_lot::RwLock;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::{str::FromStr, sync::LazyLock};

const MODELS_JSON: &str = include_str!("../models.json");

/// Either an asset-repo reference (resolved against the download providers) or a literal URL.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum Remote {
    Repo { base: String, file: String },
    Url(String),
}

impl Remote {
    pub fn file_name(&self) -> &str {
        match self {
            Remote::Repo { file, .. } => file,
            Remote::Url(url) => url.rsplit('/').next().unwrap_or(url),
        }
    }
}

/// One downloadable model file plus the `.hash` (crc32) that validates it.
#[derive(Clone, Debug)]
pub struct ModelFile {
    /// Which file of the unit this is, e.g. `face_swapper` or `embedding_converter`.
    pub key: FileKey,
    pub source: Remote,
    /// Where the model is stored, relative to the models folder.
    pub source_path: PathBuf,
    pub hash: Option<Remote>,
    pub hash_path: Option<PathBuf>,
}

/// Where a file lives: a remote plus the path it is stored under inside the models directory.
#[derive(Clone, Debug, Deserialize)]
struct Location {
    url: Remote,
    path: PathBuf,
}

/// What `models.json` records about one model besides its files. Which fields are present depends on the module;
/// the typed accessors on [`Unit`] say which model lacks the one a processor asked for.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct ModelMeta {
    #[serde(rename = "type")]
    kind: Option<String>,
    template: Option<Template>,
    size: Option<Dimensions>,
    mean: Option<[f32; 3]>,
    standard_deviation: Option<[f32; 3]>,
    precision: Option<Precision>,
    scale: Option<usize>,
    templates: Option<Roles<Template>>,
    sizes: Option<Roles<[usize; 2]>>,
}

/// The floating point format a model's weights are in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub enum Precision {
    #[serde(rename = "fp32")]
    Single,
    #[serde(rename = "fp16")]
    Half,
}

/// The `size` of a model: the `[width, height]` of the crop it is fed, or for the frame enhancers the tile layout.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(untagged)]
enum Dimensions {
    Crop([usize; 2]),
    /// `[tile size, tile overlap padding, margin]`
    Tile([usize; 3]),
}

/// Models that crop the face twice (the age modifier) name their crops.
#[derive(Clone, Debug, Deserialize)]
struct Roles<T> {
    target: T,
    target_with_background: Option<T>,
}

/// One of the crops a model is fed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Crop {
    Target,
    TargetWithBackground,
}

#[derive(Debug, Deserialize)]
struct RawModel {
    #[serde(default)]
    sources: BTreeMap<FileKey, Location>,
    #[serde(default)]
    hashes: BTreeMap<FileKey, Location>,
    #[serde(flatten)]
    meta: ModelMeta,
}

/// The smallest thing the UI waits on: every file of one `module:model`.
#[derive(Clone, Debug)]
pub struct Unit {
    pub id: UnitId,
    pub label: String,
    pub files: Vec<ModelFile>,
    meta: ModelMeta,
}

impl Unit {
    fn missing(&self, what: &str) -> anyhow::Error {
        anyhow!("{} has no `{what}` in models.json", self.id)
    }

    /// The model's `type` (its family within the module), parsed as the module's own enum.
    pub fn kind<K: FromStr>(&self) -> Result<K>
    where
        K::Err: std::error::Error + Send + Sync + 'static,
    {
        let kind = self
            .meta
            .kind
            .as_deref()
            .ok_or_else(|| self.missing("type"))?;
        kind.parse()
            .with_context(|| format!("{} has an unknown type", self.id))
    }

    pub fn template(&self) -> Result<Template> {
        self.meta.template.ok_or_else(|| self.missing("template"))
    }

    pub fn size(&self) -> Result<Size> {
        match self.meta.size {
            Some(Dimensions::Crop([w, h])) => Ok(Size::new(w, h)),
            _ => Err(self.missing("size")),
        }
    }

    /// Frame enhancers: `[tile size, tile overlap padding, margin]`.
    pub fn tile(&self) -> Result<[usize; 3]> {
        match self.meta.size {
            Some(Dimensions::Tile(tile)) => Ok(tile),
            _ => Err(self.missing("size")),
        }
    }

    pub fn scale(&self) -> Result<usize> {
        self.meta.scale.ok_or_else(|| self.missing("scale"))
    }

    pub fn mean(&self) -> Result<[f32; 3]> {
        self.meta.mean.ok_or_else(|| self.missing("mean"))
    }

    pub fn standard_deviation(&self) -> Result<[f32; 3]> {
        self.meta
            .standard_deviation
            .ok_or_else(|| self.missing("standard_deviation"))
    }

    /// Half-precision models need the accelerator configured differently.
    pub fn precision(&self) -> Precision {
        self.meta.precision.unwrap_or(Precision::Single)
    }

    /// Template and size of one of the crops of a model that takes several.
    pub fn crop(&self, which: Crop) -> Result<(Template, Size)> {
        let (templates, sizes) = self
            .meta
            .templates
            .as_ref()
            .zip(self.meta.sizes.as_ref())
            .ok_or_else(|| self.missing("templates"))?;
        let [w, h] = match which {
            Crop::Target => Some(sizes.target),
            Crop::TargetWithBackground => sizes.target_with_background,
        }
        .ok_or_else(|| self.missing("sizes"))?;
        let template = match which {
            Crop::Target => Some(templates.target),
            Crop::TargetWithBackground => templates.target_with_background,
        }
        .ok_or_else(|| self.missing("templates"))?;
        Ok((template, Size::new(w, h)))
    }
}

/// Whether `models.json` lists `model` for `module`. This is what a model name in the settings is checked against as
/// it is read (see [`crate::model_name::Model`]); the catalogue is part of the program, so it is read once.
pub fn is_known(module: Module, model: &str) -> bool {
    #[allow(clippy::zero_sized_map_values)] // only the names are wanted; the rest of each entry is skipped
    static CATALOGUE: LazyLock<BTreeMap<Module, BTreeMap<String, serde::de::IgnoredAny>>> =
        LazyLock::new(|| {
            serde_json::from_str(MODELS_JSON)
                .expect("models.json is valid (the registry tests load it)")
        });
    CATALOGUE
        .get(&module)
        .is_some_and(|models| models.contains_key(model))
}

pub struct Registry {
    units: BTreeMap<UnitId, Unit>,
    pub models_dir: PathBuf,
    /// Where models may be downloaded from (empty: every provider); changed from the runtime options.
    download_providers: RwLock<Vec<DownloadProvider>>,
}

impl Registry {
    pub fn load(models_dir: PathBuf) -> Result<Self> {
        let raw: BTreeMap<Module, BTreeMap<String, RawModel>> =
            serde_json::from_str(MODELS_JSON).context("models.json")?;
        let mut units = BTreeMap::new();
        for (module, models) in raw {
            for (model, raw) in models {
                let id = UnitId::new(module, &model);
                let files = raw
                    .sources
                    .into_iter()
                    .map(|(key, source)| {
                        let hash = raw.hashes.get(&key);
                        ModelFile {
                            source: source.url,
                            source_path: source.path,
                            hash: hash.map(|h| h.url.clone()),
                            hash_path: hash.map(|h| h.path.clone()),
                            key,
                        }
                    })
                    .collect();
                units.insert(
                    id.clone(),
                    Unit {
                        label: format!("{module} · {model}"),
                        id,
                        files,
                        meta: raw.meta,
                    },
                );
            }
        }
        Ok(Self {
            units,
            models_dir,
            download_providers: RwLock::default(),
        })
    }

    pub fn unit(&self, id: &UnitId) -> Option<&Unit> {
        self.units.get(id)
    }

    /// The model `model` of `module`, or an error that says which one is unknown.
    pub fn model(&self, module: Module, model: &str) -> Result<&Unit> {
        self.unit(&UnitId::new(module, model))
            .ok_or_else(|| anyhow!("unknown {module} model `{model}`"))
    }

    /// Fails when any of `ids` names a model that does not exist, so a job with a misspelt model stops at once
    /// instead of waiting for something that will never be ready.
    pub fn check_known(&self, ids: &[UnitId]) -> Result<()> {
        match ids.iter().find(|id| self.unit(id).is_none()) {
            Some(unknown) => Err(anyhow!("unknown model `{unknown}`")),
            None => Ok(()),
        }
    }

    pub fn ids(&self) -> impl Iterator<Item = &UnitId> {
        self.units.keys()
    }

    /// Which providers downloads may use; nothing selected means every provider.
    pub fn set_download_providers(&self, requested: &[DownloadProvider]) {
        // keep the preference order of `DownloadProvider::ALL`, whatever order the client listed them in
        *self.download_providers.write() = DownloadProvider::ALL
            .iter()
            .copied()
            .filter(|p| requested.contains(p))
            .collect();
    }

    /// Every place `remote` can be fetched from, in preference order.
    pub fn candidate_urls(&self, remote: &Remote) -> Vec<String> {
        match remote {
            Remote::Url(url) => vec![url.clone()],
            Remote::Repo { base, file } => {
                let chosen = self.download_providers.read();
                let on =
                    |provider: DownloadProvider| chosen.is_empty() || chosen.contains(&provider);
                let mut urls = Vec::new();
                if on(DownloadProvider::Github) {
                    urls.push(format!("https://github.com/facefusion/facefusion-assets/releases/download/{base}/{file}"));
                }
                if on(DownloadProvider::Huggingface) {
                    urls.push(format!(
                        "https://huggingface.co/facefusion/{base}/resolve/main/{file}"
                    ));
                    urls.push(format!(
                        "https://hf-mirror.com/facefusion/{base}/resolve/main/{file}"
                    ));
                }
                urls
            }
        }
    }
}

#[cfg(test)]
mod download_tests {
    use super::*;

    #[test]
    fn misspelt_models_are_reported_by_name() {
        let registry = Registry::load(PathBuf::from("unused")).unwrap();
        assert!(
            registry
                .check_known(&[
                    UnitId::new(Module::FaceEnhancer, "gfpgan_1.4"),
                    UnitId::new(Module::FaceDetector, "yolo_face")
                ])
                .is_ok()
        );
        let error = registry
            .check_known(&[UnitId::new(Module::FaceEnhancer, "nope")])
            .unwrap_err();
        assert_eq!(error.to_string(), "unknown model `face_enhancer:nope`");
        assert_eq!(
            registry
                .model(Module::FaceEnhancer, "nope")
                .unwrap_err()
                .to_string(),
            "unknown face_enhancer model `nope`"
        );
        assert!(registry.model(Module::LipSyncer, "wav2lip_gan_96").is_ok());
    }

    #[test]
    fn download_providers_filter_and_order_the_urls() {
        let registry = Registry::load(PathBuf::from("unused")).unwrap();
        let remote = Remote::Repo {
            base: "models-3.0.0".into(),
            file: "x.onnx".into(),
        };
        registry.set_download_providers(&[]);
        assert_eq!(registry.candidate_urls(&remote).len(), 3);
        registry.set_download_providers(&[DownloadProvider::Huggingface]);
        let urls = registry.candidate_urls(&remote);
        assert!(
            urls.len() == 2
                && urls[0].contains("huggingface.co")
                && urls[1].contains("hf-mirror.com"),
            "{urls:?}"
        );
        registry.set_download_providers(&[DownloadProvider::Huggingface, DownloadProvider::Github]);
        let urls = registry.candidate_urls(&remote);
        assert!(
            urls[0].contains("github.com") && urls.len() == 3,
            "{urls:?}"
        );
        registry.set_download_providers(&[]);
        assert_eq!(
            registry.candidate_urls(&Remote::Url("https://example.com/a".into())),
            ["https://example.com/a"]
        );
    }
}
