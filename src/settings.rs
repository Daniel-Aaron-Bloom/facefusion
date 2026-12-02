use crate::ranged::{Percent, Scale, SignedPercent, SignedUnit, Unit};
use crate::{
    model_name::{Model, family},
    options::{
        Angle, AudioEncoder, Choice, DebuggerItem, DetectorModel, DownloadProvider, Ensemble,
        ExecutionProvider, ExpressionArea, FaceSelectorMode, FaceSelectorOrder, Gender,
        LandmarkerModel, Margin, MaskArea, MaskRegion, MaskType, Module, OccluderModel,
        OutputFormat, ParserModel, Processor, Race, Rgba, Size, SourceFaceMode, VideoEncoder,
        VideoMemoryStrategy, VideoPreset,
    },
    unit_id::UnitId,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// One processor's options. The fields keep their long names on the wire (`face_editor_mouth_smile`, flat next to every
/// other option, as the UI and stored jobs have always had them); in the program they are `settings.face_editor.mouth_smile`.
/// Each field carries its default.
macro_rules! group {
    ($(#[$meta:meta])* $vis:vis $name:ident { $($(#[$fmeta:meta])* $field:ident: $ty:ty = $default:expr => $wire:literal),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Debug, Serialize, Deserialize)]
        #[serde(default)]
        $vis struct $name {
            $($(#[$fmeta])* #[serde(rename = $wire)] pub $field: $ty),+
        }

        impl Default for $name {
            fn default() -> Self {
                Self { $($field: $default),+ }
            }
        }
    };
}

group! {
    /// How the face is cut out of the frame before it is pasted back, for every processor that pastes faces.
    pub MaskSettings {
        occluder_model: Ensemble<OccluderModel> = Ensemble::Only(OccluderModel::Xseg1) => "face_occluder_model",
        parser_model: ParserModel = ParserModel::BisenetResnet34 => "face_parser_model",
        types: BTreeSet<MaskType> = BTreeSet::from([MaskType::Box]) => "face_mask_types",
        areas: BTreeSet<MaskArea> = MaskArea::ALL.iter().copied().collect() => "face_mask_areas",
        regions: BTreeSet<MaskRegion> = MaskRegion::ALL.iter().copied().collect() => "face_mask_regions",
        blur: Unit = Unit::of(0.3) => "face_mask_blur",
        padding: Margin = Margin::default() => "face_mask_padding",
    }
}

impl MaskSettings {
    pub fn has(&self, mask: MaskType) -> bool {
        self.types.contains(&mask)
    }
}

group! {
    /// Finding faces: the detector, the landmarker, and the rotations and padding they are tried with.
    pub FaceDetectorSettings {
        model: Ensemble<DetectorModel> = Ensemble::Only(DetectorModel::YoloFace) => "face_detector_model",
        size: Size = Size::square(640) => "face_detector_size",
        score: Unit = Unit::of(0.5) => "face_detector_score",
        /// Zero padding added around the frame before detection, each side 0..100 (percent of 50 %).
        margin: Margin = Margin::default() => "face_detector_margin",
        /// Rotations the detector also tries; faces found at any of them are merged.
        angles: BTreeSet<Angle> = BTreeSet::from([Angle::Deg0]) => "face_detector_angles",
        landmarker_model: Ensemble<LandmarkerModel> = Ensemble::Only(LandmarkerModel::Dfan4) => "face_landmarker_model",
        landmarker_score: Unit = Unit::of(0.5) => "face_landmarker_score",
    }
}

group! {
    /// Which of the faces found are processed.
    pub FaceSelectorSettings {
        mode: FaceSelectorMode = FaceSelectorMode::Reference => "face_selector_mode",
        order: FaceSelectorOrder = FaceSelectorOrder::LargeSmall => "face_selector_order",
        gender: Option<Choice<Gender>> = None => "face_selector_gender",
        race: Option<Choice<Race>> = None => "face_selector_race",
        age_start: Option<u32> = None => "face_selector_age_start",
        age_end: Option<u32> = None => "face_selector_age_end",
        /// The face of the reference picture (the target, or its `reference_frame_number`th frame) that is followed.
        reference_position: usize = 0 => "reference_face_position",
        reference_distance: Unit = Unit::of(0.3) => "reference_face_distance",
        reference_frame_number: u32 = 0 => "reference_frame_number",
        /// Face tracker: minimum bounding-box overlap for two faces of neighbouring frames to be the same face (0 = off).
        tracker_score: Unit = Unit::of(0.0) => "face_tracker_score",
        /// Neighbouring frames on each side of a video frame that the tracker looks at.
        target_frame_amount: u32 = 2 => "target_frame_amount",
    }
}

impl FaceSelectorSettings {
    /// Whether faces are picked by gender, race or age, which the classifier has to tell.
    pub const fn filters_by_attributes(&self) -> bool {
        self.gender.is_some()
            || self.race.is_some()
            || self.age_start.is_some()
            || self.age_end.is_some()
    }
}

/// One face of the source images: the `face`th from the left in the `image`th face image (both counted from 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourcePick {
    pub image: usize,
    pub face: usize,
}

/// A place in the target where a face was clicked: a rectangle (fractions of the picture, left, top, right, bottom) of a
/// frame (0 for an image).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TargetSample {
    #[serde(default)]
    pub frame: u64,
    pub bbox: [f32; 4],
}

/// The settings a painted face may choose for itself: those of the processors that work on faces, and the mask they
/// are pasted back with. (A frame-wide processor, the detector, the output and the rest are the same for every face.)
const OVERRIDABLE: &[&str] = &[
    "processors",
    "age_modifier_",
    "deep_swapper_",
    "expression_restorer_",
    "face_debugger_",
    "face_editor_",
    "face_enhancer_",
    "face_swapper_",
    "face_occluder_",
    "face_parser_",
    "face_mask_",
    "lip_syncer_",
];

/// A face of the target the user painted (a "face group" in the UI): the places it was clicked (one, or several of the
/// same face in different frames, which makes it easier to know again) and the settings it takes in place of the
/// defaults: a map of setting names (as on the wire) to their values.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TargetPick {
    pub samples: Vec<TargetSample>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub overrides: BTreeMap<String, serde_json::Value>,
}

impl TargetPick {
    pub fn new(samples: Vec<TargetSample>) -> Self {
        Self {
            samples,
            overrides: BTreeMap::new(),
        }
    }

    /// How many faces of one frame this can be: as many as were clicked in a single frame (a person and their reflection
    /// are clicked twice in one picture), and at least one.
    pub fn per_frame(&self) -> usize {
        let mut frames: BTreeMap<u64, usize> = BTreeMap::new();
        for sample in &self.samples {
            *frames.entry(sample.frame).or_default() += 1;
        }
        frames.into_values().max().unwrap_or(1)
    }

    /// The processors this face chose, if it did.
    pub fn processors(&self) -> Option<Vec<Processor>> {
        let list = self.overrides.get("processors")?.as_array()?;
        Some(
            list.iter()
                .filter_map(|p| p.as_str()?.parse().ok())
                .filter(|p: &Processor| p.needs_faces())
                .collect(),
        )
    }
}

impl<'de> Deserialize<'de> for TargetPick {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Raw {
            samples: Vec<TargetSample>,
            #[serde(default)]
            overrides: BTreeMap<String, serde_json::Value>,
        }
        let Raw { samples, overrides } = Raw::deserialize(deserializer)?;
        // what a face chooses must be something a face can choose, and something the settings accept
        let known = serde_json::to_value(Settings::default()).map_err(serde::de::Error::custom)?;
        for key in overrides.keys() {
            if !OVERRIDABLE.iter().any(|prefix| key.starts_with(prefix)) || known.get(key).is_none()
            {
                return Err(serde::de::Error::custom(format!(
                    "`{key}` is not a setting a face can choose for itself"
                )));
            }
        }
        let pick = Self { samples, overrides };
        Settings::default()
            .with_overrides(&pick.overrides)
            .map_err(serde::de::Error::custom)?;
        Ok(pick)
    }
}

/// Which source face a picked target face takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FaceAssignment {
    /// The target face: its place in `source_face_targets`, or, while none are picked, its number among the faces the
    /// face selector considers in the reference picture (in its order).
    pub face: usize,
    /// The source face (counted from 0 in the order they are listed), or none to leave the target face alone.
    #[serde(default)]
    pub source: Option<usize>,
}

group! {
    /// Which faces the source images give, and which of them goes on which target face.
    pub SourceSettings {
        mode: SourceFaceMode = SourceFaceMode::Blend => "source_face_mode",
        /// The source faces when `mode` is `picked`: each is a group of faces (of one person, in as many pictures)
        /// whose identities are averaged. A group with no face in it (the image was replaced) is skipped.
        picks: Vec<Vec<SourcePick>> = Vec::new() => "source_face_picks",
        /// The target faces ("painted" in the UI) the face swapper works on, besides the faces the face selector
        /// processes. While there are none, the faces the selector processes are numbered in its order, and face *n*
        /// takes source face *n* (starting over when there are fewer source faces than faces). Once there are, a
        /// painted face takes the source face it is assigned and a face the selector processes takes `rest`.
        targets: Vec<TargetPick> = Vec::new() => "source_face_targets",
        /// Overrides of the default.
        assignments: Vec<FaceAssignment> = Vec::new() => "source_face_assignments",
        /// The source face that takes every face the face selector processes that was not painted (or, with no
        /// painted faces, every face). Without it, those faces take turns while nothing is painted and are left alone
        /// once something is.
        rest: Option<usize> = None => "source_face_rest",
    }
}

impl SourceSettings {
    /// Whether target faces are told apart at all: with one source face and nothing said about the target faces, every
    /// face takes it.
    pub fn casts(&self, identities: usize) -> bool {
        identities > 1 || !self.targets.is_empty() || !self.assignments.is_empty()
    }
}

group! {
    /// What the result is written as: still image, video and sound, and which part of a video.
    pub OutputSettings {
        /// The format a result is written in; none: the target's own.
        format: Option<OutputFormat> = None => "output_format",
        image_quality: Percent = Percent::of(80) => "output_image_quality",
        image_scale: Scale = Scale::of(1.0) => "output_image_scale",
        trim_start: Option<u32> = None => "trim_frame_start",
        trim_end: Option<u32> = None => "trim_frame_end",
        video_encoder: VideoEncoder = VideoEncoder::Libx264 => "output_video_encoder",
        video_preset: VideoPreset = VideoPreset::Veryfast => "output_video_preset",
        video_quality: Percent = Percent::of(80) => "output_video_quality",
        video_scale: Scale = Scale::of(1.0) => "output_video_scale",
        video_fps: Option<f32> = None => "output_video_fps",
        audio_encoder: AudioEncoder = AudioEncoder::Aac => "output_audio_encoder",
        audio_quality: Percent = Percent::of(80) => "output_audio_quality",
        audio_volume: Percent = Percent::of(100) => "output_audio_volume",
    }
}

group! {
    pub AgeModifierSettings {
        model: Model<family::AgeModifier> = Model::builtin("fran") => "age_modifier_model",
        direction: SignedPercent = SignedPercent::ZERO => "age_modifier_direction",
    }
}

group! {
    pub BackgroundRemoverSettings {
        model: Model<family::BackgroundRemover> = Model::builtin("modnet") => "background_remover_model",
        fill_color: Rgba = Rgba::default() => "background_remover_fill_color",
        despill_color: Rgba = Rgba::default() => "background_remover_despill_color",
    }
}

group! {
    pub DeepSwapperSettings {
        model: Model<family::DeepSwapper> = Model::builtin("iperov/elon_musk_224") => "deep_swapper_model",
        morph: Percent = Percent::of(100) => "deep_swapper_morph",
    }
}

group! {
    pub ExpressionRestorerSettings {
        model: Model<family::ExpressionRestorer> = Model::builtin("live_portrait") => "expression_restorer_model",
        factor: Percent = Percent::of(80) => "expression_restorer_factor",
        areas: BTreeSet<ExpressionArea> = ExpressionArea::ALL.iter().copied().collect() => "expression_restorer_areas",
    }
}

group! {
    pub FaceDebuggerSettings {
        items: BTreeSet<DebuggerItem> = BTreeSet::from([DebuggerItem::FaceLandmark5To68, DebuggerItem::FaceMask]) => "face_debugger_items",
    }
}

group! {
    pub FaceEditorSettings {
        model: Model<family::FaceEditor> = Model::builtin("live_portrait") => "face_editor_model",
        eyebrow_direction: SignedUnit = SignedUnit::ZERO => "face_editor_eyebrow_direction",
        eye_gaze_horizontal: SignedUnit = SignedUnit::ZERO => "face_editor_eye_gaze_horizontal",
        eye_gaze_vertical: SignedUnit = SignedUnit::ZERO => "face_editor_eye_gaze_vertical",
        eye_open_ratio: SignedUnit = SignedUnit::ZERO => "face_editor_eye_open_ratio",
        lip_open_ratio: SignedUnit = SignedUnit::ZERO => "face_editor_lip_open_ratio",
        mouth_grim: SignedUnit = SignedUnit::ZERO => "face_editor_mouth_grim",
        mouth_pout: SignedUnit = SignedUnit::ZERO => "face_editor_mouth_pout",
        mouth_purse: SignedUnit = SignedUnit::ZERO => "face_editor_mouth_purse",
        mouth_smile: SignedUnit = SignedUnit::ZERO => "face_editor_mouth_smile",
        mouth_position_horizontal: SignedUnit = SignedUnit::ZERO => "face_editor_mouth_position_horizontal",
        mouth_position_vertical: SignedUnit = SignedUnit::ZERO => "face_editor_mouth_position_vertical",
        head_pitch: SignedUnit = SignedUnit::ZERO => "face_editor_head_pitch",
        head_yaw: SignedUnit = SignedUnit::ZERO => "face_editor_head_yaw",
        head_roll: SignedUnit = SignedUnit::ZERO => "face_editor_head_roll",
    }
}

group! {
    pub FaceEnhancerSettings {
        model: Model<family::FaceEnhancer> = Model::builtin("gfpgan_1.4") => "face_enhancer_model",
        blend: Percent = Percent::of(80) => "face_enhancer_blend",
        weight: Unit = Unit::of(0.5) => "face_enhancer_weight",
    }
}

group! {
    pub FaceSwapperSettings {
        model: Model<family::FaceSwapper> = Model::builtin("hyperswap_1a_256") => "face_swapper_model",
        pixel_boost: Size = Size::square(256) => "face_swapper_pixel_boost",
        weight: Unit = Unit::of(0.5) => "face_swapper_weight",
    }
}

group! {
    pub FrameColorizerSettings {
        model: Model<family::FrameColorizer> = Model::builtin("ddcolor") => "frame_colorizer_model",
        size: Size = Size::square(256) => "frame_colorizer_size",
        blend: Percent = Percent::of(100) => "frame_colorizer_blend",
    }
}

group! {
    pub FrameEnhancerSettings {
        model: Model<family::FrameEnhancer> = Model::builtin("span_kendata_x4") => "frame_enhancer_model",
        blend: Percent = Percent::of(80) => "frame_enhancer_blend",
    }
}

group! {
    pub LipSyncerSettings {
        model: Model<family::LipSyncer> = Model::builtin("wav2lip_gan_96") => "lip_syncer_model",
        weight: Unit = Unit::of(0.5) => "lip_syncer_weight",
    }
}

/// Options of the whole server rather than of one run: they apply as soon as they are sent (see
/// [`crate::AppState::apply_runtime`]), and are part of the settings blob only because the UI keeps them together.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeOptions {
    /// Execution providers in order of preference.
    pub execution_providers: Vec<ExecutionProvider>,
    /// Which GPU the device providers (cuda, tensorrt, rocm, migraphx, openvino, directml) use.
    pub execution_device_id: u32,
    /// Where models are downloaded from.
    pub download_providers: Vec<DownloadProvider>,
    /// When loaded models are freed after a job.
    pub video_memory_strategy: VideoMemoryStrategy,
    /// How many MiB of video memory the models may take together; 0 asks the card how much is free (NVIDIA only, with
    /// no limit anywhere else). When they do not fit, the ones used least recently are freed and loaded again when needed.
    pub video_memory_limit: u32,
}

impl Default for RuntimeOptions {
    fn default() -> Self {
        Self {
            execution_providers: crate::engine::default_providers(),
            execution_device_id: 0,
            download_providers: DownloadProvider::ALL.to_vec(),
            video_memory_strategy: VideoMemoryStrategy::Tolerant,
            video_memory_limit: 0,
        }
    }
}

/// Every user-facing option, with its default.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub processors: Vec<Processor>,

    #[serde(flatten)]
    pub detector: FaceDetectorSettings,
    #[serde(flatten)]
    pub selector: FaceSelectorSettings,
    #[serde(flatten)]
    pub source: SourceSettings,
    #[serde(flatten)]
    pub mask: MaskSettings,
    #[serde(flatten)]
    pub age_modifier: AgeModifierSettings,
    #[serde(flatten)]
    pub background_remover: BackgroundRemoverSettings,
    #[serde(flatten)]
    pub deep_swapper: DeepSwapperSettings,
    #[serde(flatten)]
    pub expression_restorer: ExpressionRestorerSettings,
    #[serde(flatten)]
    pub face_debugger: FaceDebuggerSettings,
    #[serde(flatten)]
    pub face_editor: FaceEditorSettings,
    #[serde(flatten)]
    pub face_enhancer: FaceEnhancerSettings,
    #[serde(flatten)]
    pub face_swapper: FaceSwapperSettings,
    #[serde(flatten)]
    pub frame_colorizer: FrameColorizerSettings,
    #[serde(flatten)]
    pub frame_enhancer: FrameEnhancerSettings,
    #[serde(flatten)]
    pub lip_syncer: LipSyncerSettings,
    pub voice_extractor_model: Model<family::VoiceExtractor>,

    #[serde(flatten)]
    pub output: OutputSettings,
    pub execution_thread_count: usize,
    #[serde(flatten)]
    pub runtime: RuntimeOptions,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            processors: vec![Processor::FaceSwapper],
            detector: FaceDetectorSettings::default(),
            selector: FaceSelectorSettings::default(),
            source: SourceSettings::default(),
            mask: MaskSettings::default(),
            age_modifier: AgeModifierSettings::default(),
            background_remover: BackgroundRemoverSettings::default(),
            deep_swapper: DeepSwapperSettings::default(),
            expression_restorer: ExpressionRestorerSettings::default(),
            face_debugger: FaceDebuggerSettings::default(),
            face_editor: FaceEditorSettings::default(),
            face_enhancer: FaceEnhancerSettings::default(),
            face_swapper: FaceSwapperSettings::default(),
            frame_colorizer: FrameColorizerSettings::default(),
            frame_enhancer: FrameEnhancerSettings::default(),
            lip_syncer: LipSyncerSettings::default(),
            voice_extractor_model: Model::builtin("kim_vocal_2"),
            output: OutputSettings::default(),
            execution_thread_count: 4,
            runtime: RuntimeOptions::default(),
        }
    }
}

/// The settings that decide what face detection returns, as a key: two requests with equal keys find the same faces.
/// (Scores are compared by their bits: the same number typed twice is the same bits.)
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FaceKey {
    detector: Ensemble<DetectorModel>,
    detector_size: Size,
    detector_score: u32,
    margin: Margin,
    angles: BTreeSet<Angle>,
    landmarker: Ensemble<LandmarkerModel>,
    landmarker_score: u32,
    classifier: bool,
}

impl Settings {
    /// Whether some face is processed by `processor`: the default's processors, or those painted faces chose for
    /// themselves.
    pub fn has(&self, processor: Processor) -> bool {
        self.processors.contains(&processor)
            || self
                .source
                .targets
                .iter()
                .filter_map(TargetPick::processors)
                .any(|list| list.contains(&processor))
    }

    pub fn needs_faces(&self) -> bool {
        Processor::ALL
            .iter()
            .any(|p| p.needs_faces() && self.has(*p))
    }

    /// These settings with some of them replaced, by name as on the wire.
    pub fn with_overrides(
        &self,
        overrides: &BTreeMap<String, serde_json::Value>,
    ) -> Result<Self, serde_json::Error> {
        let mut json = serde_json::to_value(self)?;
        if let Some(object) = json.as_object_mut() {
            object.extend(overrides.iter().map(|(k, v)| (k.clone(), v.clone())));
        }
        serde_json::from_value(json)
    }

    /// The settings each painted face is processed with: these, with what the face chose for itself. They have no
    /// painted faces of their own, and only the processors that work on faces (the others run once, for the frame).
    pub fn group_settings(&self) -> Vec<Self> {
        self.source
            .targets
            .iter()
            .map(|pick| {
                let mut s = self
                    .with_overrides(&pick.overrides)
                    .unwrap_or_else(|_| self.clone());
                s.source.targets.clear();
                s.processors.retain(|p| p.needs_faces());
                s
            })
            .collect()
    }

    /// The fairface classifier is only worth running when something reads age/gender/race.
    pub fn needs_classifier(&self) -> bool {
        self.has(Processor::AgeModifier) || self.selector.filters_by_attributes()
    }

    /// Whether the faces of a reference picture are needed besides those of the frame: to follow one face
    /// (`reference` mode), or to keep each target face with its own source face from frame to frame (unless the
    /// target faces were picked, which say what the faces look like).
    pub fn needs_reference_frame(&self, identities: usize) -> bool {
        self.needs_faces()
            && (self.selector.mode == FaceSelectorMode::Reference
                || (self.has(Processor::FaceSwapper)
                    && self.source.targets.is_empty()
                    && self.source.casts(identities)))
    }

    /// Detector, landmarkers, recognizer (and classifier): what any face work needs, and all a fake preview needs.
    pub fn face_core_units(&self) -> Vec<UnitId> {
        let mut units: Vec<UnitId> = Vec::new();
        if !self.needs_faces() {
            return units;
        }
        units.extend(
            self.detector
                .model
                .models()
                .iter()
                .map(|m| UnitId::new(Module::FaceDetector, m)),
        );
        units.push(UnitId::new(Module::FaceLandmarker, "fan_68_5"));
        units.extend(
            self.detector
                .landmarker_model
                .models()
                .iter()
                .map(|m| UnitId::new(Module::FaceLandmarker, m)),
        );
        units.push(UnitId::new(Module::FaceRecognizer, "arcface"));
        if self.needs_classifier() {
            units.push(UnitId::new(Module::FaceClassifier, "fairface"));
        }
        units
    }

    /// Key for cached detections: everything that changes what the detector/landmarker/recognizer return.
    pub fn face_key(&self) -> FaceKey {
        FaceKey {
            detector: self.detector.model,
            detector_size: self.detector.size,
            detector_score: self.detector.score.get().to_bits(),
            margin: self.detector.margin,
            angles: self.detector.angles.clone(),
            landmarker: self.detector.landmarker_model,
            landmarker_score: self.detector.landmarker_score.get().to_bits(),
            classifier: self.needs_classifier(),
        }
    }

    /// What a run (as opposed to a preview) needs: the processors' models plus the content analyser.
    pub fn job_units(&self) -> Vec<UnitId> {
        let mut units = self.required_units();
        units.extend(crate::content_analyser::units());
        units
    }

    /// Every model unit these settings need, mirroring each module's `collect_model_downloads`/`pre_check`; the faces
    /// that chose their own settings may need models of their own.
    pub fn required_units(&self) -> Vec<UnitId> {
        let mut units = self.own_units();
        for group in self.group_settings() {
            units.extend(group.own_units());
        }
        units.sort();
        units.dedup();
        units
    }

    /// What the default processors (and the face finding) need.
    fn own_units(&self) -> Vec<UnitId> {
        let mut units = self.face_core_units();

        if self.needs_faces() {
            // every face processor blends with the occluder; only swappers and the debugger use region/area masks
            if self.mask.has(MaskType::Occlusion) {
                units.extend(
                    self.mask
                        .occluder_model
                        .models()
                        .iter()
                        .map(|m| UnitId::new(Module::FaceMasker, m)),
                );
            }
            let uses_region = self.has(Processor::FaceSwapper)
                || self.has(Processor::DeepSwapper)
                || self.has(Processor::FaceDebugger);
            if uses_region && self.mask.has(MaskType::Region) {
                units.push(UnitId::new(Module::FaceMasker, self.mask.parser_model));
            }
        }

        for processor in &self.processors {
            let Some(module) = processor.module() else {
                continue;
            };
            match processor {
                Processor::AgeModifier => units.push(UnitId::new(module, &self.age_modifier.model)),
                Processor::BackgroundRemover => {
                    units.push(UnitId::new(module, &self.background_remover.model));
                }
                Processor::DeepSwapper => units.push(UnitId::new(module, &self.deep_swapper.model)),
                Processor::ExpressionRestorer => {
                    units.push(UnitId::new(module, &self.expression_restorer.model));
                }
                Processor::FaceDebugger => {}
                Processor::FaceEditor => units.push(UnitId::new(module, &self.face_editor.model)),
                Processor::FaceEnhancer => {
                    units.push(UnitId::new(module, &self.face_enhancer.model));
                }
                Processor::FaceSwapper => units.push(UnitId::new(module, &self.face_swapper.model)),
                Processor::FrameColorizer => {
                    units.push(UnitId::new(module, &self.frame_colorizer.model));
                }
                Processor::FrameEnhancer => {
                    units.push(UnitId::new(module, &self.frame_enhancer.model));
                }
                Processor::LipSyncer => {
                    units.push(UnitId::new(module, &self.lip_syncer.model));
                    units.push(self.voice_extractor_model.unit_id());
                }
            }
        }

        units.sort();
        units.dedup();
        units
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every default model is one `models.json` lists for its module (the settings refuse others as they are read).
    #[test]
    fn the_defaults_are_models_the_registry_knows() {
        let defaults = serde_json::to_value(Settings::default()).unwrap();
        let back: Settings = serde_json::from_value(defaults.clone()).unwrap();
        assert_eq!(serde_json::to_value(back).unwrap(), defaults);
    }

    #[test]
    fn the_face_key_follows_what_detection_reads_and_nothing_else() {
        let base = Settings::default();
        let mut other = base.clone();
        other.output.video_quality = Percent::of(10);
        assert_eq!(
            base.face_key(),
            other.face_key(),
            "an encoder setting does not change what is detected"
        );
        other.detector.score = Unit::of(0.25);
        assert_ne!(base.face_key(), other.face_key());
        other = base.clone();
        other.detector.angles = BTreeSet::from([Angle::Deg0, Angle::Deg90]);
        assert_ne!(base.face_key(), other.face_key());
    }

    fn names(units: &[UnitId]) -> Vec<String> {
        units.iter().map(ToString::to_string).collect()
    }

    #[test]
    fn everything_has_a_default_and_round_trips() {
        let empty: Settings = serde_json::from_str("{}").unwrap();
        let again: Settings =
            serde_json::from_value(serde_json::to_value(&empty).unwrap()).unwrap();
        assert_eq!(
            serde_json::to_value(&empty).unwrap(),
            serde_json::to_value(&again).unwrap()
        );
    }

    /// `tests/fixtures/settings_default.json` was written by the code from before the options were grouped into
    /// structs, so this is the proof that the UI and stored jobs see exactly the keys they always did.
    #[test]
    fn the_default_settings_serialise_exactly_as_they_always_did() {
        let mut now = serde_json::to_value(Settings::default()).unwrap();
        let mut then: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/settings_default.json")).unwrap();
        // the default provider depends on the machine
        for v in [&mut now, &mut then] {
            v.as_object_mut().unwrap().remove("execution_providers");
        }
        assert_eq!(now, then);
    }

    /// Every number moved off its default must come back out under the same key, which catches a field
    /// wired to the wrong name.
    #[test]
    fn every_numeric_option_round_trips_under_its_own_key() {
        fn bump(v: &mut serde_json::Value) {
            match v {
                serde_json::Value::Number(n) if n.is_f64() => {
                    *v = serde_json::json!(f64::from(n.as_f64().unwrap() as f32 + 0.25));
                }
                // a share of 100 % has nowhere to go but down
                serde_json::Value::Number(n) => {
                    *v = serde_json::json!(if n.as_u64().unwrap() < 100 {
                        n.as_u64().unwrap() + 1
                    } else {
                        99
                    });
                }
                serde_json::Value::Array(items) => items.iter_mut().for_each(bump),
                serde_json::Value::Object(fields) => fields.values_mut().for_each(bump),
                _ => {}
            }
        }
        let mut input: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/settings_default.json")).unwrap();
        input
            .as_object_mut()
            .unwrap()
            .remove("face_detector_angles"); // not a free number: 1 is no angle
        bump(&mut input);
        let settings: Settings = serde_json::from_value(input.clone()).unwrap();
        assert_eq!(serde_json::to_value(&settings).unwrap(), {
            let mut expected = input;
            expected
                .as_object_mut()
                .unwrap()
                .insert("face_detector_angles".into(), serde_json::json!([0]));
            expected
        });
        assert_eq!(settings.face_editor.mouth_smile.get(), 0.25);
        assert_eq!(settings.face_enhancer.blend, Percent::of(81));
        assert_eq!(
            settings.detector.margin,
            Margin {
                top: 1,
                right: 1,
                bottom: 1,
                left: 1
            }
        );
    }

    #[test]
    fn the_source_faces_have_a_closed_wire_format() {
        let s: Settings = serde_json::from_str(
            r#"{"source_face_mode":"picked","source_face_picks":[[{"image":1,"face":0},{"image":0,"face":2}],[]],
            "source_face_assignments":[{"face":0,"source":1},{"face":2,"source":null},{"face":3}]}"#,
        )
        .unwrap();
        assert_eq!(s.source.mode, SourceFaceMode::Picked);
        assert_eq!(
            s.source.picks,
            [
                vec![
                    SourcePick { image: 1, face: 0 },
                    SourcePick { image: 0, face: 2 }
                ],
                vec![]
            ]
        );
        assert_eq!(
            s.source.assignments,
            [
                FaceAssignment {
                    face: 0,
                    source: Some(1)
                },
                FaceAssignment {
                    face: 2,
                    source: None
                },
                FaceAssignment {
                    face: 3,
                    source: None
                },
            ],
            "a source that is not named leaves the face alone"
        );
        let picked: Settings = serde_json::from_str(
            r#"{"source_face_targets":[{"samples":[{"frame":12,"bbox":[0.1,0.2,0.3,0.4]},{"bbox":[0,0,1,1]}]}],"source_face_rest":1}"#,
        )
        .unwrap();
        assert_eq!(picked.source.targets.len(), 1);
        assert_eq!(
            picked.source.targets[0].samples[0],
            TargetSample {
                frame: 12,
                bbox: [0.1, 0.2, 0.3, 0.4]
            }
        );
        assert_eq!(
            picked.source.targets[0].samples[1].frame, 0,
            "an image has one frame"
        );
        assert_eq!(picked.source.rest, Some(1));
        assert!(
            serde_json::from_str::<Settings>(
                r#"{"source_face_targets":[{"samples":[{"bbox":[0,0,1]}]}]}"#
            )
            .is_err()
        );
        assert!(serde_json::from_str::<Settings>(r#"{"source_face_mode":"some"}"#).is_err());
        assert!(
            !SourceSettings::default().casts(1),
            "one source face goes on every face"
        );
        assert!(s.source.casts(1) && SourceSettings::default().casts(2));
    }

    #[test]
    fn angles_and_margins_have_a_closed_wire_format() {
        let s: Settings = serde_json::from_str(r#"{"face_detector_angles":[0,90,270],"face_detector_margin":[1,2,3,4],"face_mask_padding":[5,6,7,8]}"#).unwrap();
        assert_eq!(
            s.detector.angles,
            BTreeSet::from([Angle::Deg0, Angle::Deg90, Angle::Deg270])
        );
        assert_eq!(
            s.detector.margin,
            Margin {
                top: 1,
                right: 2,
                bottom: 3,
                left: 4
            }
        );
        assert_eq!(
            serde_json::to_value(&s).unwrap()["face_mask_padding"],
            serde_json::json!([5, 6, 7, 8])
        );
        assert!(
            serde_json::from_str::<Settings>(r#"{"face_detector_angles":[45]}"#).is_err(),
            "an angle that is no quarter turn is rejected"
        );
        assert!(serde_json::from_str::<Settings>(r#"{"face_detector_margin":[1,2,3]}"#).is_err());
        assert_eq!(Angle::nearest(-90.0), Angle::Deg270);
        assert_eq!(Angle::nearest(359.0), Angle::Deg0);
        assert_eq!(Angle::nearest(134.0), Angle::Deg90);
    }

    #[test]
    fn the_wire_format_is_what_the_ui_sends() {
        let ui = r#"{"processors":["face_swapper","face_enhancer"],"face_mask_types":["box","occlusion"],"face_detector_model":"many",
            "face_detector_size":"320x320","face_selector_gender":"auto","face_selector_race":null,"face_selector_order":"large-small",
            "face_detector_margin":[0,10,0,10],"output_video_encoder":"libvpx-vp9","face_landmarker_model":"2dfan4",
            "face_debugger_items":["face-landmark-5/68"],"download_providers":["huggingface"]}"#;
        let s: Settings = serde_json::from_str(ui).unwrap();
        assert_eq!(
            s.processors,
            [Processor::FaceSwapper, Processor::FaceEnhancer]
        );
        assert!(s.detector.model.is_many());
        assert_eq!(s.detector.size, Size::square(320));
        assert!(s.selector.gender.is_some_and(|g| g.is_auto()));
        assert_eq!(s.selector.race, None);
        assert_eq!(s.output.video_encoder, VideoEncoder::LibvpxVp9);
        assert_eq!(
            s.runtime.download_providers,
            [DownloadProvider::Huggingface]
        );
    }

    #[test]
    fn units_follow_the_selected_processors_and_masks() {
        let mut s = Settings {
            processors: vec![Processor::FaceSwapper],
            ..Settings::default()
        };
        assert_eq!(
            names(&s.required_units()),
            [
                "face_detector:yolo_face",
                "face_landmarker:2dfan4",
                "face_landmarker:fan_68_5",
                "face_recognizer:arcface",
                "face_swapper:hyperswap_1a_256"
            ]
        );
        s.mask.types.insert(MaskType::Occlusion);
        s.detector.model = Ensemble::MANY;
        let units = s.required_units();
        assert!(
            names(&units).iter().any(|u| u == "face_masker:xseg_1")
                && names(&units).iter().any(|u| u == "face_detector:scrfd")
        );
        s.processors = vec![Processor::FrameEnhancer];
        assert_eq!(
            names(&s.required_units()),
            ["frame_enhancer:span_kendata_x4"],
            "whole-frame processors need no face models"
        );
    }

    #[test]
    fn a_painted_face_may_choose_settings_for_itself_but_only_those_of_a_face() {
        let ok = |json: &str| serde_json::from_str::<Settings>(json);
        let s = ok(r#"{"processors":["face_swapper"],"source_face_targets":[
            {"samples":[{"bbox":[0,0,1,1]}],"overrides":{"processors":["face_swapper","face_editor"],"face_editor_mouth_smile":0.5}},
            {"samples":[{"bbox":[0,0,1,1]}]}]}"#)
        .unwrap();
        assert!(
            s.has(Processor::FaceEditor),
            "a processor some face chose is in use"
        );
        assert!(!s.processors.contains(&Processor::FaceEditor));
        assert!(s.needs_faces());
        let groups = s.group_settings();
        assert_eq!(groups.len(), 2);
        assert!(groups[0].processors.contains(&Processor::FaceEditor));
        assert_eq!(groups[0].face_editor.mouth_smile.get(), 0.5);
        assert!(
            !groups[1].processors.contains(&Processor::FaceEditor),
            "the other follows the defaults"
        );
        assert!(
            groups[0].source.targets.is_empty(),
            "a face's settings have no painted faces of their own"
        );
        assert!(
            s.required_units()
                .iter()
                .any(|u| u.to_string().contains("face_editor")),
            "the models a face chose are needed"
        );
        for bad in [
            r#"{"output_format":"png"}"#, // not a face's to choose
            r#"{"face_detector_size":"320x320"}"#,
            r#"{"face_swapper_weigth":0.5}"#, // there is no such setting
            r#"{"face_enhancer_blend":1000}"#, // not a value it accepts
            r#"{"processors":["teleporter"]}"#,
        ] {
            let json = format!(r#"{{"source_face_targets":[{{"samples":[],"overrides":{bad}}}]}}"#);
            assert!(ok(&json).is_err(), "{bad}");
        }
        // a frame-wide processor is the same for every face
        let wide = ok(r#"{"source_face_targets":[{"samples":[],"overrides":{"processors":["frame_enhancer"]}}]}"#).unwrap();
        assert!(!wide.has(Processor::FrameEnhancer));
        assert_eq!(wide.group_settings()[0].processors, []);
    }
}
