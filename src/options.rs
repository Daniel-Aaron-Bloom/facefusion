//! The closed sets of values the settings, the model registry and the job store use.
//!
//! Every enum serialises to the exact string the web UI and the stored job files have always used, so nothing
//! outside the Rust code changes. A value that is not in a set is now rejected where it enters the program (JSON
//! deserialisation) instead of silently selecting a default branch somewhere deep inside a processor.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Declares a fieldless enum together with its wire strings, `as_str`, `ALL`, `Display` and `FromStr`.
macro_rules! string_enum {
    ($(#[$meta:meta])* $vis:vis enum $name:ident { $($(#[$vmeta:meta])* $variant:ident = $text:literal),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
        $vis enum $name {
            $($(#[$vmeta])* #[serde(rename = $text)] $variant),+
        }

        impl $name {
            #[allow(dead_code)] // every set lists its members; not every set is iterated
            pub const ALL: &'static [$name] = &[$($name::$variant),+];

            pub const fn as_str(self) -> &'static str {
                match self { $($name::$variant => $text),+ }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl std::str::FromStr for $name {
            type Err = UnknownValue;

            fn from_str(text: &str) -> Result<Self, UnknownValue> {
                match text {
                    $($text => Ok($name::$variant),)+
                    _ => Err(UnknownValue { kind: stringify!($name), value: text.to_string() }),
                }
            }
        }
    };
}

/// A string that names no member of the set it was meant to belong to.
#[derive(Debug, PartialEq, Eq)]
pub struct UnknownValue {
    kind: &'static str,
    value: String,
}

impl UnknownValue {
    pub fn new(kind: &'static str, value: impl Into<String>) -> Self {
        Self {
            kind,
            value: value.into(),
        }
    }
}

impl fmt::Display for UnknownValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "`{}` is not a valid {}", self.value, self.kind)
    }
}

impl std::error::Error for UnknownValue {}

string_enum! {
    /// A family of models in the registry: the processors' own models and the analysers they lean on.
    /// Declared in alphabetical order, which is the order model lists are shown in.
    pub enum Module {
        AgeModifier = "age_modifier",
        BackgroundRemover = "background_remover",
        ContentAnalyser = "content_analyser",
        DeepSwapper = "deep_swapper",
        ExpressionRestorer = "expression_restorer",
        FaceClassifier = "face_classifier",
        FaceDetector = "face_detector",
        FaceEditor = "face_editor",
        FaceEnhancer = "face_enhancer",
        FaceLandmarker = "face_landmarker",
        FaceMasker = "face_masker",
        FaceRecognizer = "face_recognizer",
        FaceSwapper = "face_swapper",
        FrameColorizer = "frame_colorizer",
        FrameEnhancer = "frame_enhancer",
        LipSyncer = "lip_syncer",
        VoiceExtractor = "voice_extractor",
    }
}

impl Module {
    /// Models that analyse the picture or audio for a processor, as opposed to a processor's own models.
    /// `video_memory_strategy = strict` is what frees these.
    pub const fn is_analyser(self) -> bool {
        matches!(
            self,
            Self::ContentAnalyser
                | Self::FaceClassifier
                | Self::FaceDetector
                | Self::FaceLandmarker
                | Self::FaceMasker
                | Self::FaceRecognizer
                | Self::VoiceExtractor
        )
    }

    /// CoreML scores the NSFW classifiers wrongly, so they always run on the CPU.
    pub const fn cpu_only(self) -> bool {
        matches!(self, Self::ContentAnalyser)
    }
}

string_enum! {
    /// One step of the processing chain.
    pub enum Processor {
        AgeModifier = "age_modifier",
        BackgroundRemover = "background_remover",
        DeepSwapper = "deep_swapper",
        ExpressionRestorer = "expression_restorer",
        FaceDebugger = "face_debugger",
        FaceEditor = "face_editor",
        FaceEnhancer = "face_enhancer",
        FaceSwapper = "face_swapper",
        FrameColorizer = "frame_colorizer",
        FrameEnhancer = "frame_enhancer",
        LipSyncer = "lip_syncer",
    }
}

impl Processor {
    /// The registry module holding this processor's models (the debugger draws only and has none).
    pub const fn module(self) -> Option<Module> {
        Some(match self {
            Self::AgeModifier => Module::AgeModifier,
            Self::BackgroundRemover => Module::BackgroundRemover,
            Self::DeepSwapper => Module::DeepSwapper,
            Self::ExpressionRestorer => Module::ExpressionRestorer,
            Self::FaceDebugger => return None,
            Self::FaceEditor => Module::FaceEditor,
            Self::FaceEnhancer => Module::FaceEnhancer,
            Self::FaceSwapper => Module::FaceSwapper,
            Self::FrameColorizer => Module::FrameColorizer,
            Self::FrameEnhancer => Module::FrameEnhancer,
            Self::LipSyncer => Module::LipSyncer,
        })
    }

    /// Processors that work on detected faces (and so need the detector, landmarkers and recognizer).
    pub const fn needs_faces(self) -> bool {
        !matches!(
            self,
            Self::BackgroundRemover | Self::FrameColorizer | Self::FrameEnhancer
        )
    }
}

string_enum! {
    /// The five-point landmark layouts crops are aligned to.
    pub enum Template {
        Arcface112V1 = "arcface_112_v1",
        Arcface112V2 = "arcface_112_v2",
        Arcface128 = "arcface_128",
        DflWholeFace = "dfl_whole_face",
        Ffhq512 = "ffhq_512",
        Mtcnn512 = "mtcnn_512",
        Styleganex384 = "styleganex_384",
    }
}

string_enum! {
    /// The file format a result can be written in: a still image format for an image target, a container for a video.
    pub enum OutputFormat {
        Png = "png",
        Jpg = "jpg",
        Webp = "webp",
        Bmp = "bmp",
        Avi = "avi",
        M4v = "m4v",
        Mkv = "mkv",
        Mov = "mov",
        Mp4 = "mp4",
        Mpeg = "mpeg",
        Mxf = "mxf",
        Webm = "webm",
        Wmv = "wmv",
    }
}

string_enum! {
    pub enum FaceSelectorMode {
        Many = "many",
        One = "one",
        Reference = "reference",
        /// No face but the target faces that were picked (`source_face_targets`).
        Picked = "picked",
    }
}

string_enum! {
    /// What the source images are turned into: the faces that can be swapped in.
    pub enum SourceFaceMode {
        /// Every image's largest face, averaged into one identity (several photos of one person).
        Blend = "blend",
        /// Every image's largest face is an identity of its own.
        PerImage = "per-image",
        /// Every face of every image is an identity.
        All = "all",
        /// Only the faces listed in `source_face_picks`, in that order.
        Picked = "picked",
    }
}

string_enum! {
    pub enum FaceSelectorOrder {
        LeftRight = "left-right",
        RightLeft = "right-left",
        TopBottom = "top-bottom",
        BottomTop = "bottom-top",
        SmallLarge = "small-large",
        LargeSmall = "large-small",
        BestWorst = "best-worst",
        WorstBest = "worst-best",
    }
}

string_enum! {
    pub enum Gender {
        Female = "female",
        Male = "male",
    }
}

string_enum! {
    pub enum Race {
        White = "white",
        Black = "black",
        Latino = "latino",
        Asian = "asian",
        Indian = "indian",
        Arabic = "arabic",
    }
}

string_enum! {
    /// When loaded models are freed after a job.
    pub enum VideoMemoryStrategy {
        Tolerant = "tolerant",
        Moderate = "moderate",
        Strict = "strict",
    }
}

string_enum! {
    pub enum MaskType {
        Box = "box",
        Occlusion = "occlusion",
        Area = "area",
        Region = "region",
    }
}

string_enum! {
    pub enum MaskArea {
        UpperFace = "upper-face",
        LowerFace = "lower-face",
        Mouth = "mouth",
    }
}

string_enum! {
    /// Face-parser classes that can be kept in a region mask.
    pub enum MaskRegion {
        Skin = "skin",
        LeftEyebrow = "left-eyebrow",
        RightEyebrow = "right-eyebrow",
        LeftEye = "left-eye",
        RightEye = "right-eye",
        Glasses = "glasses",
        Nose = "nose",
        Mouth = "mouth",
        UpperLip = "upper-lip",
        LowerLip = "lower-lip",
    }
}

impl MaskRegion {
    /// The class index the BiSeNet face parser uses for this region.
    pub const fn class_id(self) -> usize {
        match self {
            Self::Skin => 1,
            Self::LeftEyebrow => 2,
            Self::RightEyebrow => 3,
            Self::LeftEye => 4,
            Self::RightEye => 5,
            Self::Glasses => 6,
            Self::Nose => 10,
            Self::Mouth => 11,
            Self::UpperLip => 12,
            Self::LowerLip => 13,
        }
    }
}

string_enum! {
    pub enum ExpressionArea {
        UpperFace = "upper-face",
        LowerFace = "lower-face",
    }
}

string_enum! {
    pub enum DebuggerItem {
        BoundingBox = "bounding-box",
        FaceLandmark5 = "face-landmark-5",
        FaceLandmark5To68 = "face-landmark-5/68",
        FaceLandmark68 = "face-landmark-68",
        FaceLandmark68To5 = "face-landmark-68/5",
        FaceMask = "face-mask",
    }
}

string_enum! {
    pub enum DetectorModel {
        Retinaface = "retinaface",
        Scrfd = "scrfd",
        YoloFace = "yolo_face",
        Yunet = "yunet",
    }
}

impl Members for DetectorModel {
    const MEMBERS: &'static [Self] = &[Self::Retinaface, Self::Scrfd, Self::YoloFace];
}

string_enum! {
    pub enum LandmarkerModel {
        Dfan4 = "2dfan4",
        Hrffa = "hrffa",
        PeppaWutz = "peppa_wutz",
    }
}

impl Members for LandmarkerModel {
    const MEMBERS: &'static [Self] = &[Self::Dfan4, Self::PeppaWutz];
}

string_enum! {
    /// A model file inside a registry unit (`sources` in `models.json`): what the processor calls it, not where it is
    /// stored. Most units have one file named after their module; a few have several, and the face detectors and
    /// landmarkers are keyed by the model.
    pub enum FileKey {
        AgeModifier = "age_modifier",
        BackgroundRemover = "background_remover",
        ContentAnalyser = "content_analyser",
        DeepSwapper = "deep_swapper",
        EmbeddingConverter = "embedding_converter",
        EyeRetargeter = "eye_retargeter",
        FaceClassifier = "face_classifier",
        FaceEnhancer = "face_enhancer",
        FaceOccluder = "face_occluder",
        FaceParser = "face_parser",
        FaceRecognizer = "face_recognizer",
        FaceSwapper = "face_swapper",
        Fan68From5 = "fan_68_5",
        FeatureExtractor = "feature_extractor",
        FrameColorizer = "frame_colorizer",
        FrameEnhancer = "frame_enhancer",
        Generator = "generator",
        Hrffa = "hrffa",
        LipRetargeter = "lip_retargeter",
        LipSyncer = "lip_syncer",
        MotionExtractor = "motion_extractor",
        PeppaWutz = "peppa_wutz",
        Retinaface = "retinaface",
        Scrfd = "scrfd",
        Stitcher = "stitcher",
        VoiceExtractor = "voice_extractor",
        YoloFace = "yolo_face",
        Yunet = "yunet",
        Dfan4 = "2dfan4",
    }
}

impl From<DetectorModel> for FileKey {
    fn from(model: DetectorModel) -> Self {
        match model {
            DetectorModel::Retinaface => Self::Retinaface,
            DetectorModel::Scrfd => Self::Scrfd,
            DetectorModel::YoloFace => Self::YoloFace,
            DetectorModel::Yunet => Self::Yunet,
        }
    }
}

impl From<LandmarkerModel> for FileKey {
    fn from(model: LandmarkerModel) -> Self {
        match model {
            LandmarkerModel::Dfan4 => Self::Dfan4,
            LandmarkerModel::Hrffa => Self::Hrffa,
            LandmarkerModel::PeppaWutz => Self::PeppaWutz,
        }
    }
}

string_enum! {
    pub enum OccluderModel {
        Xseg1 = "xseg_1",
        Xseg2 = "xseg_2",
        Xseg3 = "xseg_3",
    }
}

impl Members for OccluderModel {
    const MEMBERS: &'static [Self] = &[Self::Xseg1, Self::Xseg2, Self::Xseg3];
}

/// Models of one kind that can be run together (`many`), their results merged.
pub trait Members: Sized + 'static {
    /// What `many` runs.
    const MEMBERS: &'static [Self];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ManyTag {
    #[serde(rename = "many")]
    Many,
}

/// One model, or `"many"` for the whole ensemble of its kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Ensemble<T> {
    Many(ManyTag),
    Only(T),
}

impl<T: Members> Ensemble<T> {
    pub const MANY: Self = Self::Many(ManyTag::Many);

    pub const fn is_many(&self) -> bool {
        matches!(self, Self::Many(_))
    }

    /// The concrete models to run.
    pub fn models(&self) -> &[T] {
        match self {
            Self::Many(_) => T::MEMBERS,
            Self::Only(model) => std::slice::from_ref(model),
        }
    }
}

impl<T: fmt::Display> fmt::Display for Ensemble<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Many(_) => f.write_str("many"),
            Self::Only(model) => model.fmt(f),
        }
    }
}

string_enum! {
    pub enum ParserModel {
        BisenetResnet18 = "bisenet_resnet_18",
        BisenetResnet34 = "bisenet_resnet_34",
    }
}

string_enum! {
    pub enum VideoEncoder {
        Libx264 = "libx264",
        Libx264rgb = "libx264rgb",
        Libx265 = "libx265",
        LibvpxVp9 = "libvpx-vp9",
        H264Videotoolbox = "h264_videotoolbox",
        HevcVideotoolbox = "hevc_videotoolbox",
        H264Nvenc = "h264_nvenc",
        HevcNvenc = "hevc_nvenc",
        H264Amf = "h264_amf",
        HevcAmf = "hevc_amf",
        H264Qsv = "h264_qsv",
        HevcQsv = "hevc_qsv",
        Rawvideo = "rawvideo",
    }
}

impl VideoEncoder {
    /// Only VP9 in WebM carries an alpha plane.
    pub const fn keeps_alpha(self) -> bool {
        matches!(self, Self::LibvpxVp9)
    }

    pub const fn is_hevc(self) -> bool {
        matches!(
            self,
            Self::Libx265
                | Self::HevcNvenc
                | Self::HevcAmf
                | Self::HevcQsv
                | Self::HevcVideotoolbox
        )
    }
}

string_enum! {
    pub enum VideoPreset {
        Ultrafast = "ultrafast",
        Superfast = "superfast",
        Veryfast = "veryfast",
        Faster = "faster",
        Fast = "fast",
        Medium = "medium",
        Slow = "slow",
        Slower = "slower",
        Veryslow = "veryslow",
    }
}

string_enum! {
    pub enum AudioEncoder {
        Aac = "aac",
        Libmp3lame = "libmp3lame",
        Libopus = "libopus",
        Libvorbis = "libvorbis",
        Flac = "flac",
        PcmS16le = "pcm_s16le",
        PcmS32le = "pcm_s32le",
    }
}

string_enum! {
    /// Where a model runs. The declaration order is the preference order: when several are selected, ONNX Runtime
    /// tries them in this order, and the CPU stays the last resort for operators an accelerator cannot run.
    pub enum ExecutionProvider {
        Cuda = "cuda",
        Tensorrt = "tensorrt",
        Rocm = "rocm",
        Migraphx = "migraphx",
        Coreml = "coreml",
        Openvino = "openvino",
        Directml = "directml",
        Cpu = "cpu",
    }
}

impl ExecutionProvider {
    /// Providers that run on a numbered device; the UI offers a device field when one of them is selected.
    pub const fn has_devices(self) -> bool {
        !matches!(self, Self::Coreml | Self::Cpu)
    }
}

string_enum! {
    pub enum DownloadProvider {
        Github = "github",
        Huggingface = "huggingface",
    }
}

string_enum! {
    /// The `type` of a face swapper model: how its source identity is fed in.
    pub enum SwapperKind {
        Alphaface = "alphaface",
        Blendswap = "blendswap",
        Ghost = "ghost",
        Hififace = "hififace",
        Hyperswap = "hyperswap",
        Inswapper = "inswapper",
        Simswap = "simswap",
        Uniface = "uniface",
    }
}

string_enum! {
    pub enum RemoverKind {
        Ben = "ben",
        Birefnet = "birefnet",
        CorridorKey = "corridor_key",
        Isnet = "isnet",
        Modnet = "modnet",
        Ormbg = "ormbg",
        Rmbg = "rmbg",
        Silueta = "silueta",
        U2net = "u2net",
        U2netCloth = "u2net_cloth",
        U2netp = "u2netp",
    }
}

string_enum! {
    pub enum ColorizerKind {
        Ddcolor = "ddcolor",
        Deoldify = "deoldify",
    }
}

string_enum! {
    pub enum LipSyncerKind {
        Edtalk = "edtalk",
        Wav2lip = "wav2lip",
    }
}

string_enum! {
    /// "warm": one untimed pass first (models and caches hot). "cold": every timed pass starts from empty caches.
    pub enum BenchmarkMode {
        Warm = "warm",
        Cold = "cold",
    }
}

string_enum! {
    /// The example clips the benchmark can run on, smallest first.
    pub enum Resolution {
        P240 = "240p",
        P360 = "360p",
        P540 = "540p",
        P720 = "720p",
        P1080 = "1080p",
        P1440 = "1440p",
        P2160 = "2160p",
    }
}

string_enum! {
    /// Lifecycle folders of a stored job, in the order a job moves through them.
    pub enum JobStatus {
        Drafted = "drafted",
        Queued = "queued",
        Completed = "completed",
        Failed = "failed",
    }
}

string_enum! {
    pub enum StepStatus {
        Drafted = "drafted",
        Queued = "queued",
        Started = "started",
        Completed = "completed",
        Failed = "failed",
    }
}

string_enum! {
    /// Where webcam frames go: back to the browser, or out to a UDP listener or a virtual camera.
    pub enum WebcamMode {
        Inline = "inline",
        Udp = "udp",
        V4l2 = "v4l2",
    }
}

string_enum! {
    /// What a card in the queue is.
    pub enum JobKind {
        Run = "run",
        Job = "job",
        Benchmark = "benchmark",
    }
}

/// A rotation by a multiple of a quarter turn, the only ones faces are looked for at. Written as degrees.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "u32", into = "u32")]
pub enum Angle {
    Deg0,
    Deg90,
    Deg180,
    Deg270,
}

impl Angle {
    pub const ALL: [Angle; 4] = [Self::Deg0, Self::Deg90, Self::Deg180, Self::Deg270];

    pub const fn degrees(self) -> i32 {
        match self {
            Self::Deg0 => 0,
            Self::Deg90 => 90,
            Self::Deg180 => 180,
            Self::Deg270 => 270,
        }
    }

    /// The quarter turn closest to `degrees` (any angle, in either direction).
    pub fn nearest(degrees: f64) -> Self {
        Self::ALL[((degrees.rem_euclid(360.0) / 90.0).round() as usize) % 4]
    }
}

impl TryFrom<u32> for Angle {
    type Error = UnknownValue;

    fn try_from(degrees: u32) -> Result<Self, UnknownValue> {
        Self::ALL
            .into_iter()
            .find(|a| a.degrees() as u32 == degrees)
            .ok_or_else(|| UnknownValue::new("angle (0, 90, 180 or 270)", degrees.to_string()))
    }
}

impl From<Angle> for u32 {
    fn from(angle: Angle) -> u32 {
        angle.degrees() as u32
    }
}

/// A distance on each side of a picture. Written `[top, right, bottom, left]`, like CSS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(from = "[u32; 4]", into = "[u32; 4]")]
pub struct Margin {
    pub top: u32,
    pub right: u32,
    pub bottom: u32,
    pub left: u32,
}

impl From<[u32; 4]> for Margin {
    fn from([top, right, bottom, left]: [u32; 4]) -> Self {
        Self {
            top,
            right,
            bottom,
            left,
        }
    }
}

impl From<Margin> for [u32; 4] {
    fn from(m: Margin) -> Self {
        [m.top, m.right, m.bottom, m.left]
    }
}

/// An 8-bit colour with opacity. Written `[red, green, blue, alpha]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "[u8; 4]", into = "[u8; 4]")]
pub struct Rgba {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Rgba {
    /// The colour channels as floats, without the opacity.
    pub fn rgb_f32(self) -> [f32; 3] {
        [self.r, self.g, self.b].map(f32::from)
    }

    /// Opacity in 0..=1.
    pub fn opacity(self) -> f32 {
        f32::from(self.a) / 255.0
    }
}

impl From<[u8; 4]> for Rgba {
    fn from([r, g, b, a]: [u8; 4]) -> Self {
        Self { r, g, b, a }
    }
}

impl From<Rgba> for [u8; 4] {
    fn from(c: Rgba) -> Self {
        [c.r, c.g, c.b, c.a]
    }
}

/// A width × height that is written `"640x480"` in settings and job files.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Size {
    pub w: usize,
    pub h: usize,
}

impl Size {
    pub const fn new(w: usize, h: usize) -> Self {
        Self { w, h }
    }

    pub const fn square(side: usize) -> Self {
        Self { w: side, h: side }
    }
}

impl From<Size> for (usize, usize) {
    fn from(size: Size) -> Self {
        (size.w, size.h)
    }
}

impl fmt::Display for Size {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{}", self.w, self.h)
    }
}

impl std::str::FromStr for Size {
    type Err = UnknownValue;

    fn from_str(text: &str) -> Result<Self, UnknownValue> {
        let bad = || UnknownValue {
            kind: "size",
            value: text.to_string(),
        };
        let (w, h) = text.split_once('x').ok_or_else(bad)?;
        match (w.parse(), h.parse()) {
            (Ok(w), Ok(h)) => Ok(Self { w, h }),
            _ => Err(bad()),
        }
    }
}

impl Serialize for Size {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for Size {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AutoTag {
    #[serde(rename = "auto")]
    Auto,
}

/// A face-selector filter that either names a value or says "whatever the source face is" (`"auto"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Choice<T> {
    Auto(AutoTag),
    Only(T),
}

impl<T: Copy> Choice<T> {
    pub const AUTO: Self = Self::Auto(AutoTag::Auto);

    pub const fn is_auto(&self) -> bool {
        matches!(self, Self::Auto(_))
    }

    /// The named value, or `fallback` for `auto`.
    pub fn resolve(self, fallback: Option<T>) -> Option<T> {
        match self {
            Self::Auto(_) => fallback,
            Self::Only(value) => Some(value),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enums_round_trip_through_their_wire_strings() {
        for processor in Processor::ALL {
            assert_eq!(
                serde_json::to_string(processor).unwrap(),
                format!("\"{processor}\"")
            );
            assert_eq!(processor.as_str().parse(), Ok(*processor));
        }
        assert_eq!(
            serde_json::from_str::<VideoEncoder>("\"libvpx-vp9\"").unwrap(),
            VideoEncoder::LibvpxVp9
        );
        assert_eq!(
            serde_json::from_str::<DebuggerItem>("\"face-landmark-5/68\"").unwrap(),
            DebuggerItem::FaceLandmark5To68
        );
        assert!(serde_json::from_str::<MaskType>("\"circle\"").is_err());
        assert_eq!(
            "circle".parse::<MaskType>().unwrap_err().to_string(),
            "`circle` is not a valid MaskType"
        );
    }

    #[test]
    fn only_the_whole_frame_processors_skip_face_detection() {
        let faceless: Vec<_> = Processor::ALL
            .iter()
            .filter(|p| !p.needs_faces())
            .map(|p| p.as_str())
            .collect();
        assert_eq!(
            faceless,
            ["background_remover", "frame_colorizer", "frame_enhancer"]
        );
    }

    #[test]
    fn sizes_are_written_as_width_x_height() {
        let size: Size = serde_json::from_str("\"384x256\"").unwrap();
        assert_eq!(size, Size::new(384, 256));
        assert_eq!(serde_json::to_string(&size).unwrap(), "\"384x256\"");
        assert!(serde_json::from_str::<Size>("\"big\"").is_err());
    }

    #[test]
    fn choices_are_auto_or_a_value() {
        let auto: Choice<Gender> = serde_json::from_str("\"auto\"").unwrap();
        assert!(auto.is_auto());
        assert_eq!(auto.resolve(Some(Gender::Male)), Some(Gender::Male));
        let only: Choice<Gender> = serde_json::from_str("\"female\"").unwrap();
        assert_eq!(only.resolve(Some(Gender::Male)), Some(Gender::Female));
        assert!(serde_json::from_str::<Choice<Gender>>("\"other\"").is_err());
        assert_eq!(
            serde_json::to_string(&Choice::<Race>::AUTO).unwrap(),
            "\"auto\""
        );
    }
}
