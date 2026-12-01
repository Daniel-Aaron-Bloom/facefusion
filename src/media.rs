//! What kind of file a target is, read once from its extension.
//!
//! Everything after that works with the enums instead of re-reading the text: a container decides which codecs
//! a video can be written with, an image format decides whether the result keeps its transparency.

use crate::options::{AudioEncoder, OutputFormat, VideoEncoder};
use std::path::Path;

/// The video containers a target can come in (and a result is written in).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Container {
    Avi,
    M4v,
    Mkv,
    Mov,
    Mp4,
    Mpeg,
    Mxf,
    Webm,
    Wmv,
}

impl Container {
    pub fn from_extension(extension: &str) -> Option<Self> {
        Some(match extension.to_ascii_lowercase().as_str() {
            "avi" => Self::Avi,
            "m4v" => Self::M4v,
            "mkv" => Self::Mkv,
            "mov" => Self::Mov,
            "mp4" => Self::Mp4,
            "mpeg" => Self::Mpeg,
            "mxf" => Self::Mxf,
            "webm" => Self::Webm,
            "wmv" => Self::Wmv,
            _ => return None,
        })
    }

    pub const fn extension(self) -> &'static str {
        match self {
            Self::Avi => "avi",
            Self::M4v => "m4v",
            Self::Mkv => "mkv",
            Self::Mov => "mov",
            Self::Mp4 => "mp4",
            Self::Mpeg => "mpeg",
            Self::Mxf => "mxf",
            Self::Webm => "webm",
            Self::Wmv => "wmv",
        }
    }

    /// The MP4 family takes the `hvc1` tag for HEVC and `faststart`.
    pub const fn is_mp4_family(self) -> bool {
        matches!(self, Self::Mp4 | Self::Mov | Self::M4v)
    }

    /// The encoder this container can actually hold: some formats allow only one codec family.
    pub const fn video_encoder(self, wanted: VideoEncoder) -> VideoEncoder {
        match (self, wanted) {
            (Self::M4v | Self::Mpeg | Self::Mxf | Self::Wmv, _)
            | (Self::Mkv | Self::Mp4, VideoEncoder::Rawvideo)
            | (Self::Mov, VideoEncoder::LibvpxVp9) => VideoEncoder::Libx264,
            (Self::Webm, _) => VideoEncoder::LibvpxVp9,
            _ => wanted,
        }
    }

    pub const fn audio_encoder(self, wanted: AudioEncoder) -> AudioEncoder {
        match (self, wanted) {
            (Self::Avi, AudioEncoder::Libopus)
            | (Self::M4v | Self::Mpeg | Self::Wmv, _)
            | (Self::Mov, AudioEncoder::Flac | AudioEncoder::Libopus) => AudioEncoder::Aac,
            (Self::Mxf, _) => AudioEncoder::PcmS16le,
            (Self::Webm, _) => AudioEncoder::Libopus,
            _ => wanted,
        }
    }
}

/// The still image formats a result is written in: the one the target came in, when it is one of these.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFormat {
    Png,
    Jpeg,
    Webp,
    Bmp,
}

impl ImageFormat {
    pub fn from_extension(extension: &str) -> Option<Self> {
        match extension.to_ascii_lowercase().as_str() {
            "png" => Some(Self::Png),
            "jpg" | "jpeg" => Some(Self::Jpeg),
            "webp" => Some(Self::Webp),
            "bmp" => Some(Self::Bmp),
            _ => None,
        }
    }

    pub const fn extension(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpg",
            Self::Webp => "webp",
            Self::Bmp => "bmp",
        }
    }

    /// JPEG and BMP cannot carry the transparency the background remover produces.
    pub const fn keeps_alpha(self) -> bool {
        matches!(self, Self::Png | Self::Webp)
    }
}

/// A target, as its file name says: a video in one of the known containers, or else a still image
/// (written back in its own format when that is one we write, as PNG when not).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Media {
    Image(ImageFormat),
    Video(Container),
}

impl Media {
    pub fn of(name: impl AsRef<Path>) -> Self {
        let extension = name
            .as_ref()
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("");
        match Container::from_extension(extension) {
            Some(container) => Self::Video(container),
            None => Self::Image(ImageFormat::from_extension(extension).unwrap_or(ImageFormat::Png)),
        }
    }

    pub const fn is_video(self) -> bool {
        matches!(self, Self::Video(_))
    }

    /// What a result is written as: the target's own kind, unless `format` asks for another of the same kind (a still
    /// image cannot become a video, nor the other way round: that is ignored).
    pub fn written_as(self, format: Option<OutputFormat>) -> Self {
        match (self, format.map(OutputFormat::media)) {
            (Self::Image(_), Some(asked @ Self::Image(_)))
            | (Self::Video(_), Some(asked @ Self::Video(_))) => asked,
            _ => self,
        }
    }

    pub const fn extension(self) -> &'static str {
        match self {
            Self::Image(format) => format.extension(),
            Self::Video(container) => container.extension(),
        }
    }
}

impl OutputFormat {
    pub const fn media(self) -> Media {
        match self {
            Self::Png => Media::Image(ImageFormat::Png),
            Self::Jpg => Media::Image(ImageFormat::Jpeg),
            Self::Webp => Media::Image(ImageFormat::Webp),
            Self::Bmp => Media::Image(ImageFormat::Bmp),
            Self::Avi => Media::Video(Container::Avi),
            Self::M4v => Media::Video(Container::M4v),
            Self::Mkv => Media::Video(Container::Mkv),
            Self::Mov => Media::Video(Container::Mov),
            Self::Mp4 => Media::Video(Container::Mp4),
            Self::Mpeg => Media::Video(Container::Mpeg),
            Self::Mxf => Media::Video(Container::Mxf),
            Self::Webm => Media::Video(Container::Webm),
            Self::Wmv => Media::Video(Container::Wmv),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_format_of_the_targets_kind_changes_what_is_written() {
        let photo = Media::of("face.jpg");
        let clip = Media::of("clip.mp4");
        assert_eq!(photo.written_as(None), photo);
        assert_eq!(
            photo.written_as(Some(OutputFormat::Webp)),
            Media::Image(ImageFormat::Webp)
        );
        assert_eq!(
            clip.written_as(Some(OutputFormat::Webm)),
            Media::Video(Container::Webm)
        );
        assert_eq!(
            photo.written_as(Some(OutputFormat::Mkv)),
            photo,
            "an image does not become a video"
        );
        assert_eq!(clip.written_as(Some(OutputFormat::Png)), clip);
        for format in OutputFormat::ALL {
            assert_eq!(format.media().extension(), format.as_str());
        }
    }

    #[test]
    fn the_extension_decides_and_case_does_not_matter() {
        assert_eq!(Media::of("clip.MP4"), Media::Video(Container::Mp4));
        assert_eq!(Media::of("/a/b/clip.webm"), Media::Video(Container::Webm));
        assert_eq!(Media::of("face.JPG"), Media::Image(ImageFormat::Jpeg));
        assert_eq!(
            Media::of("face.tiff"),
            Media::Image(ImageFormat::Png),
            "not a format we write: PNG"
        );
        assert_eq!(Media::of("no-extension"), Media::Image(ImageFormat::Png));
        assert!(!Media::of("face.jpg").is_video());
    }

    #[test]
    fn a_container_names_itself_the_way_it_is_read() {
        for text in [
            "avi", "m4v", "mkv", "mov", "mp4", "mpeg", "mxf", "webm", "wmv",
        ] {
            assert_eq!(Container::from_extension(text).unwrap().extension(), text);
        }
    }

    #[test]
    fn a_container_only_holds_codecs_it_can() {
        assert_eq!(
            Container::Webm.video_encoder(VideoEncoder::Libx264),
            VideoEncoder::LibvpxVp9
        );
        assert_eq!(
            Container::Mkv.video_encoder(VideoEncoder::Rawvideo),
            VideoEncoder::Libx264
        );
        assert_eq!(
            Container::Mp4.video_encoder(VideoEncoder::Libx265),
            VideoEncoder::Libx265
        );
        assert_eq!(
            Container::Mov.audio_encoder(AudioEncoder::Flac),
            AudioEncoder::Aac
        );
        assert_eq!(
            Container::Mxf.audio_encoder(AudioEncoder::Aac),
            AudioEncoder::PcmS16le
        );
        assert_eq!(
            Container::Mkv.audio_encoder(AudioEncoder::Libopus),
            AudioEncoder::Libopus
        );
    }
}
