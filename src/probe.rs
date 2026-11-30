//! What `ffprobe` says about a video: size as displayed, frame rate, length and whether there is sound.

use crate::options::Size;
use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::{path::Path, process::Command};

#[derive(Clone, Debug, Serialize)]
pub struct VideoMeta {
    pub width: usize,
    pub height: usize,
    pub fps: f64,
    pub frames: u64,
    pub duration: f64,
    pub has_audio: bool,
    /// HDR transfer (PQ or HLG): frames have to be tone mapped to look right as plain RGB.
    pub hdr: bool,
}

impl VideoMeta {
    pub const fn size(&self) -> Size {
        Size::new(self.width, self.height)
    }
}

/// The part of `ffprobe -show_streams -show_format -of json` that is read.
#[derive(Debug, Deserialize)]
struct Probe {
    streams: Option<Vec<Stream>>,
    #[serde(default)]
    format: Format,
}

#[derive(Debug, Default, Deserialize)]
struct Format {
    duration: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Stream {
    codec_type: Option<CodecType>,
    width: Option<usize>,
    height: Option<usize>,
    avg_frame_rate: Option<String>,
    r_frame_rate: Option<String>,
    duration: Option<String>,
    color_transfer: Option<String>,
    #[serde(default)]
    disposition: Disposition,
    #[serde(default)]
    side_data_list: Vec<SideData>,
    #[serde(default)]
    tags: Tags,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum CodecType {
    Video,
    Audio,
    #[serde(other)]
    Other,
}

#[derive(Debug, Default, Deserialize)]
struct Disposition {
    #[serde(default)]
    attached_pic: u8,
}

#[derive(Debug, Deserialize)]
struct SideData {
    rotation: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
struct Tags {
    rotate: Option<String>,
}

impl Stream {
    fn is(&self, kind: CodecType) -> bool {
        self.codec_type == Some(kind)
    }

    /// Degrees the player turns the picture by; ffmpeg applies it, so sizes are reported turned.
    fn rotation(&self) -> f64 {
        self.side_data_list
            .iter()
            .find_map(|d| d.rotation)
            .or_else(|| self.tags.rotate.as_deref().and_then(|r| r.parse().ok()))
            .unwrap_or(0.0)
    }
}

/// `30000/1001` or `25` as frames per second (0 when it is neither).
pub fn parse_rate(rate: &str) -> f64 {
    match rate.split_once('/') {
        Some((n, d)) => {
            let (n, d): (f64, f64) = (n.parse().unwrap_or(0.0), d.parse().unwrap_or(0.0));
            if d > 0.0 { n / d } else { 0.0 }
        }
        None => rate.parse().unwrap_or(0.0),
    }
}

fn parse_probe(probe: &Probe) -> Result<VideoMeta> {
    let streams = probe
        .streams
        .as_deref()
        .ok_or_else(|| anyhow!("no streams"))?;
    let video = streams
        .iter()
        .find(|s| s.is(CodecType::Video) && s.disposition.attached_pic == 0)
        .ok_or_else(|| anyhow!("no video stream"))?;
    let rate = |text: &Option<String>| text.as_deref().map_or(0.0, parse_rate);
    let mut fps = rate(&video.avg_frame_rate);
    if fps <= 0.0 {
        fps = rate(&video.r_frame_rate);
    }
    if fps <= 0.0 {
        bail!("cannot determine the frame rate");
    }
    let seconds = |text: &Option<String>| text.as_deref().and_then(|d| d.parse::<f64>().ok());
    let duration = seconds(&probe.format.duration)
        .or_else(|| seconds(&video.duration))
        .unwrap_or(0.0);
    let (mut width, mut height) = (video.width.unwrap_or(0), video.height.unwrap_or(0));
    if (video.rotation().abs() as i64) % 180 == 90 {
        std::mem::swap(&mut width, &mut height);
    }
    Ok(VideoMeta {
        width,
        height,
        fps,
        frames: (duration * fps).round() as u64,
        duration,
        has_audio: streams.iter().any(|s| s.is(CodecType::Audio)),
        hdr: matches!(
            video.color_transfer.as_deref(),
            Some("smpte2084" | "arib-std-b67")
        ),
    })
}

pub fn probe(path: &Path) -> Result<VideoMeta> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .context("ffprobe is not installed or not on PATH")?;
    if !out.status.success() {
        bail!(
            "ffprobe failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    parse_probe(&serde_json::from_slice(&out.stdout).context("unreadable ffprobe output")?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(json: serde_json::Value) -> Result<VideoMeta> {
        parse_probe(&serde_json::from_value(json)?)
    }

    #[test]
    fn parses_probe_with_rotation_and_audio() {
        let m = parse(serde_json::json!({
            "streams": [
                { "codec_type": "video", "width": 1920, "height": 1080, "avg_frame_rate": "30000/1001", "disposition": { "attached_pic": 0 }, "side_data_list": [{ "rotation": -90 }], "color_transfer": "bt709" },
                { "codec_type": "audio" }
            ],
            "format": { "duration": "10.01" }
        }))
        .unwrap();
        assert_eq!((m.width, m.height), (1080, 1920));
        assert!((m.fps - 29.97).abs() < 0.01);
        assert_eq!(m.frames, 300);
        assert!(m.has_audio);
        assert!(!m.hdr);
    }

    #[test]
    fn pq_and_hlg_are_hdr() {
        for transfer in ["smpte2084", "arib-std-b67"] {
            let m = parse(serde_json::json!({ "streams": [{ "codec_type": "video", "avg_frame_rate": "25/1", "color_transfer": transfer }] })).unwrap();
            assert!(m.hdr, "{transfer}");
        }
    }

    #[test]
    fn old_files_carry_the_rotation_in_a_tag_and_the_rate_in_r_frame_rate() {
        let m = parse(serde_json::json!({
            "streams": [{ "codec_type": "video", "width": 640, "height": 360, "avg_frame_rate": "0/0", "r_frame_rate": "25/1", "tags": { "rotate": "90" }, "duration": "2.0" }]
        }))
        .unwrap();
        assert_eq!((m.width, m.height, m.frames), (360, 640, 50));
        assert!(!m.has_audio);
        assert!(!m.hdr);
    }

    #[test]
    fn cover_art_is_not_the_video() {
        let error = parse(serde_json::json!({ "streams": [{ "codec_type": "video", "avg_frame_rate": "1/1", "disposition": { "attached_pic": 1 } }] })).unwrap_err();
        assert_eq!(error.to_string(), "no video stream");
        assert_eq!(
            parse(serde_json::json!({})).unwrap_err().to_string(),
            "no streams"
        );
        assert!(parse(serde_json::json!({ "streams": [{ "codec_type": "video", "avg_frame_rate": "0/0" }] })).is_err(), "no frame rate");
    }
}
