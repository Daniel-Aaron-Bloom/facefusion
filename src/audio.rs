//! Audio for the lip syncer. The numerics follow scipy's
//! `stft` / `istft` / `resample` exactly, since the models were trained on their output.

use crate::options::FileKey;
use crate::{
    engine::Engine,
    error::{CancelExt, CancellationToken},
    ffmpeg::Args,
    infer::{self, Input},
    unit_id::UnitId,
    workspace::Workspace,
};
use anyhow::{Result, anyhow, bail};
use rustfft::{FftPlanner, num_complex::Complex};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

pub const AUDIO_EXTENSIONS: [&str; 6] = ["flac", "m4a", "mp3", "ogg", "opus", "wav"];
pub const MEL_FILTERS: usize = 80;
pub const AUDIO_STEP: usize = 16;
/// One audio frame: 80 mel bands × 16 time steps, row-major.
pub const FRAME_LEN: usize = MEL_FILTERS * AUDIO_STEP;

pub fn is_audio_name(name: impl AsRef<Path>) -> bool {
    let ext = name
        .as_ref()
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    AUDIO_EXTENSIONS.contains(&ext.as_str())
}

type C = Complex<f64>;

/// How a window ends: scipy's `sym` argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Symmetry {
    /// The window is symmetric about its middle (for filter design).
    Symmetric,
    /// The window is one period of a longer one (for spectral analysis; scipy's default for named windows).
    Periodic,
}

/// `scipy.signal.windows.hann`.
pub fn hann(n: usize, symmetry: Symmetry) -> Vec<f64> {
    let denom = if symmetry == Symmetry::Symmetric {
        (n - 1).max(1)
    } else {
        n
    } as f64;
    (0..n)
        .map(|k| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * k as f64 / denom).cos())
        .collect()
}

/// `scipy.signal.windows.triang` (symmetric).
pub fn triang(m: usize) -> Vec<f64> {
    if m == 0 {
        return vec![];
    }
    let half = m.div_ceil(2);
    let mut w: Vec<f64> = (1..=half)
        .map(|n| {
            if m.is_multiple_of(2) {
                (2 * n - 1) as f64 / m as f64
            } else {
                2.0 * n as f64 / (m + 1) as f64
            }
        })
        .collect();
    let tail: Vec<f64> = if m.is_multiple_of(2) {
        w.iter().rev().copied().collect()
    } else {
        w.iter().rev().skip(1).copied().collect()
    };
    w.extend(tail);
    w
}

fn rfft(planner: &mut FftPlanner<f64>, x: &[f64]) -> Vec<C> {
    let fft = planner.plan_fft_forward(x.len());
    let mut buf: Vec<C> = x.iter().map(|v| C::new(*v, 0.0)).collect();
    fft.process(&mut buf);
    buf.truncate(x.len() / 2 + 1);
    buf
}

/// Inverse of a one-sided spectrum to `n` real samples (`scipy.fft.irfft`).
fn irfft(planner: &mut FftPlanner<f64>, y: &[C], n: usize) -> Vec<f64> {
    let mut full: Vec<C> = (0..n)
        .map(|k| {
            if k < y.len() && k <= n / 2 {
                y[k]
            } else if k > n / 2 && n - k < y.len() {
                y[n - k].conj()
            } else {
                C::new(0.0, 0.0)
            }
        })
        .collect();
    // the imaginary parts of the DC (and Nyquist) bins are ignored by irfft
    full[0].im = 0.0;
    if n.is_multiple_of(2) && n / 2 < y.len() {
        full[n / 2].im = 0.0;
    }
    planner.plan_fft_inverse(n).process(&mut full);
    full.iter().map(|c| c.re / n as f64).collect()
}

/// Whether the transforms apply scipy's `scaling='spectrum'` factor (`window.sum()`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scaling {
    /// scipy's default.
    Spectrum,
    /// No factor, which is what facefusion's `compose_audio_chunk` nets out to when it transforms and back.
    Unscaled,
}

/// `scipy.signal.stft(x, nperseg, noverlap, window)` with the defaults facefusion relies on
/// (boundary = zeros, padded = True, one-sided). Returns `frames[time][freq]`.
/// With [`Scaling::Unscaled`] the result is not divided by `window.sum()`.
pub fn stft(
    x: &[f64],
    nperseg: usize,
    noverlap: usize,
    window: &[f64],
    scaling: Scaling,
) -> Vec<Vec<C>> {
    let step = nperseg - noverlap;
    let mut padded = vec![0.0; nperseg / 2];
    padded.extend_from_slice(x);
    padded.extend(std::iter::repeat_n(0.0, nperseg / 2));
    // nadd = (-(len - nperseg) % step) % nperseg
    let nadd = ((step - (padded.len() - nperseg) % step) % step) % nperseg;
    padded.extend(std::iter::repeat_n(0.0, nadd));
    let nseg = (padded.len() - nperseg) / step + 1;
    let k = if scaling == Scaling::Spectrum {
        1.0 / window.iter().sum::<f64>()
    } else {
        1.0
    };
    let mut planner = FftPlanner::new();
    (0..nseg)
        .map(|t| {
            let seg: Vec<f64> = padded[t * step..t * step + nperseg]
                .iter()
                .zip(window)
                .map(|(a, b)| a * b)
                .collect();
            rfft(&mut planner, &seg)
                .into_iter()
                .map(|c| c * k)
                .collect()
        })
        .collect()
}

/// `scipy.signal.istft` (boundary = True). With [`Scaling::Unscaled`] the `* window.sum()` factor is skipped.
pub fn istft(
    frames: &[Vec<C>],
    nperseg: usize,
    noverlap: usize,
    window: &[f64],
    scaling: Scaling,
) -> Vec<f64> {
    let step = nperseg - noverlap;
    let nseg = frames.len();
    let len = nperseg + (nseg - 1) * step;
    let (mut x, mut norm) = (vec![0.0; len], vec![0.0; len]);
    let k = if scaling == Scaling::Spectrum {
        window.iter().sum::<f64>()
    } else {
        1.0
    };
    let mut planner = FftPlanner::new();
    for (t, frame) in frames.iter().enumerate() {
        let sub = irfft(&mut planner, frame, nperseg);
        let at = t * step;
        for ((x, norm), (sample, w)) in x[at..]
            .iter_mut()
            .zip(&mut norm[at..])
            .zip(sub.iter().zip(window))
        {
            *x += sample * k * w;
            *norm += w * w;
        }
    }
    let (lo, hi) = (nperseg / 2, len - nperseg / 2);
    (lo..hi)
        .map(|i| x[i] / if norm[i] > 1e-10 { norm[i] } else { 1.0 })
        .collect()
}

/// `scipy.signal.resample` for real 1-D input.
pub fn resample(x: &[f64], num: usize) -> Vec<f64> {
    let nx = x.len();
    let mut planner = FftPlanner::new();
    let spectrum = rfft(&mut planner, x);
    let mut y = vec![C::new(0.0, 0.0); num / 2 + 1];
    let n = num.min(nx);
    let nyq = n / 2 + 1;
    let kept = nyq.min(y.len()).min(spectrum.len());
    y[..kept].copy_from_slice(&spectrum[..kept]);
    if n.is_multiple_of(2) {
        if num < nx {
            y[n / 2] *= 2.0;
        } else if nx < num {
            y[n / 2] *= 0.5;
        }
    }
    irfft(&mut planner, &y, num)
        .into_iter()
        .map(|v| v * num as f64 / nx as f64)
        .collect()
}

fn hertz_to_mel(h: f64) -> f64 {
    2595.0 * (1.0 + h / 700.0).log10()
}

fn mel_to_hertz(m: f64) -> f64 {
    700.0 * (10f64.powf(m / 2595.0) - 1.0)
}

/// `create_mel_filter_bank`: 80 triangular filters over 401 bins, 55–7600 Hz at 16 kHz.
pub fn mel_filter_bank() -> Vec<Vec<f64>> {
    let (rate, fmin, fmax, bins) = (16000.0, 55.0, 7600.0, 800usize);
    let (lo, hi) = (hertz_to_mel(fmin), hertz_to_mel(fmax));
    let points: Vec<f64> = (0..MEL_FILTERS + 2)
        .map(|i| lo + (hi - lo) * i as f64 / (MEL_FILTERS + 1) as f64)
        .collect();
    let indices: Vec<usize> = points
        .iter()
        .map(|m| ((bins + 1) as f64 * mel_to_hertz(*m) / rate).floor() as usize)
        .collect();
    let mut bank = vec![vec![0.0; bins / 2 + 1]; MEL_FILTERS];
    for (filter, edges) in bank.iter_mut().zip(indices.windows(2)) {
        let (start, end) = (edges[0], edges[1]);
        for (k, w) in triang(end - start).into_iter().enumerate() {
            filter[start + k] = w;
        }
    }
    bank
}

/// `create_spectrogram`: mel spectrogram, `[80][time]`.
pub fn spectrogram(audio: &[f64]) -> Vec<Vec<f64>> {
    let window = hann(800, Symmetry::Periodic); // scipy's default 'hann' window is periodic
    let frames = stft(audio, 800, 600, &window, Scaling::Spectrum);
    let bank = mel_filter_bank();
    let mags: Vec<Vec<f64>> = frames
        .iter()
        .map(|f| f.iter().map(|c| c.norm()).collect())
        .collect();
    bank.iter()
        .map(|filter| {
            mags.iter()
                .map(|frame| filter.iter().zip(frame).map(|(a, b)| a * b).sum())
                .collect()
        })
        .collect()
}

/// `prepare_audio` for mono input: peak-normalise, then pre-emphasis.
pub fn prepare_audio(audio: &[f64]) -> Vec<f64> {
    let peak = audio.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let scale = if peak > 0.0 { 1.0 / peak } else { 1.0 };
    let mut out = Vec::with_capacity(audio.len());
    let mut prev = 0.0;
    for v in audio {
        let x = v * scale;
        out.push(x - 0.97 * prev);
        prev = x;
    }
    out
}

/// The vocal track as one mel frame of [`FRAME_LEN`] values per video frame, stored back to back.
#[derive(Debug, Default)]
pub struct VoiceFrames(Vec<f32>);

impl VoiceFrames {
    pub fn len(&self) -> usize {
        self.0.len() / FRAME_LEN
    }

    pub fn get(&self, index: usize) -> Option<&[f32]> {
        self.0.get(index * FRAME_LEN..(index + 1) * FRAME_LEN)
    }

    /// Every frame, back to back.
    pub fn as_flat(&self) -> &[f32] {
        &self.0
    }

    pub fn last(&self) -> Option<&[f32]> {
        self.len().checked_sub(1).and_then(|i| self.get(i))
    }
}

/// `extract_audio_frames`: slices of the spectrogram, one per video frame.
pub fn extract_audio_frames(spec: &[Vec<f64>], fps: f64) -> VoiceFrames {
    let total = spec[0].len();
    let hop = MEL_FILTERS as f64 / fps;
    let mut frames = Vec::new();
    let mut i = 0usize;
    loop {
        let index = (i as f64 * hop) as usize; // numpy.arange(...).astype(int) truncates
        if index >= total {
            break;
        }
        i += 1;
        if index < AUDIO_STEP {
            continue;
        }
        let start = index - AUDIO_STEP;
        for row in spec {
            frames.extend(row[start..index].iter().map(|v| *v as f32));
        }
    }
    VoiceFrames(frames)
}

/* ---------------- ffmpeg audio input ---------------- */

/// 48 kHz stereo signed 16-bit samples (what the voice extractor expects).
pub fn read_audio(path: &Path) -> Result<Vec<[i16; 2]>> {
    let out = Args::quiet()
        .input(path)
        .args([
            "-vn",
            "-ar",
            "48000",
            "-sample_fmt",
            "s16",
            "-ac",
            "2",
            "-f",
            "s16le",
        ])
        .output(Path::new("-"))
        .run()?;
    if !out.status.success() {
        bail!(
            "cannot read audio: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(out
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| {
            [
                i16::from_le_bytes([b[0], b[1]]),
                i16::from_le_bytes([b[2], b[3]]),
            ]
        })
        .collect())
}

/* ---------------- voice extraction ---------------- */

const TRIM: usize = 3840;
const FRAME_SIZE: usize = 7680;
const FRAME_OVERLAP: usize = 6656;
const FREQ_KEEP: usize = 3072;
const BINS: usize = 256;

/// Real or imaginary part of a bin: the voice extractor takes them as separate planes.
#[derive(Clone, Copy)]
enum Part {
    Re = 0,
    Im = 1,
}

/// Where a bin lives in the voice extractor's `[window][channel × (re, im)][frequency][frame]` tensor.
const fn spectrum_index(
    window: usize,
    channel: usize,
    part: Part,
    frequency: usize,
    frame: usize,
) -> usize {
    ((window * 4 + channel * 2 + part as usize) * FREQ_KEEP + frequency) * BINS + frame
}

/// `extract_voice` for one chunk of audio: separate the vocals with the ONNX model.
fn extract_voice(engine: &Engine, unit: &UnitId, chunk: &[[i16; 2]]) -> Result<Vec<[f32; 2]>> {
    let shape = infer::input_shape(engine, unit, FileKey::VoiceExtractor, "input")?;
    let chunk_size = (shape[3] as usize - 1) * 1024;
    let n = chunk.len();
    let step = chunk_size - 2 * TRIM;
    let pad = step - n % step;
    let total = n + pad;

    // [channel][TRIM + n + pad + TRIM], scaled to -1..1
    let mut padded: [Vec<f64>; 2] = std::array::from_fn(|_| vec![0.0; total + 2 * TRIM]);
    for (ch, track) in padded.iter_mut().enumerate() {
        for (dst, s) in track[TRIM..].iter_mut().zip(chunk) {
            *dst = f64::from(s[ch]) / f64::from(i16::MAX);
        }
    }
    let windows: Vec<usize> = (0..total).step_by(step).collect();
    let window = hann(FRAME_SIZE, Symmetry::Symmetric);

    // decompose: STFT of every (window, channel) row → [window][4 = channel × (re, im)][3072][256]
    let mut input = vec![0f32; windows.len() * 4 * FREQ_KEEP * BINS];
    for (w, &start) in windows.iter().enumerate() {
        for (ch, samples) in padded.iter().enumerate() {
            let frames = stft(
                &samples[start..start + chunk_size],
                FRAME_SIZE,
                FRAME_OVERLAP,
                &window,
                Scaling::Unscaled,
            );
            if frames.len() != BINS {
                bail!(
                    "unexpected voice extractor geometry: {} frames",
                    frames.len()
                );
            }
            for (t, frame) in frames.iter().enumerate() {
                for (f, bin) in frame.iter().take(FREQ_KEEP).enumerate() {
                    input[spectrum_index(w, ch, Part::Re, f, t)] = bin.re as f32;
                    input[spectrum_index(w, ch, Part::Im, f, t)] = bin.im as f32;
                }
            }
        }
    }
    let out = infer::run(
        engine,
        unit,
        FileKey::VoiceExtractor,
        vec![Input::new(
            "input",
            vec![windows.len() as i64, 4, FREQ_KEEP as i64, BINS as i64],
            input,
        )],
    )?;
    let out = &out[0].data;

    // compose: back to the time domain, drop the trims, stitch the windows
    let mut voice: [Vec<f32>; 2] = std::array::from_fn(|_| vec![0.0; windows.len() * step]);
    for w in 0..windows.len() {
        for (ch, track) in voice.iter_mut().enumerate() {
            let frames: Vec<Vec<C>> = (0..BINS)
                .map(|t| {
                    (0..=TRIM)
                        .map(|f| {
                            if f < FREQ_KEEP {
                                C::new(
                                    f64::from(out[spectrum_index(w, ch, Part::Re, f, t)]),
                                    f64::from(out[spectrum_index(w, ch, Part::Im, f, t)]),
                                )
                            } else {
                                C::new(0.0, 0.0)
                            }
                        })
                        .collect()
                })
                .collect();
            let signal = istft(
                &frames,
                FRAME_SIZE,
                FRAME_OVERLAP,
                &window,
                Scaling::Unscaled,
            );
            for (sample, value) in track[w * step..(w + 1) * step]
                .iter_mut()
                .zip(&signal[TRIM..])
            {
                *sample = *value as f32;
            }
        }
    }
    let [left, right] = &voice;
    Ok(left
        .iter()
        .zip(right)
        .take(n)
        .map(|(l, r)| [*l, *r])
        .collect())
}

/// `batch_extract_voice`: overlapping chunks averaged together.
pub fn batch_extract_voice(
    engine: &Engine,
    unit: &UnitId,
    audio: &[[i16; 2]],
    chunk: usize,
    step: usize,
    cancel: &CancellationToken,
) -> Result<Vec<[f32; 2]>> {
    let n = audio.len();
    let (mut sum, mut count) = (vec![[0f32; 2]; n], vec![0f32; n]);
    for start in (0..n).step_by(step) {
        cancel.check()?;
        let end = (start + chunk).min(n);
        let voice = extract_voice(engine, unit, &audio[start..end])?;
        for (i, v) in voice.iter().enumerate() {
            sum[start + i][0] += v[0];
            sum[start + i][1] += v[1];
            count[start + i] += 1.0;
        }
    }
    Ok(sum
        .iter()
        .zip(&count)
        .map(|(s, c)| [s[0] / c, s[1] / c])
        .collect())
}

/// `read_voice`: the vocal track as mel frames, one per video frame at `fps`.
pub fn voice_frames(
    engine: &Engine,
    unit: &UnitId,
    path: &Path,
    fps: f64,
    cancel: &CancellationToken,
) -> Result<VoiceFrames> {
    let audio = read_audio(path)?;
    if audio.is_empty() {
        bail!("the audio file is empty");
    }
    let voice = batch_extract_voice(engine, unit, &audio, 240 * 1024, 180 * 1024, cancel)?;
    // prepare_voice: 48 kHz → 16 kHz (mono mix commutes with the linear resample), then pre-emphasis
    let mono: Vec<f64> = voice
        .iter()
        .map(|v| (f64::from(v[0]) + f64::from(v[1])) / 2.0)
        .collect();
    let resampled = resample(
        &mono,
        (mono.len() as f64 * 16000.0 / 48000.0).round() as usize,
    );
    let spec = spectrogram(&prepare_audio(&resampled));
    if spec.is_empty() || spec[0].is_empty() {
        return Err(anyhow!("the audio is too short"));
    }
    Ok(extract_audio_frames(&spec, fps))
}

/// What a cached vocal track was made from: the file, the frame rate (to four decimals) and the extractor model.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct VoiceKey {
    path: PathBuf,
    ten_thousandths_fps: u64,
    model: String,
}

/// Voice frames are expensive (a neural net over the whole track), so keep them per file + fps + model.
pub fn cached_voice_frames(
    ws: &Workspace,
    path: &Path,
    fps: f64,
    model: &str,
    cancel: &CancellationToken,
) -> Result<Arc<VoiceFrames>> {
    let key = VoiceKey {
        path: path.to_path_buf(),
        ten_thousandths_fps: (fps * 10_000.0).round() as u64,
        model: model.to_string(),
    };
    ws.voices.get_or_try_insert_with(key, || {
        Ok(Arc::new(voice_frames(
            &ws.engine,
            &UnitId::new(crate::options::Module::VoiceExtractor, model),
            path,
            fps,
            cancel,
        )?))
    })
}

pub fn empty_frame() -> Vec<f32> {
    vec![0.0; FRAME_LEN]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn fixture() -> Value {
        serde_json::from_str(include_str!("../tests/fixtures/audio.json")).unwrap()
    }
    fn vec1(v: &Value) -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    }
    fn vec2(v: &Value) -> Vec<Vec<f64>> {
        v.as_array().unwrap().iter().map(vec1).collect()
    }
    fn close(a: &[f64], b: &[f64], tol: f64, what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: length");
        let worst = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        assert!(worst < tol, "{what}: max abs difference {worst}");
    }
    fn complex_frames(v: &Value) -> Vec<Vec<C>> {
        let (re, im) = (vec2(&v["re"]), vec2(&v["im"]));
        re.iter()
            .zip(&im)
            .map(|(r, i)| r.iter().zip(i).map(|(a, b)| C::new(*a, *b)).collect())
            .collect()
    }

    #[test]
    fn stft_matches_scipy_periodic_hann() {
        let f = fixture();
        let want = complex_frames(&f["stft_periodic_800"]);
        let got = stft(
            &vec1(&f["x"]),
            800,
            600,
            &hann(800, Symmetry::Periodic),
            Scaling::Spectrum,
        );
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            close(
                &g.iter().map(|c| c.re).collect::<Vec<_>>(),
                &w.iter().map(|c| c.re).collect::<Vec<_>>(),
                1e-8,
                "stft re",
            );
            close(
                &g.iter().map(|c| c.im).collect::<Vec<_>>(),
                &w.iter().map(|c| c.im).collect::<Vec<_>>(),
                1e-8,
                "stft im",
            );
        }
    }

    #[test]
    fn stft_istft_match_scipy_symmetric_hann() {
        let f = fixture();
        let x = vec1(&f["x"]);
        let win = hann(64, Symmetry::Symmetric);
        let got = stft(&x[..1000], 64, 48, &win, Scaling::Spectrum);
        let want = complex_frames(&f["stft_sym_64"]);
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            close(
                &g.iter().map(|c| c.re).collect::<Vec<_>>(),
                &w.iter().map(|c| c.re).collect::<Vec<_>>(),
                1e-8,
                "re",
            );
        }
        close(
            &istft(&want, 64, 48, &win, Scaling::Spectrum),
            &vec1(&f["istft_sym_64"]),
            1e-8,
            "istft",
        );
    }

    #[test]
    fn resample_matches_scipy() {
        let f = fixture();
        let x = vec1(&f["x"]);
        close(
            &resample(&x[..960], 320),
            &vec1(&f["resample_down_even"]),
            1e-8,
            "even",
        );
        close(
            &resample(&x[..1001], 334),
            &vec1(&f["resample_down_odd"]),
            1e-8,
            "odd",
        );
    }

    #[test]
    fn mel_bank_matches_reference() {
        let f = fixture();
        let bank = mel_filter_bank();
        assert_eq!(
            bank.len() as u64,
            f["mel_bank_checks"]["shape"][0].as_u64().unwrap()
        );
        assert!(
            (bank.iter().flatten().sum::<f64>() - f["mel_bank_checks"]["sum"].as_f64().unwrap())
                .abs()
                < 1e-9
        );
        close(
            &bank[40],
            &vec1(&f["mel_bank_checks"]["row40"]),
            1e-9,
            "row 40",
        );
    }

    #[test]
    fn spectrogram_and_frames_match_reference() {
        let f = fixture();
        let x = vec1(&f["x"]);
        close(
            &prepare_audio(&x),
            &vec1(&f["prepared"]),
            1e-9,
            "prepare_audio",
        );
        let spec = spectrogram(&prepare_audio(&x));
        let want = vec2(&f["spec"]);
        for (g, w) in spec.iter().zip(&want) {
            close(g, w, 1e-7, "spectrogram row");
        }
        let frames = extract_audio_frames(&spec, 25.0);
        assert_eq!(frames.len() as u64, f["frames_total"].as_u64().unwrap());
        let first: Vec<f64> = frames
            .get(0)
            .unwrap()
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        let want_first: Vec<f64> = vec2(&f["frame_0"]).into_iter().flatten().collect();
        close(&first, &want_first, 1e-4, "first frame");
        let last: Vec<f64> = frames
            .last()
            .unwrap()
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        let want_last: Vec<f64> = vec2(&f["frame_last"]).into_iter().flatten().collect();
        close(&last, &want_last, 1e-4, "last frame");
    }

    /// Needs the real kim_vocal_2 model and a clip: compares against reference frames. Run with:
    /// `FF_VOICE_WAV=… FF_VOICE_REF=… FF_VOICE_OUT=… cargo test voice_pipeline -- --ignored --nocapture`
    #[test]
    #[ignore = "needs the voice extractor in .assets/models and FF_VOICE_WAV, FF_VOICE_REF and FF_VOICE_OUT"]
    fn voice_pipeline_matches_reference() {
        let (wav, reference, out) = (
            std::env::var("FF_VOICE_WAV").unwrap(),
            std::env::var("FF_VOICE_REF").unwrap(),
            std::env::var("FF_VOICE_OUT").unwrap(),
        );
        let registry = crate::registry::Registry::load(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".assets/models"),
        )
        .unwrap();
        let unit_id = UnitId::new(crate::options::Module::VoiceExtractor, "kim_vocal_2");
        let unit = registry.unit(&unit_id).unwrap();
        let engine =
            crate::engine::Engine::new(std::path::PathBuf::from("/tmp/ff-test-cache"), false)
                .unwrap();
        engine
            .load_unit(unit, std::path::Path::new(".assets/models"), 1)
            .unwrap();
        let frames = voice_frames(
            &engine,
            &unit_id,
            std::path::Path::new(&wav),
            25.0,
            &CancellationToken::new(),
        )
        .unwrap();
        let flat: Vec<u8> = frames
            .as_flat()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        std::fs::write(&out, flat).unwrap();
        let want: Vec<f32> = std::fs::read(&reference)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let got: Vec<f32> = frames.as_flat().to_vec();
        assert_eq!(got.len(), want.len(), "frame count differs");
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mean = want.iter().sum::<f32>() / want.len() as f32;
        println!(
            "frames: {}, max abs diff {worst:.3e}, mean magnitude {mean:.3e}",
            frames.len()
        );
        assert!(
            worst < 1e-3 * want.iter().copied().fold(0.0, f32::max),
            "diverges from the reference output"
        );
    }
}
