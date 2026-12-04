//! How CoreML runs each model file, and the background tuning that finds out.
//!
//! CoreML has two model formats and three sets of compute units, and no one setup suits every model (measured on an
//! M4 Max, macOS 27):
//!
//! * The NeuralNetwork format, ONNX Runtime's default, computes in half precision on the GPU and the Neural Engine,
//!   and some models come out badly wrong that way (u2netp, modnet, silueta's NaNs, gfpgan on the Neural Engine).
//! * As an ML Program most models are exact and often faster (gfpgan 76 ms instead of 596), but MPSGraph kills the
//!   whole process on bisenet_resnet_34, and ben_2 comes out wrong.
//! * The Neural Engine is only quicker for small models, and its compiler, one service for the whole machine, can work
//!   for hours on a large one while no other model can load on it. The fp16 real_esrgan only builds with it allowed.
//!
//! So every model file starts with a [`Setup`] that is known not to crash: the measured one from [`default_setup`], or
//! the NeuralNetwork format on CPU and GPU for a model nobody measured. Once it is loaded, the tuner tries the others
//! in a separate process (see [`run_trials`]), so that a setup that aborts costs a child process and not the server,
//! compares each one's outputs with the CPU's, and keeps the fastest that is accurate ([`choose`]). The verdicts are
//! kept per model file and macOS version ([`Verdicts`]): a new macOS build can fix or break things.

use crate::{options::Size, registry::Precision};
use anyhow::{Context, Result, bail};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, VecDeque},
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Arc, OnceLock, mpsc},
    time::{Duration, Instant, UNIX_EPOCH},
};

/// How one model file runs when CoreML is the selected provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Setup {
    /// Not on CoreML at all: ONNX Runtime's own CPU provider.
    Cpu,
    /// The NeuralNetwork format on the CPU and GPU.
    Gpu,
    /// An ML Program on the CPU and GPU.
    GpuProgram,
    /// The NeuralNetwork format, with the Neural Engine allowed besides the CPU and GPU (ONNX Runtime's default).
    All,
    /// An ML Program, with the Neural Engine allowed besides the CPU and GPU.
    AllProgram,
}

impl Setup {
    /// What the tuner tries besides the CPU, which every trial measures as its reference.
    pub const ACCELERATED: [Self; 4] = [Self::Gpu, Self::GpuProgram, Self::All, Self::AllProgram];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::GpuProgram => "gpu_program",
            Self::All => "all",
            Self::AllProgram => "all_program",
        }
    }

    fn parse(name: &str) -> Option<Self> {
        [
            Self::Cpu,
            Self::Gpu,
            Self::GpuProgram,
            Self::All,
            Self::AllProgram,
        ]
        .into_iter()
        .find(|s| s.name() == name)
    }

    pub const fn uses_neural_engine(self) -> bool {
        matches!(self, Self::All | Self::AllProgram)
    }

    /// The CoreML provider for this setup; `None` for [`Setup::Cpu`]. Each setup compiles into its own cache folder
    /// under `cache_dir`: the compiled model of one format must never be loaded as the other.
    #[cfg(target_os = "macos")]
    pub fn provider(self, cache_dir: &Path) -> Option<ort::ep::ExecutionProviderDispatch> {
        use ort::ep::{
            self,
            coreml::{ComputeUnits, ModelFormat},
        };
        let (units, format) = match self {
            Self::Cpu => return None,
            Self::Gpu => (ComputeUnits::CPUAndGPU, ModelFormat::NeuralNetwork),
            Self::GpuProgram => (ComputeUnits::CPUAndGPU, ModelFormat::MLProgram),
            Self::All => (ComputeUnits::All, ModelFormat::NeuralNetwork),
            Self::AllProgram => (ComputeUnits::All, ModelFormat::MLProgram),
        };
        let cache = cache_dir.join("coreml").join(self.name());
        Some(
            ep::CoreML::default()
                .with_specialization_strategy(ep::coreml::SpecializationStrategy::FastPrediction)
                .with_compute_units(units)
                .with_model_format(format)
                .with_model_cache_dir(cache.to_string_lossy())
                .build(),
        )
    }
}

impl std::fmt::Display for Setup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// The model files CoreML cannot take: it splits these BiRefNet background removers (rmbg_2.0 is one too) into
/// hundreds of pieces; the Neural Engine compiles some of them for hours, and on the GPU they fail or take minutes a
/// frame. The CPU runs them in seconds. They are not tuned either: a trial would only take the GPU for minutes.
fn defeats_coreml(stem: &str) -> bool {
    matches!(stem, "rmbg_2.0" | "birefnet_general" | "birefnet_portrait")
}

/// The setup a model file starts with, by its file name without the extension. These were measured; a file that was
/// not gets the one that is known never to crash: the NeuralNetwork format on the CPU and GPU, or for a half precision
/// model an ML Program (the format half precision needs).
pub fn default_setup(stem: &str, precision: Precision) -> Setup {
    match stem {
        _ if defeats_coreml(stem) => Setup::Cpu,
        // twice as fast on the CPU as on the GPU, and wrong as an ML Program
        "ben_2"
        // fails to build in every setup
        | "ddcolor" => Setup::Cpu,
        // as an ML Program on the GPU the build fails; with the Neural Engine it is five times the CPU's speed
        "real_esrgan_x2_fp16" => Setup::AllProgram,
        // as ML Programs these are exact where the NeuralNetwork format is not (u2netp, modnet and silueta come out
        // wrong), and as fast or faster: gfpgan 76 ms instead of 596, kim_vocal_2 64 instead of 391
        "yoloface_8n"
        | "retinaface_10g"
        | "arcface_w600k_r50"
        | "xseg_1"
        | "gfpgan_1.4"
        | "fran"
        | "live_portrait_feature_extractor"
        | "live_portrait_motion_extractor"
        | "live_portrait_generator"
        | "kim_vocal_2"
        | "modnet"
        | "u2netp"
        | "silueta" => Setup::GpuProgram,
        _ if precision == Precision::Half => Setup::GpuProgram,
        // bisenet_resnet_34 is here on purpose: as an ML Program MPSGraph aborts the process
        _ => Setup::Gpu,
    }
}

/// Whether the tuner may try other setups for the file.
pub fn tunable(stem: &str) -> bool {
    !defeats_coreml(stem)
}

/// The file name of a model without its extension, which is what [`default_setup`] knows models by.
pub fn stem(path: &Path) -> &str {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
}

/// Larger files are not tried on the Neural Engine: its compiler cannot be stopped (it goes on after the process that
/// asked is gone) and on a large model it can take hours, during which no other model on the machine can load on it.
pub const NEURAL_ENGINE_LIMIT: u64 = 100 << 20;

/// Outputs this close to the CPU's are taken as the same result: 45 dB is an error of half a level of an 8-bit image.
pub const MIN_PSNR: f64 = 45.0;

/// What [`Trial::psnr`] is for an exact result (and the CPU's own).
const EXACT: f64 = 999.0;

/// The CPU also decodes the frames, does the work between the models and runs the other worker threads, so it has to
/// be clearly faster than the best accelerated setup to be chosen: its time counts this much more.
const CPU_HANDICAP: f64 = 1.25;

/// A trial times one model alone, but a job runs several at once on several threads, and the large ones wait for the
/// GPU. A small model the Neural Engine runs (in the NeuralNetwork format: an ML Program allowed on it mostly runs on
/// the GPU anyway) leaves the GPU to them, so its time counts this much less. Measured on the 270-frame swap at 8
/// threads: 5.7 s with the face detector and landmarkers on the GPU, 4.9 s with them on the Neural Engine (and 0.9 s
/// slower at 1 thread). The face detector is 2.1 ms on the GPU and 3.4 ms on the Neural Engine alone, and has to go
/// there all the same.
const NEURAL_ENGINE_BONUS: f64 = 0.5;

/// Bump to tune every model again (when what a trial measures or how the choice is made changes).
const TUNING_VERSION: u32 = 1;

/// What a trial of one setup measured.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Trial {
    pub setup: Setup,
    /// The fastest of the timed runs, in milliseconds (the first run, which may still compile, is not timed).
    #[serde(default)]
    pub ms: f64,
    /// The worst over the model's outputs of how close they come to the CPU's, as a peak signal to noise ratio over
    /// the CPU output's range: [`EXACT`] for the same result, 0 for an output that is not finite or an integer output
    /// that differs.
    #[serde(default)]
    pub psnr: f64,
    /// Why the setup could not be measured: it did not build, did not run, crashed the process or took too long.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl Trial {
    fn failed(setup: Setup, error: String) -> Self {
        Self {
            setup,
            ms: 0.0,
            psnr: 0.0,
            error: Some(error),
        }
    }

    pub fn is_usable(&self) -> bool {
        self.error.is_none() && self.psnr >= MIN_PSNR
    }
}

impl std::fmt::Display for Trial {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.error {
            Some(error) => write!(f, "{} failed ({error})", self.setup),
            None if self.psnr >= EXACT => write!(f, "{} {:.1} ms", self.setup, self.ms),
            None => write!(f, "{} {:.1} ms at {:.0} dB", self.setup, self.ms, self.psnr),
        }
    }
}

/// The setup to use after `trials`: the fastest whose results match the CPU's (the CPU, the reference, always does).
/// The CPU's time counts for more and the Neural Engine's for less, see [`CPU_HANDICAP`] and [`NEURAL_ENGINE_BONUS`];
/// so does a tie (a model too small to time). `None` when nothing was measured.
pub fn choose(trials: &[Trial]) -> Option<Setup> {
    let weight = |t: &Trial| match t.setup {
        Setup::Cpu => CPU_HANDICAP,
        Setup::All => NEURAL_ENGINE_BONUS,
        _ => 1.0,
    };
    trials
        .iter()
        .filter(|t| t.is_usable())
        .min_by(|a, b| {
            (a.ms * weight(a))
                .total_cmp(&(b.ms * weight(b)))
                .then(weight(a).total_cmp(&weight(b)))
        })
        .map(|t| t.setup)
}

/// The tuner's verdicts, one per model file, kept in `<cache>/coreml/verdicts.json`.
pub struct Verdicts {
    path: PathBuf,
    saved: Mutex<BTreeMap<String, Verdict>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Verdict {
    /// What the verdict holds for (see [`fingerprint`]): another model file or macOS version is tuned again.
    fingerprint: String,
    setup: Setup,
    /// What was measured, for whoever wonders why (empty when the file could not be tried).
    #[serde(default)]
    trials: Vec<Trial>,
}

impl Verdicts {
    pub fn new(cache_dir: &Path) -> Self {
        let path = cache_dir.join("coreml").join("verdicts.json");
        let saved = std::fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default();
        Self {
            path,
            saved: Mutex::new(saved),
        }
    }

    /// The tuned setup of the model file at `path`, if it was tuned as it is now on this macOS.
    pub fn get(&self, path: &Path) -> Option<Setup> {
        let fingerprint = fingerprint(path)?;
        let saved = self.saved.lock();
        saved
            .get(&key(path))
            .filter(|v| v.fingerprint == fingerprint)
            .map(|v| v.setup)
    }

    pub fn put(&self, path: &Path, setup: Setup, trials: Vec<Trial>) {
        let Some(fingerprint) = fingerprint(path) else {
            return;
        };
        let text = {
            let mut saved = self.saved.lock();
            saved.insert(
                key(path),
                Verdict {
                    fingerprint,
                    setup,
                    trials,
                },
            );
            serde_json::to_vec_pretty(&*saved)
        };
        let written = text.map_err(std::io::Error::other).and_then(|text| {
            if let Some(dir) = self.path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            // a whole file or the old one, never half of one
            let partial = self.path.with_extension("json.partial");
            std::fs::write(&partial, &text)?;
            std::fs::rename(&partial, &self.path)
        });
        if let Err(e) = written {
            tracing::warn!("cannot save the CoreML verdict of {}: {e}", path.display());
        }
    }
}

fn key(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Everything a verdict depends on: the model file (size and modification time), the macOS build and how the tuner
/// works. `None` when the file is not there.
fn fingerprint(path: &Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    let modified = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    Some(format!(
        "tuning {TUNING_VERSION}, macOS {}, {} bytes, modified {modified}",
        os_build(),
        meta.len()
    ))
}

/// The macOS build (`sw_vers -buildVersion`), or an empty string elsewhere.
fn os_build() -> &'static str {
    static BUILD: OnceLock<String> = OnceLock::new();
    BUILD.get_or_init(|| {
        Command::new("sw_vers")
            .arg("-buildVersion")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default()
    })
}

/// The command line argument that makes the program a trial process (see [`trial_main`]) instead of the server.
pub const TRIAL_ARG: &str = "--coreml-trial";

/// How long the CPU reference may take to load and run, and then each setup.
const REFERENCE_TIME: Duration = Duration::from_mins(5);
const SETUP_TIME: Duration = Duration::from_mins(3);

/// Measure `setups` of the model at `model` against the CPU, each in a child process (`program`, run with
/// [`TRIAL_ARG`]): a setup that crashes or hangs costs that process, and the ones after it are tried in a new one. An
/// open image size of an input is `size`. The first trial is the CPU's own; an error means not even that could be
/// measured (an input the trial cannot make up, say).
pub fn run_trials(
    program: &Path,
    model: &Path,
    size: Option<Size>,
    cache_dir: &Path,
    setups: &[Setup],
) -> Result<Vec<Trial>> {
    let mut trials: Vec<Trial> = Vec::new();
    let mut left: VecDeque<Setup> = setups.iter().copied().collect();
    while trials.is_empty() || !left.is_empty() {
        let mut command = Command::new(program);
        command
            .arg(TRIAL_ARG)
            .arg(model)
            .arg(cache_dir)
            .arg(size.map_or_else(|| "-".to_string(), |s| format!("{}x{}", s.w, s.h)))
            .args(left.iter().map(|s| s.name()))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command
            .spawn()
            .with_context(|| format!("cannot start {}", program.display()))?;
        let lines = spawn_reader(child.stdout.take());
        let errors = spawn_tail(child.stderr.take());
        // what this process measures first: the CPU's reference, every time
        let mut current: Option<Setup> = None;
        let stopped = loop {
            let limit = if current.is_none() {
                REFERENCE_TIME
            } else {
                SETUP_TIME
            };
            match lines.recv_timeout(limit) {
                Ok(line) => {
                    let Some(json) = line.strip_prefix("trial ") else {
                        continue;
                    };
                    let trial: Trial = serde_json::from_str(json)
                        .with_context(|| format!("a trial process said `{line}`"))?;
                    if current.is_some() {
                        left.pop_front();
                        trials.push(trial);
                    } else if trials.is_empty() {
                        trials.push(trial);
                    }
                    current = left.front().copied().or(Some(Setup::Cpu));
                    if left.is_empty() {
                        break None;
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    let _ = child.kill();
                    break Some(format!("took more than {} s", limit.as_secs()));
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    let status = child.wait()?;
                    let tail = errors.lock().clone();
                    break Some(format!(
                        "the trial process ended ({status}){}{}",
                        if tail.is_empty() { "" } else { ": " },
                        tail.trim()
                    ));
                }
            }
        };
        let _ = child.wait();
        let Some(why) = stopped else { continue };
        match current {
            None => bail!("the CPU reference: {why}"),
            Some(_) => {
                if let Some(setup) = left.pop_front() {
                    trials.push(Trial::failed(setup, why));
                }
            }
        }
    }
    Ok(trials)
}

/// The lines of `out`, as they come.
fn spawn_reader(out: Option<impl Read + Send + 'static>) -> mpsc::Receiver<String> {
    let (tx, rx) = mpsc::channel();
    if let Some(out) = out {
        std::thread::spawn(move || {
            for line in BufReader::new(out).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
    }
    rx
}

/// The last few hundred bytes of `out`, for saying why a trial process died.
fn spawn_tail(out: Option<impl Read + Send + 'static>) -> Arc<Mutex<String>> {
    const KEEP: usize = 600;
    let tail = Arc::new(Mutex::new(String::new()));
    if let Some(out) = out {
        let tail = tail.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(out).lines() {
                let Ok(line) = line else { break };
                let mut tail = tail.lock();
                tail.push_str(&line);
                tail.push('\n');
                if tail.len() > KEEP {
                    let cut = tail.len() - KEEP;
                    let cut = (cut..tail.len())
                        .find(|&i| tail.is_char_boundary(i))
                        .unwrap_or(cut);
                    tail.drain(..cut);
                }
            }
        });
    }
    tail
}

/// The trial process: `<model> <cache dir> <WxH or -> <setup>...`. Prints `trial <json>` for the CPU, then for each
/// setup in turn. Returns the exit code.
pub fn trial_main(args: &[String]) -> u8 {
    match trial(args) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("{e:#}");
            1
        }
    }
}

fn trial(args: &[String]) -> Result<()> {
    let [model, cache_dir, size, setups @ ..] = args else {
        bail!("usage: {TRIAL_ARG} <model> <cache dir> <WxH or -> <setup>...");
    };
    let (model, cache_dir) = (Path::new(model), Path::new(cache_dir));
    let size = match size.split_once('x') {
        Some((w, h)) => Some(Size::new(w.parse()?, h.parse()?)),
        None => None,
    };
    let setups = setups
        .iter()
        .map(|s| Setup::parse(s).with_context(|| format!("no setup `{s}`")))
        .collect::<Result<Vec<_>>>()?;
    let env = ort::init().with_name("facefusion-trial").build()?;

    let mut reference = trial_session(&env, model, cache_dir, Setup::Cpu)?;
    let feeds = feeds(&reference, size)?;
    let (ms, expected) = measure(&mut reference, &feeds)?;
    drop(reference);
    report(&Trial {
        setup: Setup::Cpu,
        ms,
        psnr: EXACT,
        error: None,
    });
    for setup in setups {
        let measured = trial_session(&env, model, cache_dir, setup)
            .and_then(|mut session| measure(&mut session, &feeds));
        report(&match measured {
            Ok((ms, outputs)) => Trial {
                setup,
                ms,
                psnr: closeness(&outputs, &expected),
                error: None,
            },
            Err(e) => Trial::failed(setup, format!("{e:#}")),
        });
    }
    Ok(())
}

fn report(trial: &Trial) {
    use std::io::Write as _;
    let mut out = std::io::stdout().lock();
    let _ = writeln!(
        out,
        "trial {}",
        serde_json::to_string(trial).unwrap_or_default()
    );
    let _ = out.flush();
}

fn trial_session(
    env: &ort::environment::Environment,
    model: &Path,
    #[cfg_attr(not(target_os = "macos"), allow(unused_variables))] cache_dir: &Path,
    setup: Setup,
) -> Result<ort::session::Session> {
    use ort::session::{Session, builder::AutoDevicePolicy, builder::SessionBuilder};
    let plain = |e: ort::Error<SessionBuilder>| -> ort::Error { e.into() };
    let mut providers = Vec::new();
    #[cfg(target_os = "macos")]
    providers.extend(setup.provider(cache_dir));
    #[cfg(not(target_os = "macos"))]
    if setup != Setup::Cpu {
        bail!("CoreML only exists on macOS");
    }
    providers.push(ort::ep::CPU::default().build());
    Ok(Session::builder(env)?
        .with_auto_device(AutoDevicePolicy::PreferCPU)
        .map_err(plain)?
        .with_execution_providers(providers)
        .map_err(plain)?
        .commit_from_file(model)?)
}

type Feeds = Vec<(String, ort::value::DynValue)>;

/// An input for every input of the model: a smooth pattern in 0..1 (zeros would hide wrong arithmetic), the batch
/// 1 and an open image size `size`.
fn feeds(session: &ort::session::Session, size: Option<Size>) -> Result<Feeds> {
    use ort::value::{Tensor, TensorElementType};
    let mut feeds = Vec::new();
    for input in session.inputs() {
        let name = input.name();
        let mut shape = input
            .dtype()
            .tensor_shape()
            .with_context(|| format!("input {name} is not a tensor"))?
            .to_vec();
        if let Some(batch) = shape.first_mut().filter(|d| **d < 0) {
            *batch = 1;
        }
        if let (Some(size), [_, _, h, w]) = (size, shape.as_mut_slice()) {
            for (d, known) in [(h, size.h), (w, size.w)] {
                if *d < 0 {
                    *d = i64::try_from(known)?;
                }
            }
        }
        if shape.iter().any(|&d| d < 0) {
            bail!("input {name} has a size that is only known at run time: {shape:?}");
        }
        let len = shape.iter().map(|&d| d as usize).product();
        let pattern = (0..len).map(|i| {
            let x = i as f32;
            0.5 + 0.25 * (x * 0.013).sin() + 0.2 * (x * 0.0007).cos()
        });
        let value = match input.dtype().tensor_type() {
            Some(TensorElementType::Float32) => {
                Tensor::from_array((shape, pattern.collect::<Vec<f32>>()))?.into_dyn()
            }
            Some(TensorElementType::Float16) => {
                Tensor::from_array((shape, pattern.map(half::f16::from_f32).collect::<Vec<_>>()))?
                    .into_dyn()
            }
            Some(TensorElementType::Float64) => {
                Tensor::from_array((shape, pattern.map(f64::from).collect::<Vec<_>>()))?.into_dyn()
            }
            other => bail!("input {name} is {other:?}, the trial only makes up float inputs"),
        };
        feeds.push((name.to_string(), value));
    }
    Ok(feeds)
}

/// One output of a run, as numbers.
#[derive(Debug, PartialEq)]
enum Output {
    Float(Vec<f64>),
    Int(Vec<i64>),
    Other,
}

/// Run once (not timed: CoreML may finish compiling on the first run), then time runs until a second has passed, at
/// least three and at most ten of them. The fastest run's milliseconds, and the outputs.
fn measure(session: &mut ort::session::Session, feeds: &Feeds) -> Result<(f64, Vec<Output>)> {
    let run = |session: &mut ort::session::Session| -> Result<Vec<Output>> {
        let inputs: Vec<(String, ort::session::SessionInputValue<'_>)> = feeds
            .iter()
            .map(|(name, value)| (name.clone(), value.view().into()))
            .collect();
        let out = session.run(inputs)?;
        Ok(out.iter().map(|(_, value)| output(&value)).collect())
    };
    let mut outputs = run(session)?;
    let started = Instant::now();
    let mut fastest = f64::MAX;
    for done in 0..10 {
        if done >= 3 && started.elapsed() > Duration::from_secs(1) {
            break;
        }
        let at = Instant::now();
        outputs = run(session)?;
        fastest = fastest.min(at.elapsed().as_secs_f64() * 1000.0);
    }
    Ok((fastest, outputs))
}

fn output(value: &ort::value::DynValue) -> Output {
    if let Ok((_, data)) = value.try_extract_tensor::<f32>() {
        return Output::Float(data.iter().copied().map(f64::from).collect());
    }
    if let Ok((_, data)) = value.try_extract_tensor::<half::f16>() {
        return Output::Float(data.iter().map(|v| f64::from(v.to_f32())).collect());
    }
    if let Ok((_, data)) = value.try_extract_tensor::<f64>() {
        return Output::Float(data.to_vec());
    }
    if let Ok((_, data)) = value.try_extract_tensor::<i64>() {
        return Output::Int(data.to_vec());
    }
    if let Ok((_, data)) = value.try_extract_tensor::<i32>() {
        return Output::Int(data.iter().copied().map(i64::from).collect());
    }
    Output::Other
}

/// How close `got` comes to `expected`, the worst over the outputs (see [`Trial::psnr`]). The range of an output is at
/// least its largest magnitude, so that an output of one value (a scale, an angle) is not judged by a range of zero.
fn closeness(got: &[Output], expected: &[Output]) -> f64 {
    if got.len() != expected.len() {
        return 0.0;
    }
    got.iter()
        .zip(expected)
        .map(|pair| match pair {
            (Output::Float(got), Output::Float(want)) if got.len() == want.len() => {
                if got.iter().any(|v| !v.is_finite()) {
                    return 0.0;
                }
                let (lo, hi, peak) = want
                    .iter()
                    .fold((f64::MAX, f64::MIN, 0f64), |(lo, hi, peak), &v| {
                        (lo.min(v), hi.max(v), peak.max(v.abs()))
                    });
                let range = (hi - lo).max(peak).max(1e-12);
                let mse = got
                    .iter()
                    .zip(want)
                    .map(|(g, w)| (g - w).powi(2))
                    .sum::<f64>()
                    / want.len().max(1) as f64;
                if mse == 0.0 {
                    EXACT
                } else {
                    (10.0 * (range * range / mse).log10()).min(EXACT)
                }
            }
            (Output::Int(got), Output::Int(want)) if got == want => EXACT,
            (Output::Other, Output::Other) => EXACT,
            _ => 0.0,
        })
        .fold(EXACT, f64::min)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ran(setup: Setup, ms: f64, psnr: f64) -> Trial {
        Trial {
            setup,
            ms,
            psnr,
            error: None,
        }
    }

    #[test]
    fn the_fastest_accurate_setup_wins() {
        let trials = [
            ran(Setup::Cpu, 300.0, EXACT),
            ran(Setup::Gpu, 450.0, 56.0),
            ran(Setup::GpuProgram, 76.0, 123.0),
            ran(Setup::AllProgram, 60.0, 25.0),
        ];
        assert_eq!(
            choose(&trials),
            Some(Setup::GpuProgram),
            "the Neural Engine is faster but wrong"
        );
    }

    #[test]
    fn failures_are_never_chosen_and_the_cpu_is_the_last_resort() {
        let trials = [
            ran(Setup::Cpu, 430.0, EXACT),
            Trial::failed(Setup::Gpu, "no build".into()),
            Trial::failed(
                Setup::GpuProgram,
                "the trial process ended (signal: 6)".into(),
            ),
        ];
        assert_eq!(choose(&trials), Some(Setup::Cpu));
        assert_eq!(choose(&[]), None);
    }

    #[test]
    fn a_small_model_goes_to_the_neural_engine_when_it_is_nearly_as_fast_and_accurate() {
        let detector = [
            ran(Setup::Cpu, 11.4, EXACT),
            ran(Setup::GpuProgram, 2.3, 151.0),
            ran(Setup::All, 3.4, 71.0),
            ran(Setup::AllProgram, 2.1, 151.0),
        ];
        assert_eq!(choose(&detector), Some(Setup::All));
        let tiny = [
            ran(Setup::Cpu, 0.0, EXACT),
            ran(Setup::Gpu, 0.0, 139.0),
            ran(Setup::All, 0.0, 139.0),
        ];
        assert_eq!(choose(&tiny), Some(Setup::All), "a tie");
        let recognizer = [
            ran(Setup::GpuProgram, 3.2, 124.0),
            ran(Setup::All, 2.0, 39.0),
        ];
        assert_eq!(
            choose(&recognizer),
            Some(Setup::GpuProgram),
            "faster, but not accurate enough"
        );
        let enhancer = [
            ran(Setup::GpuProgram, 76.0, 123.0),
            ran(Setup::All, 619.0, 60.0),
        ];
        assert_eq!(choose(&enhancer), Some(Setup::GpuProgram));
    }

    #[test]
    fn the_cpu_has_to_be_clearly_faster() {
        let close = [ran(Setup::Cpu, 11.0, EXACT), ran(Setup::Gpu, 12.0, 117.0)];
        assert_eq!(
            choose(&[ran(Setup::Gpu, 1.0, 117.0), ran(Setup::Cpu, 1.0, EXACT)]),
            Some(Setup::Gpu),
            "a tie"
        );
        assert_eq!(choose(&close), Some(Setup::Gpu), "the CPU has other work");
        let far = [
            ran(Setup::Cpu, 3941.0, EXACT),
            ran(Setup::Gpu, 6402.0, 60.0),
        ];
        assert_eq!(choose(&far), Some(Setup::Cpu));
    }

    #[test]
    fn the_measured_models_start_where_they_were_measured_best() {
        use Precision::{Half, Single};
        assert_eq!(default_setup("rmbg_2.0", Single), Setup::Cpu);
        assert_eq!(default_setup("birefnet_general", Single), Setup::Cpu);
        assert_eq!(default_setup("ben_2", Single), Setup::Cpu);
        assert_eq!(default_setup("gfpgan_1.4", Single), Setup::GpuProgram);
        assert_eq!(
            default_setup("bisenet_resnet_34", Single),
            Setup::Gpu,
            "MPSGraph aborts on it as an ML Program"
        );
        assert_eq!(
            default_setup("real_esrgan_x2_fp16", Half),
            Setup::AllProgram
        );
        assert_eq!(default_setup("hyperswap_1a_256", Half), Setup::GpuProgram);
        assert_eq!(default_setup("never_measured", Single), Setup::Gpu);
        assert!(!tunable("rmbg_2.0") && tunable("rmbg_1.4") && tunable("modnet"));
    }

    #[test]
    fn closeness_is_the_worst_output() {
        let exact = closeness(
            &[Output::Float(vec![0.0, 1.0]), Output::Int(vec![3])],
            &[Output::Float(vec![0.0, 1.0]), Output::Int(vec![3])],
        );
        assert_eq!(exact, EXACT);
        let off = closeness(
            &[Output::Float(vec![0.0, 0.9])],
            &[Output::Float(vec![0.0, 1.0])],
        );
        assert!((off - 23.0).abs() < 0.1, "{off}");
        assert_eq!(
            closeness(
                &[Output::Float(vec![f64::NAN])],
                &[Output::Float(vec![0.0])]
            ),
            0.0
        );
        assert_eq!(
            closeness(&[Output::Int(vec![1])], &[Output::Int(vec![2])]),
            0.0,
            "a class that differs"
        );
        let scalar = closeness(
            &[Output::Float(vec![-21.810_008])],
            &[Output::Float(vec![-21.81])],
        );
        assert!(scalar > 60.0, "one value is judged by its size: {scalar}");
    }

    #[test]
    fn setups_have_names_both_ways() {
        for setup in [
            Setup::Cpu,
            Setup::Gpu,
            Setup::GpuProgram,
            Setup::All,
            Setup::AllProgram,
        ] {
            assert_eq!(Setup::parse(setup.name()), Some(setup));
        }
        assert_eq!(
            serde_json::to_string(&Setup::GpuProgram).unwrap(),
            "\"gpu_program\""
        );
    }

    #[test]
    fn verdicts_hold_until_the_file_changes() {
        let dir = std::env::temp_dir().join(format!("ff-verdicts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("m.onnx");
        std::fs::write(&model, b"one").unwrap();
        let verdicts = Verdicts::new(&dir);
        assert_eq!(verdicts.get(&model), None);
        verdicts.put(&model, Setup::GpuProgram, vec![ran(Setup::Cpu, 1.0, EXACT)]);
        assert_eq!(verdicts.get(&model), Some(Setup::GpuProgram));
        assert_eq!(
            Verdicts::new(&dir).get(&model),
            Some(Setup::GpuProgram),
            "kept across restarts"
        );
        std::fs::write(&model, b"two, longer").unwrap();
        assert_eq!(verdicts.get(&model), None, "a new file is tuned again");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
