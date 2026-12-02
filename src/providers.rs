//! Execution providers: which ones this build offers and how each is configured.
//!
//! A provider is offered when it is compiled in (a cargo feature of the same name, or CoreML on macOS) *and* the
//! ONNX Runtime library reports it. The names and their order are the ones the UI shows; the first available one is
//! the default, and the CPU is always the last resort for operators an accelerator cannot run.
//!
//! The prebuilt ONNX Runtime binaries come in fixed sets, so one build cannot contain every provider, see the README.

use crate::{options::ExecutionProvider, registry::Precision, tensorrt::Level};
use ort::ep;
// only the accelerators have an availability check to call
#[cfg(any(
    feature = "cuda",
    feature = "tensorrt",
    feature = "rocm",
    feature = "migraphx",
    feature = "openvino",
    feature = "directml",
    target_os = "macos"
))]
use ort::ep::ExecutionProvider as _;
use std::{path::Path, sync::OnceLock};

/// Whether the ONNX Runtime library in use contains the provider.
fn library_has(provider: ExecutionProvider) -> bool {
    match provider {
        #[cfg(feature = "cuda")]
        ExecutionProvider::Cuda => ep::CUDA::is_available().unwrap_or(false),
        #[cfg(feature = "tensorrt")]
        ExecutionProvider::Tensorrt => ep::TensorRT::is_available().unwrap_or(false),
        #[cfg(feature = "rocm")]
        ExecutionProvider::Rocm => ep::ROCm::is_available().unwrap_or(false),
        #[cfg(feature = "migraphx")]
        ExecutionProvider::Migraphx => ep::MIGraphX::is_available().unwrap_or(false),
        #[cfg(target_os = "macos")]
        ExecutionProvider::Coreml => ep::CoreML::is_available().unwrap_or(false),
        #[cfg(feature = "openvino")]
        ExecutionProvider::Openvino => ep::OpenVINO::is_available().unwrap_or(false),
        #[cfg(feature = "directml")]
        ExecutionProvider::Directml => ep::DirectML::is_available().unwrap_or(false),
        ExecutionProvider::Cpu => true,
        // not compiled into this build (unreachable only when every provider is)
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Providers this build offers, in preference order.
pub fn available() -> &'static [ExecutionProvider] {
    static AVAILABLE: OnceLock<Vec<ExecutionProvider>> = OnceLock::new();
    AVAILABLE.get_or_init(|| {
        ExecutionProvider::ALL
            .iter()
            .copied()
            .filter(|p| library_has(*p))
            .collect()
    })
}

/// The default is the single best provider, the CPU covers the rest.
pub fn default_of(available: &[ExecutionProvider]) -> Vec<ExecutionProvider> {
    vec![available.first().copied().unwrap_or(ExecutionProvider::Cpu)]
}

/// Keep what is available, in preference order; nothing usable left means the CPU.
pub fn normalize_of(
    requested: &[ExecutionProvider],
    available: &[ExecutionProvider],
) -> Vec<ExecutionProvider> {
    let chosen: Vec<ExecutionProvider> = available
        .iter()
        .copied()
        .filter(|p| requested.contains(p))
        .collect();
    if chosen.is_empty() {
        vec![ExecutionProvider::Cpu]
    } else {
        chosen
    }
}

pub fn default_providers() -> Vec<ExecutionProvider> {
    default_of(available())
}

pub fn normalize(requested: &[ExecutionProvider]) -> Vec<ExecutionProvider> {
    normalize_of(requested, available())
}

/// OpenVINO addresses GPUs as `GPU`, `GPU.1`, `GPU.2`, ...
#[cfg_attr(not(feature = "openvino"), allow(dead_code))]
pub fn openvino_device_type(device_id: u32) -> String {
    if device_id == 0 {
        "GPU".into()
    } else {
        format!("GPU.{device_id}")
    }
}

/// cuDNN picks convolution algorithms either by benchmarking all of them (fast afterwards, slow and memory hungry on
/// the first run) or by heuristic. The small GeForce GTX 16xx cards run out of memory benchmarking, so they use the
/// heuristic default.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub fn cudnn_exhaustive_search(gpu_names: &[String]) -> bool {
    const SMALL_CARDS: [&str; 3] = ["GeForce GTX 1630", "GeForce GTX 1650", "GeForce GTX 1660"];
    !gpu_names.iter().any(|name| {
        let name = name.replace("NVIDIA", "");
        SMALL_CARDS.iter().any(|card| name.trim().starts_with(card))
    })
}

/// Names of the NVIDIA GPUs (`nvidia-smi`), empty when there is none.
pub fn nvidia_gpu_names() -> &'static [String] {
    static NAMES: OnceLock<Vec<String>> = OnceLock::new();
    NAMES.get_or_init(|| {
        std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=name", "--format=csv,noheader"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    })
}

/// The providers for one session, in order. `precision` only matters to CoreML (half precision models run as ML
/// Programs on CPU+GPU), `level` only to TensorRT (how hard it searches for fast kernels while building an engine).
/// Caches (compiled CoreML models, TensorRT engines) live under `cache_dir`.
// (a build without the providers that read an argument leaves it unused; a CPU-only build pushes nothing before the CPU)
#[cfg_attr(
    not(any(
        feature = "cuda",
        feature = "tensorrt",
        feature = "rocm",
        feature = "migraphx",
        feature = "openvino",
        feature = "directml",
        target_os = "macos"
    )),
    allow(unused_mut)
)]
pub fn build(
    selected: &[ExecutionProvider],
    device_id: u32,
    #[cfg_attr(
        not(any(feature = "tensorrt", target_os = "macos")),
        allow(unused_variables)
    )]
    cache_dir: &Path,
    #[cfg_attr(not(target_os = "macos"), allow(unused_variables))] precision: Precision,
    #[cfg_attr(not(feature = "tensorrt"), allow(unused_variables))] level: Level,
) -> Vec<ep::ExecutionProviderDispatch> {
    let mut providers: Vec<ep::ExecutionProviderDispatch> = Vec::new();
    #[cfg_attr(
        not(any(
            feature = "cuda",
            feature = "tensorrt",
            feature = "rocm",
            feature = "migraphx",
            feature = "directml"
        )),
        allow(unused_variables)
    )]
    let device = device_id as i32;
    for provider in selected {
        match provider {
            #[cfg(feature = "cuda")]
            ExecutionProvider::Cuda => {
                let search = if cudnn_exhaustive_search(nvidia_gpu_names()) {
                    ep::cuda::ConvAlgorithmSearch::Exhaustive
                } else {
                    ep::cuda::ConvAlgorithmSearch::Default
                };
                providers.push(
                    ep::CUDA::default()
                        .with_device_id(device)
                        // grow the arena by what a run asks for, not to the next power of two (up to twice that):
                        // what a model holds is what the engine plans video memory with
                        .with_arena_extend_strategy(ep::ArenaExtendStrategy::SameAsRequested)
                        .with_conv_algorithm_search(search)
                        .build(),
                );
            }
            #[cfg(feature = "tensorrt")]
            ExecutionProvider::Tensorrt => {
                // a build that is allowed to take more than this would crowd out the models that are running
                const WORKSPACE: usize = 1 << 30;
                let mut trt = ep::TensorRT::default()
                    .with_device_id(device)
                    .with_max_workspace_size(WORKSPACE)
                    .with_builder_optimization_level(level.optimization());
                let cache = cache_dir.join("tensorrt");
                if std::fs::create_dir_all(&cache).is_ok() {
                    let cache = cache.to_string_lossy().to_string();
                    // one engine file per model and level (the cache does not know the level), one timing cache for
                    // all: what a build learns about the GPU's kernels speeds up the next one
                    trt = trt
                        .with_engine_cache(true)
                        .with_engine_cache_path(&cache)
                        .with_engine_cache_prefix(level.prefix())
                        .with_timing_cache(true)
                        .with_timing_cache_path(&cache);
                }
                providers.push(trt.build());
            }
            #[cfg(feature = "rocm")]
            ExecutionProvider::Rocm => {
                providers.push(ep::ROCm::default().with_device_id(device).build());
            }
            #[cfg(feature = "migraphx")]
            ExecutionProvider::Migraphx => {
                providers.push(ep::MIGraphX::default().with_device_id(device).build());
            }
            #[cfg(target_os = "macos")]
            ExecutionProvider::Coreml => {
                let mut coreml = ep::CoreML::default()
                    .with_specialization_strategy(
                        ep::coreml::SpecializationStrategy::FastPrediction,
                    )
                    .with_model_cache_dir(cache_dir.to_string_lossy());
                if precision == Precision::Half {
                    coreml = coreml
                        .with_model_format(ep::coreml::ModelFormat::MLProgram)
                        .with_compute_units(ep::coreml::ComputeUnits::CPUAndGPU);
                }
                providers.push(coreml.build());
            }
            #[cfg(feature = "openvino")]
            ExecutionProvider::Openvino => providers.push(
                ep::OpenVINO::default()
                    .with_device_type(openvino_device_type(device_id))
                    .with_precision("FP32")
                    .build(),
            ),
            #[cfg(feature = "directml")]
            ExecutionProvider::Directml => {
                providers.push(ep::DirectML::default().with_device_id(device).build());
            }
            _ => {}
        }
    }
    // the CPU is the last resort for operators an accelerator cannot run
    providers.push(ep::CPU::default().build());
    providers
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::options::ExecutionProvider::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(std::string::ToString::to_string).collect()
    }

    #[test]
    fn the_default_is_the_best_available_provider() {
        assert_eq!(
            default_of(&[Cuda, Tensorrt, Cpu]),
            [Cuda],
            "cuda before tensorrt: tensorrt builds engines on first use"
        );
        assert_eq!(default_of(&[Coreml, Cpu]), [Coreml]);
        assert_eq!(default_of(&[Cpu]), [Cpu]);
        assert_eq!(default_of(&[]), [Cpu]);
    }

    #[test]
    fn a_selection_keeps_what_is_available_in_preference_order() {
        let have = [Cuda, Tensorrt, Directml, Cpu];
        assert_eq!(normalize_of(&[Tensorrt, Cuda], &have), [Cuda, Tensorrt]);
        assert_eq!(normalize_of(&[Cpu, Directml], &have), [Directml, Cpu]);
        assert_eq!(
            normalize_of(&[Openvino], &have),
            [Cpu],
            "nothing usable falls back to the CPU"
        );
        assert_eq!(normalize_of(&[], &have), [Cpu]);
    }

    #[test]
    fn the_order_ends_with_the_cpu_and_puts_cuda_before_tensorrt() {
        assert_eq!(ExecutionProvider::ALL.last(), Some(&Cpu));
        let position = |p| ExecutionProvider::ALL.iter().position(|q| *q == p);
        assert!(position(Cuda) < position(Tensorrt));
        assert!(
            !Cpu.has_devices()
                && !Coreml.has_devices()
                && Cuda.has_devices()
                && Directml.has_devices()
        );
    }

    #[test]
    fn unknown_provider_names_are_refused() {
        assert!(serde_json::from_str::<Vec<ExecutionProvider>>(r#"["cuda","cpu"]"#).is_ok());
        assert!(serde_json::from_str::<Vec<ExecutionProvider>>(r#"["bogus"]"#).is_err());
    }

    #[test]
    fn openvino_addresses_gpus_by_index() {
        assert_eq!(openvino_device_type(0), "GPU");
        assert_eq!(openvino_device_type(1), "GPU.1");
        assert_eq!(openvino_device_type(3), "GPU.3");
    }

    #[test]
    fn small_geforce_cards_skip_the_exhaustive_cudnn_search() {
        assert!(
            cudnn_exhaustive_search(&[]),
            "no nvidia-smi: assume a capable card"
        );
        assert!(cudnn_exhaustive_search(&s(&["NVIDIA GeForce RTX 4090"])));
        assert!(cudnn_exhaustive_search(&s(&[
            "NVIDIA GeForce GTX 1060 6GB"
        ])));
        for name in [
            "NVIDIA GeForce GTX 1630",
            "NVIDIA GeForce GTX 1650",
            "NVIDIA GeForce GTX 1650 SUPER",
            "NVIDIA GeForce GTX 1660 Ti",
            "GeForce GTX 1660",
        ] {
            assert!(!cudnn_exhaustive_search(&s(&[name])), "{name}");
        }
        // any small card in a multi-GPU machine switches it off, like the reference behaviour
        assert!(!cudnn_exhaustive_search(&s(&[
            "NVIDIA GeForce RTX 3090",
            "NVIDIA GeForce GTX 1650"
        ])));
    }

    #[test]
    fn the_cpu_is_always_available_and_builds() {
        assert!(available().contains(&Cpu));
        assert_eq!(available().last(), Some(&Cpu));
        // one dispatch per accelerator plus the CPU; with nothing selected only the CPU
        assert_eq!(
            build(&[], 0, Path::new("."), Precision::Single, Level::Fast).len(),
            1
        );
    }
}
