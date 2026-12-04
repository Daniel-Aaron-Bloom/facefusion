use facefusion::{AppState, Config, server};
use std::process::ExitCode;

const HELP: &str = "\
facefusion: face swapping and enhancement with a local web UI

usage: facefusion [--help] [--version]

Starts the server (default http://127.0.0.1:7860) and warms models in the background. Configuration is by environment:

  FACEFUSION_ADDR       listen address                      (127.0.0.1:7860)
  FACEFUSION_MODELS     model directory                     (.assets/models)
  FACEFUSION_TEMP       uploads and outputs                 (.ff_tmp)
  FACEFUSION_CACHE      compiled-model caches               (.caches)
  FACEFUSION_JOBS       persistent job folders              (.jobs)
  FACEFUSION_EXAMPLES   benchmark clips                     (.assets/examples)
  FACEFUSION_PROVIDERS  `cpu` pins every model to the CPU

ffmpeg and ffprobe must be on the PATH for video and webcam output.
";

fn main() -> anyhow::Result<ExitCode> {
    match std::env::args().nth(1).as_deref() {
        None => {}
        Some("--version" | "-V") => {
            println!("facefusion {}", env!("CARGO_PKG_VERSION"));
            return Ok(ExitCode::SUCCESS);
        }
        Some("--help" | "-h") => {
            print!("{HELP}");
            return Ok(ExitCode::SUCCESS);
        }
        // a CoreML trial the server runs in a process of its own, see `coreml::run_trials`
        Some(arg) if arg == facefusion::COREML_TRIAL_ARG => {
            let args: Vec<String> = std::env::args().skip(2).collect();
            return Ok(ExitCode::from(facefusion::coreml_trial_main(&args)));
        }
        Some(other) => {
            eprintln!("unknown argument `{other}`\n\n{HELP}");
            return Ok(ExitCode::from(2));
        }
    }
    let mut config = Config::from_env()?;
    config.tuner = std::env::current_exe().ok();
    // ONNX Runtime's MIGraphX provider caches compiled models in the directory this variable names. Environment
    // variables must be set before other threads exist, hence before the async runtime starts.
    #[cfg(feature = "migraphx")]
    if std::env::var_os("ORT_MIGRAPHX_MODEL_CACHE_PATH").is_none() {
        let cache = config.cache_dir.join("migraphx");
        if std::fs::create_dir_all(&cache).is_ok() {
            // SAFETY: nothing else is running yet
            #[allow(unsafe_code)]
            unsafe {
                std::env::set_var("ORT_MIGRAPHX_MODEL_CACHE_PATH", cache);
            }
        }
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let result = runtime.block_on(run(config));
    // Cancelled work stops at its next check; do not wait for it for ever.
    runtime.shutdown_timeout(std::time::Duration::from_secs(10));
    result?;
    Ok(ExitCode::SUCCESS)
}

async fn run(config: Config) -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    let (app, queue) = AppState::new(config)?;
    server::serve(app, queue).await
}
