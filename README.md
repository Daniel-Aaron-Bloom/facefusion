FaceFusion
==========

> Face swapping and enhancement for images, video and the live webcam, in one Rust binary with a local web UI.

![License](https://img.shields.io/badge/license-OpenRAIL--AS-green)


Preview
-------

![Preview](.github/preview.png)


Getting started
---------------

### Downloads

Every release on the Releases page carries an archive per platform (the executable is self-contained apart from the provider
libraries next to it), `SHA256SUMS`, Debian packages and a container image. You still need `ffmpeg` / `ffprobe` on your `PATH`
for video and the webcam output.

| platform | download | notes |
| --- | --- | --- |
| macOS, Apple silicon | `facefusion-<version>-macos-arm64.tar.gz` | CoreML. Not signed: after downloading in a browser run `xattr -dr com.apple.quarantine facefusion-*` |
| Linux x86_64 / aarch64 | `…-linux-x86_64-cpu`, `…-linux-aarch64-cpu` (`.tar.gz` or `.deb`) | glibc 2.39 or newer: Ubuntu 24.04, Debian 13, Fedora 40 |
| Linux, NVIDIA | `…-linux-x86_64-cuda`, `…-linux-aarch64-cuda` | CUDA 13 runtime, cuDNN 9 and, for TensorRT, TensorRT 10 on the machine |
| Linux, Intel / AMD GPU | `…-linux-x86_64-openvino`, `…-linux-x86_64-migraphx` | OpenVINO runtime / ROCm with MIGraphX |
| Windows x86_64 | `…-windows-x86_64-cpu.zip`, `…-windows-x86_64-gpu.zip` (CUDA, TensorRT and DirectML), `…-windows-x86_64-openvino.zip` | not signed: SmartScreen asks once |
| Windows on ARM | `…-windows-aarch64-directml.zip` | |

Unpack, then run `./facefusion` (`facefusion.exe`) from the folder where models, jobs and outputs should live; they are
created next to where you start it. The `.deb` installs `/usr/bin/facefusion` and depends on `ffmpeg`.
The GPU builds are separate downloads because the prebuilt ONNX Runtime comes in fixed sets (see *Execution providers*);
`facefusion --version` and `--help` work everywhere.

### Docker

Images are published to GHCR as `ghcr.io/daniel-aaron-bloom/facefusion`, one per accelerator family. The server has no
authentication, so always publish the port to localhost only. Models, jobs and outputs live in `/data`; mount a volume there
(`-v facefusion:/data`) to keep the downloaded models between runs, or leave it out for a throwaway container.

| image | tag | platforms | run it with |
| --- | --- | --- | --- |
| CPU | `latest`, `latest-cpu` | `amd64`, `arm64` | |
| NVIDIA (CUDA 13, cuDNN 9, TensorRT 10) | `latest-cuda` | `amd64`, `arm64` | `--gpus all` (needs the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) and a current driver on the host) |
| Intel (OpenVINO) | `latest-openvino` | `amd64` | `--device /dev/dri --group-add "$(getent group render \| cut -d: -f3)"` |

```
docker run --rm -p 127.0.0.1:7860:7860 -v facefusion:/data ghcr.io/daniel-aaron-bloom/facefusion:latest
docker run --rm --gpus all -p 127.0.0.1:7860:7860 -v facefusion:/data ghcr.io/daniel-aaron-bloom/facefusion:latest-cuda
```

Releases are tagged `<version>` and `<major>.<minor>` as well, with the variant as a suffix (`1.2.3-cuda`, `1.2-openvino`);
the CPU image also keeps the plain `1.2.3` and `1.2`. Pre-releases only get `<version>` tags. `dev` tags come from manual
workflow runs that publish. All images are based on Ubuntu 24.04 (the NVIDIA one on NVIDIA's CUDA image) and hold exactly the
matching archive from the release.

There is no AMD image: ROCm with MIGraphX is about 13 GB installed. Use the `…-linux-x86_64-migraphx` archive on a machine with
ROCm 7 (it needs `libamdhip64.so.7` and `libmigraphx_c.so.3`). The Intel image ships the OpenVINO 2026.4.1 runtime and the
Ubuntu OpenCL driver, which is too old for the newest Intel GPUs (Arc B-series, Lunar Lake): those need the archive plus a
current compute runtime on the host.

### Building from source

You need a recent [Rust toolchain](https://rustup.rs) (edition 2024) and `ffmpeg` / `ffprobe` on your `PATH`.

```
cargo run --release
# → http://127.0.0.1:7860
```

Models are downloaded on first use into `./.assets/models` and checked against their `.hash` files. The server starts
listening immediately and warms models in the background, so the UI is usable while they load.

### Configuration

Everything is configured by environment variables:

| variable | meaning | default |
| --- | --- | --- |
| `FACEFUSION_ADDR` | listen address | `127.0.0.1:7860` |
| `FACEFUSION_MODELS` | model directory | `.assets/models` |
| `FACEFUSION_TEMP` | uploads and outputs | `.ff_tmp` |
| `FACEFUSION_CACHE` | compiled-model caches (CoreML, TensorRT, MIGraphX) | `.caches` |
| `FACEFUSION_JOBS` | persistent job folders | `.jobs` |
| `FACEFUSION_EXAMPLES` | benchmark clips | `.assets/examples` |
| `FACEFUSION_PROVIDERS` | `cpu` pins every model to the CPU provider, whatever the UI says | accelerator where available |

On macOS the models run through CoreML, and how depends on the model: no one CoreML setup suits them all. The default
NeuralNetwork format computes in half precision and gets some models badly wrong; as ML Programs most are exact and often
much faster, but a few crash the process or come out wrong; the Neural Engine only pays for small models, and its
compiler can take hours on a large one while no other model loads on it. So each model file starts with a setup known not
to crash (`src/coreml.rs` lists the measured ones; an unmeasured one starts in the NeuralNetwork format on the CPU and
GPU), and once it is loaded the server tries the others in a child process of its own, so that a crash costs only that
process. It compares each one's outputs with the CPU's, keeps the fastest that matches, and puts it in use. It favours the
Neural Engine for small models, which leaves the GPU to the large ones while a job runs on several threads. The choice is
kept in `.caches/coreml/verdicts.json` per model file and macOS build, and the UI shows "optimising in the background"
while models are being tried. The BiRefNet background removers (`rmbg_2.0`, `birefnet_*`) always run on the CPU.
Elsewhere, for any model an accelerator cannot compile, and for one whose test run on zeros fails, ONNX Runtime falls
back to the CPU.


Execution providers
-------------------

Which accelerators exist is decided when the app is built: each is a cargo feature, and ONNX Runtime ships prebuilt in a
few fixed sets, so a build can contain one *family*:

| build for | command |
| --- | --- |
| NVIDIA, Linux or Windows | `cargo build --release --features cuda,tensorrt` |
| Windows, NVIDIA and any DirectX 12 GPU in one binary | `cargo build --release --features cuda,tensorrt,directml` |
| Windows, any DirectX 12 GPU | `cargo build --release --features directml` |
| Intel, Linux or Windows | `cargo build --release --features openvino` |
| AMD, Linux | `cargo build --release --features migraphx` |
| macOS, CPU | nothing to enable: CoreML and the CPU are always built in |

| provider | prebuilt for | the machine needs | what is configured |
| --- | --- | --- | --- |
| `cuda` | Linux x86_64 / aarch64, Windows x86_64 | NVIDIA driver, CUDA 13 runtime, cuDNN 9 | device; exhaustive cuDNN convolution search, except the heuristic one on GeForce GTX 1630 / 1650 / 1660 (detected with `nvidia-smi`) |
| `tensorrt` | same builds as `cuda` (they ship together) | the above plus TensorRT 10 | device; engine and timing caches in `.caches/tensorrt`. The first load of a model compiles a quick engine (optimisation level 0, shown as "compiling"); a level 3 engine is built in the background, one build at a time, and swapped in when done. Models used before are built ahead of time on the next start. Models whose input size is only known at run time compile on their first frame and stay on the quick engine |
| `directml` | Windows x86_64 / aarch64 | a DirectX 12 GPU | device |
| `openvino` | Linux x86_64, Windows x86_64 | the OpenVINO runtime, an Intel GPU | `GPU` / `GPU.<n>` for the device, FP32 |
| `migraphx` | Linux x86_64 | ROCm with MIGraphX, an AMD GPU | device; compiled models are cached in `.caches/migraphx` (`ORT_MIGRAPHX_MODEL_CACHE_PATH`, unless you set it yourself) |
| `rocm` | nowhere | a self-built ONNX Runtime older than 1.23 | device |

* Combinations without a prebuilt library fail at build time and say which sets exist, for example `openvino` together
  with `cuda`, `migraphx` or `directml`, or any accelerator other than CoreML on macOS.
* ONNX Runtime 1.23 removed its ROCm provider; AMD GPUs use `migraphx`. The `rocm` feature only helps if you link your own
  older ONNX Runtime (`ORT_LIB_LOCATION`, see the `ort` documentation).
* A provider is listed when it is built in and the library reports it. That does not prove the hardware and drivers are there:
  when a model cannot be loaded with the accelerator the server logs a warning and loads it on the CPU instead.
* **Status:** the provider code is type-checked for every feature (`cargo check --features cuda,tensorrt,directml,openvino,migraphx,rocm,ort/alternative-backend`
  needs no ONNX Runtime download), and CI builds each family. It has not been run on NVIDIA, AMD, Intel or Windows hardware.


Runtime options (the Execution panel)
-------------------------------------

These apply to the whole server, not to a single run, and take effect without a restart:

* **Execution providers**: the providers this build offers (the server embeds the list into `index.html`, so the UI knows
  it before the first paint). They are tried in the order `cuda, tensorrt, rocm, migraphx, coreml, openvino, directml`, and
  the CPU is always the last resort. The default is the single best one. Changing the choice rebuilds every loaded model with
  the new providers in the background (the readiness meter shows it, queued runs wait for it, and a running job keeps its old
  sessions until the new ones are ready). At least one provider stays selected. See *Execution providers* below.
* **Device (GPU number)**: which GPU the device providers use; only shown when one of them is selected.
* **Parallel frames** (`execution_thread_count`): frames in flight for videos and the webcam.
* **Video memory strategy**: `tolerant` keeps every model loaded. `moderate` frees the processors' models after each job,
  `strict` also frees the face analysers, the content analyser and the voice extractor. Freed models show as "freed, loads
  when needed" in the readiness list and are loaded again the next time a run, preview or webcam session needs them (live
  webcam sessions keep the models they use). The trade-off is VRAM against start-up time of the next job.
* **Video memory limit** (`video_memory_limit`, MiB): how much video memory the models may take together. `0` asks the
  card how much is free (NVIDIA only, through `nvidia-smi`; with any other accelerator there is no limit unless you set
  one). When a model would not fit, the models that were used least recently and are not running give way, and come back
  when something needs them. If the device still runs out of memory (loading or running), another idle model is dropped
  and the step is tried again; a second session copy that does not fit is simply not built. Every stage may therefore
  fit on its own while all of them together do not. See *Video* for how a video copes with that.
* **Download providers**: `github`, `huggingface` (which includes its mirror). Models that are missing are fetched from the
  selected hosts only, in that order; none selected means all.


What it does
------------

Images, videos **and the live webcam**, with any combination of processors applied in the order you pick them:

* **face_swapper** (all models, including `inswapper_128` / `_fp16`), **deep_swapper** (DFM models), **lip_syncer** (wav2lip, edtalk)
* **face_enhancer**, **face_editor**, **age_modifier**, **expression_restorer**, **face_debugger**
* **frame_enhancer**, **frame_colorizer**, **background_remover** (alpha kept for images and WebM/VP9 video; other video formats get the fill colour)
* detectors (yolo_face, scrfd, retinaface, yunet), landmarkers (2dfan4, peppa_wutz, hrffa, 68/5), arcface,
  a face classifier (gender / age / race selector filters), reference / one / many selection,
  several source faces, and settings chosen for each face of the target,
  box / occlusion / area / region masks, output scale and quality
* a content analyser gate, a face tracker, multi-angle detection, a persistent job manager and a benchmark


Design: the UI never waits on the server
----------------------------------------

* All UI state lives in the browser. Every control, file pick and toggle updates the DOM synchronously;
  settings are then PUT to the server in the background (debounced, fire-and-forget).
* Picked files show instantly from a local blob URL. The client invents the upload id, so a run can be
  queued before the bytes have even arrived.
* One SSE stream (`/api/events`) carries a readiness snapshot (per-model download/load progress and an overall meter)
  and the job list. The header meter is drawn from that.
* `POST /api/jobs` always returns 202 immediately. The worker (`jobs.rs`) then moves the job through
  `waiting_uploads → waiting_models → running`, so you can queue a run while models are still loading;
  it starts the moment the last required model is ready.
* New processors register their model units through `Settings::required_units`, so the readiness meter and the queue
  gating cover them automatically.


Layout
------

| file | role |
| --- | --- |
| `models.json` | model registry: units, files, sizes and download URLs per provider (the UI's model lists are in `web/models.js`) |
| `registry.rs`, `unit_id.rs`, `download.rs` | model units (`module:model` ids), provider URLs, crc32 validation against the `.hash` files |
| `engine.rs`, `infer.rs` | ONNX Runtime sessions (CoreML + CPU on macOS) |
| `coreml.rs` | how CoreML runs each model file, and the background tuner that tries the setups in child processes |
| `readiness.rs`, `jobs.rs`, `uploads.rs` | background readiness, the FIFO run queue, client-id uploads |
| `imgops.rs` | affine / warp / resize / blur with OpenCV semantics; `Img` (RGB) and `Mask` are `Image<const C>` |
| `faces.rs`, `masks.rs`, `swapper.rs`, `pipeline.rs` | detection, landmarks, recognition, masks, swap, per-frame pipeline and the image workflow |
| `processors/` | one module per processor |
| `video/`, `probe.rs`, `ffmpeg.rs`, `audio.rs` | streaming video workflow (channels between reader, workers and writer), ffprobe, ffmpeg command lines, audio features for the lip syncer |
| `jobstore.rs`, `job_id.rs`, `benchmark.rs` | persistent jobs (ids are validated file-name-safe `JobId`s), benchmark |
| `preview.rs`, `cache.rs` | progressive preview (fake → fast → full) with detection/image caches (`Cache`, oldest entry out) |
| `webcam.rs` | live webcam session over a WebSocket |
| `content_analyser.rs` | NSFW gate |
| `web/` | the UI (no build step, embedded into the binary) |
| `tools/` | scripts that generate the reference fixtures used by the tests |
| `tests/real_models.rs` | ignored end-to-end runs with the real models and ffmpeg: they print a digest of every output, so two builds can be compared pixel for pixel (`cargo test --release --test real_models -- --ignored --nocapture --test-threads=1`) |


Live preview (progressive)
--------------------------

`POST /api/preview` streams newline-delimited JSON; each message is a better version of the same frame:

1. `fake` — the source face squashed to 32×32, colour-matched inside a soft ellipse and pasted on the target
   face. Needs only the detector/landmarker/recognizer, so it appears while the swapper is still loading.
2. `fast` — the real swapper with the box mask only (skipped when it would equal `full`).
3. `full` — exactly what a job would do (all processors and masks), at preview resolution.

Detections and decoded images are cached per upload, so a slider tweak re-runs only the swap. The client cancels
a stale request by aborting the fetch, and within the same subject (same files/processors/models) only a `full`
result replaces what is on screen, so tweaking never flashes back to a rougher tier.


Video
-----

Targets can be videos (mp4, mov, mkv, avi, webm, …). Frames **stream** instead of being staged on disk:

```
ffmpeg decode ─raw frames─▶ reader ─▶ N workers ─▶ in-order writer ─▶ ffmpeg encode ─▶ audio mux
```

* Workers run `pipeline::process_frame` in parallel (`execution_thread_count`); the writer restores frame order and
  feeds the encoder, so memory stays bounded and nothing is staged on disk. Progress shows `frame x/y · fps · eta`.
* When the models of a run do not all fit in video memory (see *Video memory limit*), loading them one frame at a time
  would load them over and over. The video then goes through in batches (as many frames as about a gigabyte of host memory
  holds, at most 48): the faces are found in all of them, then each processor runs over all of them before the next, so
  every model is loaded once per batch. The output is the same as when everything fits; only the order of work differs.
  Images, previews and the webcam load models as they need them and have no such batching (a webcam session whose models
  do not fit reloads them every frame, which is slow).
* Trim (`trim_frame_start/end`), output scale / fps / encoder / preset / quality, audio encoder / quality / volume and
  the reference frame for face selection are all settings. Audio is restored from the original (trimmed), or replaced
  by an audio source.
* Cancelling stops the workers, kills both ffmpeg processes and removes the partial file.
* The UI plays the local file instantly, has a frame scrubber with trim / reference-frame buttons, and the live
  preview works on any frame (`frame` in the preview request). The server probes uploads (`ffprobe`) before declaring
  them complete.
* Compiled CoreML models are cached, which took a 120-frame 240p swap from ~12 fps to ~37 fps and server start-up
  from ~12 s to ~2 s on the development Mac.

### Transparency

Only the `libvpx-vp9` encoder (WebM targets) stores an alpha channel. For it the pipeline hands ffmpeg `rgba` frames
(the processors' mask becomes the alpha plane, `yuva420p` output); every other encoder gets `rgb24` and shows the
background remover's fill colour instead. The source video's own alpha is not read. Check the result with
`ffmpeg -c:v libvpx-vp9 -i out.webm -vf alphaextract …`: ffmpeg's native VP9 decoder ignores the alpha plane.


Job manager
-----------

Persistent jobs with the folder layout `.jobs/{drafted,queued,completed,failed}/<id>.json` (override with
`FACEFUSION_JOBS`). A job is a list of steps; each step keeps the settings, sources, target and an optional output path
(a file, or a folder).

* In the UI: create a draft, **Add current setup as step**, optionally **Insert before** / **Remix** (a new step that works
  on an earlier step's result), **Submit**, **Run**. Failed jobs can be **Retry**'d; queued jobs are frozen.
* Inputs are hard-linked (or copied) into `.jobs/files/<job>/` and results land in `.jobs/outputs/<job>/<step>.<ext>`,
  so jobs and their results survive restarts. Steps that share an output file are joined (videos via ffmpeg concat) or the
  last one wins (images).
* Jobs run through the same FIFO worker as instant runs and benchmarks, so nothing competes for the GPU; they show up in
  the queue with progress, ETA and a Cancel button.


Benchmark
---------

Runs the *current* processors and options over the standard example clips (`.assets/examples`, downloaded on first use)
at the chosen resolutions (240p – 2160p) for 1–10 cycles. It fixes the sources, skips landmark refinement and audio, and
uses the `ultrafast` preset. **warm** does an untimed pass first; **cold** starts every timed pass from empty caches.
Results (average / fastest / slowest run, frames, relative fps) fill in live in the UI.


Lip syncer
----------

Add an audio file (wav, mp3, flac, m4a, ogg, opus) as a *source* next to a video target and pick `lip_syncer`.
`audio.rs` does the vocal separation with the ONNX voice extractor, 48→16 kHz resampling, the mel spectrogram, and cuts
one 80×16 frame per output frame. The STFT / iSTFT / resample / mel code follows scipy exactly and is tested against
scipy fixtures (`tools/make_audio_fixtures.py`).


Webcam
------

Open the **Webcam** panel, pick camera / resolution / fps / output and press Start (needs a source face when `face_swapper`
is selected; works on `localhost` or https because browsers only hand out cameras there).

* The browser owns the camera: your own picture is on screen the instant the camera opens and stays there while the
  models load; processed frames replace it as soon as the first one arrives. Frames are cover-fitted to the chosen
  resolution, sent as JPEG over `/api/webcam` (WebSocket) and come back processed.
* Frames run on `execution_thread_count` workers with no frame queue: a frame that finds every worker busy is dropped.
  The client additionally adapts how many frames it keeps in flight (parallel frames only help until they start queueing
  behind one slow model), which kept the face enhancer at ~0.7 s latency instead of ~1.8 s.
* Changing a processor, model or slider while streaming never stops the stream: the new configuration (models, source
  identity) is prepared in the background and swapped in between two frames. The badge shows fps and latency.
* `face_selector_mode` is forced to `one`. `expression_restorer` cannot stream and `lip_syncer` needs an audio source;
  skipped processors are named in the panel.
* **Output**: *In the browser*, or the processed stream also goes through ffmpeg: *UDP* (`udp://localhost:27000`, MPEG-TS,
  2000 kbit/s) or *v4l2* (every device under `/sys/devices/virtual/video4linux`, Linux only). The browser view stays live in
  those modes too. v4l2 has not been tested (it needs Linux).
* Default resolution is 640×480.
* Measured on the development Mac (CoreML): hyperswap_1a_256 at 640×480 sustains ~30 fps at ~60 ms; adding `face_enhancer`
  (gfpgan_1.4) drops it to ~1.3 fps, which is the model's cost, not the transport's.


Content analyser
----------------

Three NSFW models (`nsfw_1` detector, `nsfw_2`, `nsfw_3`) vote, and two of three block the target. Images are checked once
before processing; videos are sampled once per second of video inside the trim range and blocked above 10 % flagged samples
(one ffmpeg pass does the sampling, and it stops early once the verdict is certain); the webcam checks every `int(fps)`-th
frame and ends the stream (the browser releases the camera). It applies to runs, stored jobs and benchmarks, not to the live
preview. The models run on the CPU on macOS, where CoreML gives wrong scores for them. Verdicts are cached per file (cold
benchmark passes clear them).

`tools/content_scores.py` computes the raw scores independently with onnxruntime and OpenCV; on three SFW images the Rust
scores match to ~0.1 % (`cargo test print_scores -- --ignored --nocapture`). The blocking paths were exercised by forcing every
threshold to "flagged" (image and video jobs fail with no output, the webcam stops at its first sampled frame); no NSFW
material was used.


Dark landmark crops (CLAHE)
---------------------------

`2dfan4` / `peppa_wutz` crops whose mean lightness is below 30 (of 255) get CLAHE on the Lab lightness channel
(`imgops::optimize_contrast`). The landmarkers expect BGR crops fed into an "RGB" Lab conversion, and that is reproduced.
`clahe_u8` follows OpenCV's algorithm (tile padding, clip redistribution, `cvRound` ties-to-even, interpolation) and
`rgb_to_lab8_exact` is OpenCV's fixed-point 8-bit conversion; both are tested against OpenCV output
(`tools/make_clahe_fixtures.py`). Tile-aligned planes (the real 256×256 crops) match bit for bit; the full function matches
within 1 level on a dark crop. Known small differences: padded (non-tile-aligned) planes differ in ~0.1 % of pixels by one
level, and ~0.07 % of mid-bright colours are one L level off in the Lab conversion. Bright crops skip the Lab round trip.


Detector angles and margins
---------------------------

`face_detector_angles` (0 / 90 / 180 / 270) makes the detector also look at the frame rotated by each angle; boxes and
landmarks are rotated back, all candidates are merged and NMS runs with the threshold for that number of angles
(`0.4` / `0.3` / `0.2` / `0.1`, always `0.1` for `many`). `face_detector_margin` (top, right, bottom, left, 0–100 → 0–50 % of
that side) pads the frame with zeros before detection, which lets the detectors see faces cut off by the frame edge;
coordinates are mapped back. Both are in the Face detector section of the UI, in stored jobs, the webcam and the preview.
Checked on a photo rotated by 0/90/180/270° (yolo_face, score 0.8): with angle `[0]` only the upright face is found, with all
four angles every rotation is found exactly once and the face centres equal the unrotated detections; margins moved the face
centre by at most 1 px (`cargo test count_faces_by_angle -- --ignored --nocapture`, env `FF_IMAGE`, `FF_DETECTOR`,
`FF_SCORE`, `FF_MARGIN`).


Face tracker and `target_frame_amount`
--------------------------------------

With `face_tracker_score` above 0 (video targets, Face tracker section of the UI) the faces of the `target_frame_amount`
frames on each side of a frame are linked into tracks by bounding-box overlap (`faces::track_faces`). A face the detector
missed in the middle frame, but found before and after, is interpolated (`refill_faces`: geometry is averaged, identity comes
from the nearer detection) before the faces are selected and filtered as usual. Images and the webcam are unaffected (they
only ever have one frame).

In the video pipeline a frame is rendered once the frames after it are detected (`video::Window`; workers alternate between
detecting new frames and rendering ready ones, output stays strictly in order); with the tracker off that path is untouched.
The preview reads the neighbours of the previewed frame and reuses its detection cache. Checked on a clip where the face was
covered on isolated frames: a 1- and a 2-frame gap are fully bridged and a 3-frame gap only in its middle frame, which is what
a window of five frames gives; without the tracker those frames stay untouched.

Limits: neighbours are the neighbouring *processed* frames (they differ from the source's native frames when
`output_video_fps` is below the source rate), and the first / last frames of a trim range do not see the frames just outside it.


Several source faces
--------------------

A **source face** is a person: one or more faces of the source images whose identities are averaged (`faces::average_identity`),
lettered A, B, … A **face group** is a face of the target the user clicked, numbered 1, 2, …, which follows the default
settings except where it chose its own (and the source face it takes is one of them). The web UI is built on these two ideas;
the settings below are what it writes.

**Source faces.** `source_face_mode` says how the images are read:

| `source_face_mode` | source faces |
|---|---|
| `blend` (default) | one: the largest face of each image, averaged (several photos of one person) |
| `per-image` | one per image: its largest face |
| `all` | every face of every image, image by image, each image left to right |
| `picked` | the groups in `source_face_picks`: `[[{"image": 0, "face": 1}, {"image": 1, "face": 0}], [{"image": 0, "face": 0}]]` is two source faces, the first averaged from two pictures (images and faces counted from 0, faces left to right) |

A face of a group that is not there (the image was replaced) is skipped, and a group with no face left is no source face.

**Face filters.** The gender / race / age filters (`face_selector_gender`, `_race`, `_age_start`, `_age_end`; `auto` means "like
the first source face") reduce the detected faces before anything else: a face they leave out is not there to be selected,
painted or processed. The web UI lists them under *Face detector*.

**Face groups.** A face of the target the user clicked is a *face group* (`source_face_targets`): the places it was clicked,
`{"samples": [{"frame": 12, "bbox": [x1, y1, x2, y2]}]}` (`bbox` as fractions of the picture, `frame` 0 for an image; several
samples are several looks at one face), and, optionally, the settings it takes in place of the defaults:
`"overrides": {"processors": ["face_swapper", "age_modifier"], "age_modifier_direction": 80}`. Groups are numbered in the order
they were made.

* A group may choose the settings of the processors that work on faces (`processors`, `age_modifier_*`, `deep_swapper_*`,
  `expression_restorer_*`, `face_debugger_*`, `face_editor_*`, `face_enhancer_*`, `face_swapper_*`, `lip_syncer_*`) and the mask
  (`face_mask_*`, `face_occluder_model`, `face_parser_model`), models included. Anything else (the detector, the output,
  the frame-wide processors) is the same for every face, and the request is refused if it names such a setting, a setting
  that does not exist or a value it does not accept. What a group does not choose is what the defaults say.
* Every face of a frame that is like a group's (`casting::numbers_of`: arcface distance to its nearest look within
  `reference_face_distance`, nearest pair first, each group going to as many faces of a frame as it has clicked places in it, one at least) is processed with the group's settings:
  each processor runs once for the faces with the defaults and once for each group's faces (`pipeline::process_frame`), in the
  default order followed by the processors only a group chose. A group is found again in its frame by the box that overlaps
  its place most (`pipeline::resolve_targets`), so changing the detector does not lose it. In a video the faces keep their
  group when people change places. Models a group chose are loaded too (`Settings::required_units`).
* The face selector (`face_selector_mode`: `many`, `one`, `reference`, or `picked`, which selects no face of its own) picks
  the faces nobody clicked, which take the default settings; `face_selector_order` sorts them. Every processor works on the
  groups' faces and the selector's.
* The source face a face takes: `source_face_assignments` (`[{"face": 0, "source": 1}]`, `face` = the group's number,
  `"source": null` = leave it alone), else `source_face_rest` (the source face that takes every face nobody assigned), else
  its turn: source face *n* for number *n*, starting over when there are fewer source faces than faces. While nothing is
  clicked, faces are numbered by the selector's order among the faces of the reference picture (the target image, or a
  video's reference frame). The last assignment for a face wins; one naming a source face that is not there is ignored.
  A group that chose processors without the face swapper is not swapped.

The webcam follows one face (`one` mode) and has no picture to click, so that face takes the first source face.

**The UI.** Faces are found as soon as a picture is there (`POST /api/faces` answers for the sources alone, too):

* Under each source image are its faces, each with a small selector: *unused*, a letter, or *new*. Faces with the same letter
  are one person. The first photo of a person is lettered for you (the largest face of each image is A, as `blend` has it);
  the first change writes the groups as `picked`.
* The target has the same under its picture: the faces of the picture shown (the frame, for a video), each with a selector:
  *default*, a number, or *new*. Faces with the same number are one face group and share its settings and its source face:
  a person and their reflection in a picture, or the same person in another frame of a video (scrub there and give the
  face the group's number to add another look at it). A group takes as many faces of a frame as it was clicked on in
  that frame, so a lookalike cannot take a face's number away. Both the source faces and the face groups are there whether
  or not the face swapper is one of the processors.
* The faces found in the target are drawn over the picture on the stage, also while a video is paused (scrub to a frame
  with the face in it). Clicking one makes it a face group (clicking the first changes *which faces* to *None*); clicking
  a face that is one selects it, and its **×** takes it out of its group again, back to the defaults; a face the filters
  leave out is dimmed and cannot be clicked.
* The sidebar's **Faces** section shows the *Default* and each face group as a thumbnail. *Which faces* is what the
  selector processes besides the clicked ones: *None*, the *Leftmost*, *Largest* ... face (the first in that order, followed
  through a video) or *All*; *Match strictness* is how much a face has to look like the reference face or a clicked one.
  The selected thumbnail decides what the sections below edit: for *Default*, the defaults; for a face group, each section
  that a face can choose for itself has a checkbox, and until it is ticked the section follows the defaults (greyed,
  showing them). The face swapper's *Source face* is one of those settings, chosen from the source faces' thumbnails (the
  default is to take turns).
* *Output* has a *Format* (`output_format`: the target's own unless a format of the same kind is chosen).

What is chosen shows at once; only finding faces asks the server. The request answers `identities`, per source face its
`identity` and the picture's size, and per target face `filtered`, `selected` (processed), `number` and `source`. What was
clicked belongs to the pictures it was done on, so the UI forgets it on a reload and when the target is replaced.

Checked with two portraits side by side in one source picture and in the target, and with a video where they change places:
the swap goes on the right faces (also crosswise); a face group that chose the age modifier is aged on both sides of the
swap of places while the other face is not; the boxes drawn on the video follow the people; and the default (one source
image, nothing clicked) is byte for byte what it was.


inswapper
---------

`inswapper` projects the source embedding through a 512×512 matrix stored as the last initializer of its ONNX graph.
`onnx_init.rs` reads it straight from the file by seeking through the protobuf (no onnx dependency, the 550 MB model is
never loaded into memory) and caches it; `cargo test inswapper_matrix -- --ignored` checks it against `onnx.load` values.


Resampling
----------

The models were trained on OpenCV-resampled crops, so the exact interpolation matters, and `imgops.rs` reproduces it:

* `warp_affine` and `resize` are plain bilinear with **no anti-aliasing** (OpenCV treats `warpAffine(..., INTER_AREA)` as
  bilinear, so a face much larger than the model crop aliases exactly as OpenCV's would).
* `resize_area` / `resize_area_u8` are `INTER_AREA` (fractional-weight area averaging), used for the colour match, the
  expression restorer / face editor crops, the edtalk lip syncer and the age modifier output.
* `resize_cubic` is `INTER_CUBIC` (a = −0.75), and `match_frame_color` rounds its working sizes to even numbers.

`tools/make_resample_fixtures.py` writes OpenCV reference outputs for 50+ cases (crop warps at scales 1.0 to 0.15, paste-back
warps, area / linear / cubic resizes, the whole colour match), and
`FF_RESAMPLE_DIR=<dir> cargo test --release resample_parity -- --ignored --nocapture` prints the difference per case. Every
case is within one grey level of OpenCV (the colour match within three) except `INTER_AREA` where one axis grows by a
non-integer factor while the other shrinks, which OpenCV handles on a separate path and the app never requests.


Testing
-------

```
cargo test --release                  # unit tests, no models needed
cargo test --release -- --ignored     # tests that need models in .assets/models (and, for some, env variables)
```

The reference fixtures under `tests/fixtures` and the resampling cases come from `tools/*.py` (numpy, scipy, OpenCV,
onnxruntime; run with `python3 -I`). They are only needed to regenerate fixtures, never to build or run the app.

Accelerators change numerics slightly: the same swap on CPU and on CoreML differs by ~44 dB PSNR on a large face, which is
fp16 precision, not a bug. `FACEFUSION_PROVIDERS=cpu` pins everything to the CPU for exact comparisons.


Releasing
---------

`.github/workflows/release.yml` builds and publishes everything. To cut a release, set `version` in `Cargo.toml`
(`cargo build` updates `Cargo.lock`; commit both), then push a matching tag:

```
git tag v0.2.0 && git push origin v0.2.0
```

The workflow refuses a tag that does not match `Cargo.toml`. It tests and packages every platform and accelerator family
(see *Downloads*), builds the Debian packages, publishes the container images (CPU, CUDA, OpenVINO) to GHCR, and only then creates
the GitHub release with all files, `SHA256SUMS` and generated notes; a tag with a suffix (`v0.2.0-rc1`) is marked as a pre-release.
*Actions → release → Run workflow* does the same builds without publishing a release and without pushing the image
(the packages stay available as workflow artifacts), which is the way to check a change to the workflow itself.
`tools/package.py <name>` makes one archive locally.


License
-------

OpenRAIL-AS, see [LICENSE.md](LICENSE.md). This project builds on [FaceFusion](https://github.com/facefusion/facefusion) by
Henry Ruhs; the models it downloads are published by that project.
