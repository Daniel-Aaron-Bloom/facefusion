//! Webcam.
//!
//! The camera belongs to the browser (`getUserMedia`), so the browser captures, and this module is a
//! WebSocket session that turns frames into processed frames:
//!
//! ```text
//! client → server  text   {"type":"start", source_ids, settings, mode, width, height, fps}
//!                         {"type":"settings", source_ids, settings}        (any time, applied live)
//!                  binary [seq u32 LE][JPEG]
//! server → client  text   {"type":"status", state:"loading"|"ready", message, skipped:[…]}
//!                         {"type":"error", message}
//!                  binary [seq u32 LE][kind u8: 1 = JPEG, 0 = dropped][compute ms u32 LE][JPEG]
//! ```
//!
//! * Frames are processed on `execution_thread_count` workers. A live camera must not
//!   build up a backlog, so a frame that arrives while every worker is busy is answered with "dropped".
//! * Changing settings or sources never stalls the stream: the new configuration is prepared in the background
//!   (models downloaded and loaded, source identity detected) and swapped in atomically when it is ready; frames
//!   keep flowing through the previous one meanwhile.
//! * `mode` `udp` / `v4l2` additionally pipe the processed frames into ffmpeg (a UDP MPEG-TS stream, or the
//!   Linux virtual camera devices).
//! * Processors that cannot stream are skipped with a notice: `expression_restorer` and
//!   `lip_syncer` without an audio source (it would only lip-sync to silence).

use crate::{
    AppState,
    client_id::ClientId,
    content_analyser,
    control::Control,
    error::{Blocked, CancellationToken, RunError},
    faces,
    ffmpeg::{Args, Process},
    imgops::{Img, Mask},
    options::{FaceSelectorMode, Processor, Size, WebcamMode},
    pipeline::{self, FrameJob, Source},
    preview,
    processors::Frame,
    settings::Settings,
    video,
};
use anyhow::{Context, Result, anyhow, bail};
use arc_swap::ArcSwapOption;
use axum::{
    body::Bytes,
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    response::Response,
};
use crossbeam_channel::{Sender, bounded};
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use std::{
    borrow::Cow,
    io::Write,
    process::Stdio,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Instant,
};
use tokio::sync::{Semaphore, mpsc};

/// What a binary reply carries.
#[derive(Clone, Copy)]
#[repr(u8)]
enum Kind {
    /// The frame was not processed (every worker busy, or the stream is over).
    Dropped = 0,
    /// A processed JPEG.
    Frame = 1,
}

const JPEG_QUALITY: u8 = 85;

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ClientMessage {
    Start {
        source_ids: Vec<ClientId>,
        settings: Box<Settings>,
        mode: WebcamMode,
        width: usize,
        height: usize,
        fps: u32,
    },
    Settings {
        source_ids: Vec<ClientId>,
        settings: Box<Settings>,
    },
}

/// What frames are processed with. Replaced as a whole, so a frame never sees half a configuration.
struct Live {
    settings: Settings,
    source: Source,
}

pub async fn socket(State(app): State<Arc<AppState>>, ws: WebSocketUpgrade) -> Response {
    ws.max_message_size(32 << 20)
        .on_upgrade(move |socket| session(app, socket))
}

type Tx = mpsc::Sender<Message>;

/// What the server tells the client as text (frames go back as binary, see [`pack_reply`]).
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Reply {
    Status(Status),
    Error {
        message: String,
        /// The session is over: the client stops its camera.
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        fatal: bool,
    },
}

#[derive(Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
enum Status {
    Loading {
        message: &'static str,
    },
    /// Frames are processed from now on; `skipped` names what the settings asked for that a live stream cannot do.
    Ready {
        skipped: Vec<String>,
    },
}

impl Reply {
    fn error(message: impl ToString) -> Self {
        Self::Error {
            message: message.to_string(),
            fatal: false,
        }
    }
}

fn text(reply: &Reply) -> Message {
    // a reply holds only strings and numbers, which always serialise
    Message::Text(
        serde_json::to_string(reply)
            .expect("replies are plain data")
            .into(),
    )
}

/// `[seq u32][kind u8][compute_ms u32][payload]`
fn pack_reply(seq: u32, kind: Kind, ms: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(9 + payload.len());
    out.extend_from_slice(&seq.to_le_bytes());
    out.push(kind as u8);
    out.extend_from_slice(&ms.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

struct Started {
    /// Every `step`-th frame goes through the content analyser (`int(fps)`, like `streamer.analyse_stream`).
    step: u64,
    counter: Arc<AtomicU64>,
    size: Size,
    workers: Arc<Semaphore>,
    stream: Option<Arc<Stream>>,
}

struct Session {
    app: Arc<AppState>,
    tx: Tx,
    closed: CancellationToken,
    live: Arc<ArcSwapOption<Live>>,
    generation: Arc<AtomicU64>,
    started: Option<Started>,
    /// Set when the content analyser flagged the stream: nothing is processed afterwards.
    blocked: Arc<AtomicBool>,
}

async fn session(app: Arc<AppState>, socket: WebSocket) {
    let (mut sink, mut incoming) = socket.split();
    let (tx, mut outgoing) = mpsc::channel::<Message>(16);
    let writer = tokio::spawn(async move {
        while let Some(message) = outgoing.recv().await {
            if sink.send(message).await.is_err() {
                break;
            }
        }
    });

    let _live_session = app.live_session();

    let mut session = Session {
        app,
        tx,
        closed: CancellationToken::new(),
        live: Arc::default(),
        generation: Arc::default(),
        started: None,
        blocked: Arc::default(),
    };
    let stopping = session.app.shutting_down();
    tokio::pin!(stopping);
    loop {
        let message = tokio::select! {
            message = incoming.next() => match message { Some(Ok(message)) => message, _ => break },
            () = &mut stopping => break,
        };
        match message {
            Message::Text(raw) => match serde_json::from_str::<ClientMessage>(&raw) {
                Ok(control) => {
                    if let Err(e) = session.control(control) {
                        let _ = session.tx.send(text(&Reply::error(format!("{e:#}")))).await;
                    }
                }
                Err(e) => {
                    let _ = session
                        .tx
                        .send(text(&Reply::error(format!("bad message: {e}"))))
                        .await;
                }
            },
            Message::Binary(data) => session.frame(data),
            Message::Close(_) => break,
            _ => {}
        }
    }
    session.closed.cancel();
    writer.abort();
}

impl Session {
    fn control(&mut self, control: ClientMessage) -> Result<()> {
        match control {
            ClientMessage::Start {
                source_ids,
                settings,
                mode,
                width,
                height,
                fps,
            } => {
                if self.started.is_some() {
                    bail!("the webcam is already started");
                }
                let size = Size::new(width.clamp(16, 4096), height.clamp(16, 4096));
                let stream = match mode {
                    WebcamMode::Inline => None,
                    WebcamMode::Udp | WebcamMode::V4l2 => {
                        Some(Arc::new(Stream::open(mode, size, fps.clamp(1, 60))?))
                    }
                };
                self.started = Some(Started {
                    step: u64::from(fps).max(1),
                    counter: Arc::default(),
                    size,
                    workers: Arc::new(Semaphore::new(settings.execution_thread_count.max(1))),
                    stream,
                });
                self.apply(source_ids, *settings);
            }
            ClientMessage::Settings {
                source_ids,
                settings,
            } => {
                if self.started.is_none() {
                    bail!("the webcam is not started");
                }
                self.apply(source_ids, *settings);
            }
        }
        Ok(())
    }

    /// Prepare a configuration in the background; the newest request wins.
    fn apply(&self, source_ids: Vec<ClientId>, settings: Settings) {
        let generation = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        let (app, tx, live, current) = (
            self.app.clone(),
            self.tx.clone(),
            self.live.clone(),
            self.generation.clone(),
        );
        tokio::spawn(async move {
            let _ = tx
                .send(text(&Reply::Status(Status::Loading {
                    message: "Loading models…",
                })))
                .await;
            let prepared = tokio::select! {
                r = prepare(&app, source_ids, settings) => r,
                () = tx.closed() => return,
            };
            if current.load(Ordering::SeqCst) != generation {
                return; // superseded while loading
            }
            match prepared {
                Ok((config, skipped)) => {
                    live.store(Some(Arc::new(config)));
                    let _ = tx
                        .send(text(&Reply::Status(Status::Ready { skipped })))
                        .await;
                }
                Err(e) => {
                    let _ = tx.send(text(&Reply::error(format!("{e:#}")))).await;
                }
            }
        });
    }

    fn frame(&self, data: Bytes) {
        let Some(started) = &self.started else { return };
        // `[seq u32][jpeg …]`
        let Some((seq, [_, ..])) = data.split_first_chunk::<4>() else {
            return;
        };
        let seq = u32::from_le_bytes(*seq);
        let live = self
            .live
            .load_full()
            .filter(|_| !self.blocked.load(Ordering::SeqCst));
        let permit = started.workers.clone().try_acquire_owned().ok();
        let (Some(live), Some(permit)) = (live, permit) else {
            let _ = self.tx.try_send(Message::Binary(
                pack_reply(seq, Kind::Dropped, 0, &[]).into(),
            ));
            return;
        };
        let (app, tx, closed, size, stream) = (
            self.app.clone(),
            self.tx.clone(),
            self.closed.clone(),
            started.size,
            started.stream.clone(),
        );
        let analyse =
            started.counter.fetch_add(1, Ordering::SeqCst) % started.step == started.step - 1;
        let blocked = self.blocked.clone();
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let t = Instant::now();
            let reply = match process(&app, &live, &data[4..], &closed, analyse)
                .and_then(|img| encode(seq, &img, size, stream.as_deref(), t))
            {
                Ok(reply) => reply,
                Err(e) => {
                    match RunError::from(e) {
                        RunError::Blocked(e) => {
                            // the stream ends, the client stops its camera
                            if !blocked.swap(true, Ordering::SeqCst) {
                                let _ = tx.blocking_send(text(&Reply::Error {
                                    message: e.to_string(),
                                    fatal: true,
                                }));
                            }
                        }
                        e => tracing::warn!("webcam frame {seq}: {e}"),
                    }
                    pack_reply(seq, Kind::Dropped, 0, &[])
                }
            };
            let _ = tx.blocking_send(Message::Binary(reply.into()));
        });
    }
}

/// Settings + sources → what frames are processed with, once every model is ready.
async fn prepare(
    app: &Arc<AppState>,
    source_ids: Vec<ClientId>,
    mut s: Settings,
) -> Result<(Live, Vec<String>)> {
    // the webcam always follows one face (`state_manager.init_item('face_selector_mode', 'one')`)
    s.selector.mode = FaceSelectorMode::One;
    // there is no picture to pick target faces from: the face it follows takes the first source face
    s.source.targets.clear();
    s.source.assignments.clear();
    s.source.rest = None;
    s.output.image_scale = crate::ranged::Scale::of(1.0);

    let mut sources = Vec::new();
    for id in &source_ids {
        sources.push((
            id.clone(),
            app.uploads
                .wait(id)
                .await
                .context("source upload failed")?
                .path,
        ));
    }
    let has_audio = sources.iter().any(|(_, p)| crate::audio::is_audio_name(p));
    let images: Vec<_> = sources
        .into_iter()
        .filter(|(_, p)| !crate::audio::is_audio_name(p))
        .collect();

    let mut skipped = Vec::new();
    s.processors.retain(|p| match p {
        Processor::ExpressionRestorer => {
            skipped.push("expression restorer cannot run on a live stream".to_string());
            false
        }
        Processor::LipSyncer if !has_audio => {
            skipped.push("lip syncer needs an audio source".to_string());
            false
        }
        _ => true,
    });
    if s.has(Processor::FaceSwapper) && images.is_empty() {
        bail!("choose a source face image");
    }

    let units = s.job_units();
    app.readiness.ensure(units.clone());
    app.readiness.wait_ready(&units).await?;

    let (app2, s2) = (app.clone(), s.clone());
    let source = tokio::task::spawn_blocking(move || -> Result<Source> {
        let loaded = images
            .iter()
            .map(|(id, path)| preview::load_image(&app2, id, path, preview::SOURCE_DIM))
            .collect::<Result<Vec<_>>>()?;
        let sources: Vec<(ClientId, Arc<Img>)> = images
            .iter()
            .zip(&loaded)
            .map(|((id, _), decoded)| (id.clone(), decoded.img.clone()))
            .collect();
        let detect = |id: &ClientId, img: &Img| {
            Ok(preview::cached_faces(
                &app2,
                &preview::PictureKey::upload(id),
                preview::SOURCE_DIM,
                img,
                &s2,
            )?
            .to_vec())
        };
        pipeline::detect_source(detect, &s2, &sources, &CancellationToken::new())
    })
    .await??;
    Ok((
        Live {
            settings: s,
            source,
        },
        skipped,
    ))
}

/// `streamer.process_stream_frame` for one JPEG.
fn process(
    app: &AppState,
    live: &Live,
    jpeg: &[u8],
    closed: &CancellationToken,
    analyse: bool,
) -> Result<Img> {
    let rgb = image::load_from_memory_with_format(jpeg, image::ImageFormat::Jpeg)
        .context("not a JPEG frame")?
        .to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let img = video::bytes_to_img(rgb.as_raw(), Size::new(w, h));
    if analyse && content_analyser::detect_nsfw(&app.work.engine, &img)? {
        return Err(Blocked.into());
    }
    let s = &live.settings;
    if s.processors.is_empty() {
        return Ok(img);
    }
    let detected = if s.needs_faces() {
        faces::detect_faces(&app.work.engine, &img, &s.detector, s.needs_classifier())?
    } else {
        vec![]
    };
    let mut mask = Mask::new(w, h);
    mask.data.fill(1.0);
    let work = Frame {
        img: img.clone(),
        mask,
    };
    let job = FrameJob {
        settings: s,
        source: &live.source,
        orig: &img,
        detected,
        reference: None,
        targets: &[],
        voice: None,
    };
    let out = pipeline::process_frame(
        &app.work.engine,
        &app.work.registry,
        job,
        work,
        Control::quiet(closed),
    )?;
    Ok(out.img)
}

fn encode(
    seq: u32,
    img: &Img,
    size: Size,
    stream: Option<&Stream>,
    started: Instant,
) -> Result<Vec<u8>> {
    if let Some(stream) = stream {
        let fitted = if (img.w, img.h) == (size.w, size.h) {
            Cow::Borrowed(img)
        } else {
            Cow::Owned(img.resize(size.w, size.h))
        };
        stream.push(seq, video::img_to_bytes(&fitted));
    }
    let mut jpeg = Vec::new();
    img.to_rgb8()
        .write_with_encoder(image::codecs::jpeg::JpegEncoder::new_with_quality(
            &mut jpeg,
            JPEG_QUALITY,
        ))?;
    Ok(pack_reply(
        seq,
        Kind::Frame,
        started.elapsed().as_millis() as u32,
        &jpeg,
    ))
}

/* ---------------- udp / v4l2 output (streamer.open_stream) ---------------- */

/// ffmpeg arguments that read raw RGB frames on stdin and publish them.
fn stream_args(mode: WebcamMode, size: Size, fps: u32, outputs: &[String]) -> Args {
    let args = Args::quiet()
        .flag("-f", "rawvideo")
        .flag("-pix_fmt", "rgb24")
        .flag("-s", size.to_string())
        .flag("-r", fps)
        .flag("-i", "-");
    match mode {
        WebcamMode::Udp => args
            .flag("-f", "mpegts")
            .flag("-b:v", "2000k")
            .arg("udp://localhost:27000?pkt_size=1316"),
        WebcamMode::V4l2 | WebcamMode::Inline => args.flag("-f", "v4l2").args(outputs),
    }
}

/// The virtual video devices of a Linux box (v4l2loopback).
fn v4l2_outputs() -> Result<Vec<String>> {
    let dir = "/sys/devices/virtual/video4linux";
    let names = std::fs::read_dir(dir).map_err(|_| {
        anyhow!("stream v4l2 could not be loaded: no virtual video devices ({dir})")
    })?;
    let outputs: Vec<String> = names
        .filter_map(std::result::Result::ok)
        .map(|e| format!("/dev/{}", e.file_name().to_string_lossy()))
        .collect();
    if outputs.is_empty() {
        bail!("stream v4l2 could not be loaded: no virtual video devices in {dir}");
    }
    Ok(outputs)
}

/// Lets a frame through only if it is newer than the newest so far (sequence numbers wrap around).
struct Newest(AtomicU64);

impl Newest {
    /// Before the first frame: no `u32` sequence number is this.
    const NONE: u64 = u64::MAX;

    fn admit(&self, seq: u32) -> bool {
        let newer = |last: u64| last == Self::NONE || seq.wrapping_sub(last as u32) <= u32::MAX / 2;
        self.0
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |last| {
                newer(last).then_some(u64::from(seq))
            })
            .is_ok()
    }
}

impl Default for Newest {
    fn default() -> Self {
        Self(AtomicU64::new(Self::NONE))
    }
}

/// The processed frames, piped into an ffmpeg that publishes them. Dropping it stops ffmpeg and its writer thread.
struct Stream {
    frames: Sender<Vec<u8>>,
    newest: Newest,
    /// Field order matters: the process goes last, after the channel that feeds its writer has closed.
    _process: Process,
}

impl Stream {
    fn open(mode: WebcamMode, size: Size, fps: u32) -> Result<Self> {
        let outputs = if mode == WebcamMode::V4l2 {
            v4l2_outputs()?
        } else {
            vec![]
        };
        let mut process =
            stream_args(mode, size, fps, &outputs).spawn(Stdio::piped(), Stdio::null())?;
        let mut stdin = process.stdin()?;
        let (frames, queue) = bounded::<Vec<u8>>(2);
        std::thread::spawn(move || {
            while let Ok(bytes) = queue.recv() {
                if stdin.write_all(&bytes).is_err() {
                    break;
                }
            }
        });
        Ok(Self {
            frames,
            newest: Newest::default(),
            _process: process,
        })
    }

    /// Frames are written in order; a late (older) frame is dropped, as is one the encoder cannot take yet.
    fn push(&self, seq: u32, bytes: Vec<u8>) {
        if self.newest.admit(seq) {
            let _ = self.frames.try_send(bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replies_are_framed() {
        let r = pack_reply(0x01020304, Kind::Frame, 258, b"jpg");
        assert_eq!(r, [4, 3, 2, 1, 1, 2, 1, 0, 0, b'j', b'p', b'g']);
        assert_eq!(pack_reply(7, Kind::Dropped, 0, &[]).len(), 9);
    }

    /// `web/app.js` reads these exact field names.
    #[test]
    fn replies_keep_the_wire_format_the_ui_reads() {
        let wire = |reply: Reply| serde_json::to_value(reply).unwrap();
        assert_eq!(
            wire(Reply::Status(Status::Loading {
                message: "Loading models…"
            })),
            serde_json::json!({ "type": "status", "state": "loading", "message": "Loading models…" })
        );
        assert_eq!(
            wire(Reply::Status(Status::Ready {
                skipped: vec!["lip_syncer".into()]
            })),
            serde_json::json!({ "type": "status", "state": "ready", "skipped": ["lip_syncer"] })
        );
        assert_eq!(
            wire(Reply::error("boom")),
            serde_json::json!({ "type": "error", "message": "boom" })
        );
        assert_eq!(
            wire(Reply::Error {
                message: "nsfw".into(),
                fatal: true
            }),
            serde_json::json!({ "type": "error", "message": "nsfw", "fatal": true })
        );
    }

    #[test]
    fn control_messages_parse() {
        let start: ClientMessage = serde_json::from_str(r#"{"type":"start","source_ids":["a"],"settings":{"processors":["face_swapper"]},"mode":"udp","width":640,"height":480,"fps":30}"#).unwrap();
        assert!(matches!(
            start,
            ClientMessage::Start {
                width: 640,
                fps: 30,
                ..
            }
        ));
        let update: ClientMessage =
            serde_json::from_str(r#"{"type":"settings","source_ids":[],"settings":{}}"#).unwrap();
        assert!(matches!(update, ClientMessage::Settings { .. }));
    }

    #[test]
    fn stream_commands() {
        let udp = stream_args(WebcamMode::Udp, Size::new(640, 480), 30, &[]);
        assert_eq!(
            udp.as_slice().join(" "),
            "-v error -f rawvideo -pix_fmt rgb24 -s 640x480 -r 30 -i - -f mpegts -b:v 2000k udp://localhost:27000?pkt_size=1316"
        );
        let v4l2 = stream_args(
            WebcamMode::V4l2,
            Size::new(1280, 720),
            15,
            &["/dev/video2".into(), "/dev/video3".into()],
        );
        assert_eq!(
            v4l2.as_slice().join(" "),
            "-v error -f rawvideo -pix_fmt rgb24 -s 1280x720 -r 15 -i - -f v4l2 /dev/video2 /dev/video3"
        );
    }

    #[test]
    fn older_frames_are_not_admitted() {
        let newest = Newest::default();
        let admitted: Vec<u32> = [1, 3, 2, 4]
            .into_iter()
            .filter(|&seq| newest.admit(seq))
            .collect();
        assert_eq!(admitted, [1, 3, 4]);
        // the counter wraps around: 0 comes after u32::MAX
        let newest = Newest::default();
        assert!(newest.admit(u32::MAX) && newest.admit(0) && !newest.admit(u32::MAX - 1));
    }
}
