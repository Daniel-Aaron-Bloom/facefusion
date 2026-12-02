//! The HTTP API end to end, without a socket: requests go straight into the router.
//! No models are needed; nothing here starts a run.

use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use facefusion::{AppState, Config, server};
use std::sync::{Arc, OnceLock};
use tower::ServiceExt;

/// ONNX Runtime allows one environment per process, so the tests share one application.
fn app() -> Arc<AppState> {
    static APP: OnceLock<(Arc<AppState>, tempfile::TempDir)> = OnceLock::new();
    APP.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let (app, _queue) = AppState::new(Config::under(dir.path())).unwrap();
        (app, dir)
    })
    .0
    .clone()
}

fn router() -> Router {
    server::router(app())
}

async fn call(request: Request<Body>) -> (StatusCode, String) {
    let response = router().oneshot(request).await.unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8_lossy(&body).into_owned())
}

fn json(method: &str, uri: &str, body: &str) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn plain(method: &str, uri: &str) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(uri)
        .body(Body::empty())
        .unwrap()
}

#[tokio::test]
async fn the_ui_is_served_with_what_this_build_supports() {
    let (status, page) = call(plain("GET", "/")).await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        page.contains("window.RUNTIME = "),
        "the runtime options are injected before the first paint"
    );
    assert!(page.contains("\"github\""));
    assert_eq!(
        call(plain("GET", "/nothing-here")).await.0,
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn settings_are_checked_where_they_enter() {
    // (accepted settings start downloading the models they need, so only the rejections are exercised here)
    for bad in [
        r#"{"processors":["teleporter"]}"#,
        r#"{"face_mask_types":["circle"]}"#,
        r#"{"face_detector_size":"big"}"#,
        r#"{"face_selector_gender":"robot"}"#,
        r#"{"video_memory_strategy":"greedy"}"#,
        r#"{"face_swapper_model":"no_such_model"}"#,
        r#"{"face_enhancer_model":"hyperswap_1a_256"}"#,
        r#"{"source_face_mode":"some"}"#,
        r#"{"output_format":"gif"}"#,
        r#"{"source_face_targets":[{"samples":[],"overrides":{"output_format":"png"}}]}"#, // not a face's to choose
        r#"{"source_face_targets":[{"samples":[],"overrides":{"face_editor_mouth_smile":5}}]}"#,
        r#"{"source_face_picks":[[{"image":-1,"face":0}]]}"#,
        r#"{"source_face_picks":[{"image":0,"face":0}]}"#, // a face is not a source face: a group of them is
        r#"{"source_face_assignments":[{"source":0}]}"#,
        r#"{"source_face_targets":[{"samples":[{"frame":0,"bbox":[0,0,1]}]}]}"#,
        r#"{"source_face_rest":-1}"#,
    ] {
        assert_eq!(
            call(json("PUT", "/api/settings", bad)).await.0,
            StatusCode::UNPROCESSABLE_ENTITY,
            "{bad}"
        );
    }
}

#[tokio::test]
async fn the_faces_of_a_request_are_looked_at_only_if_the_request_is_sound() {
    // (a sound request would wait for uploads and download the face models, so only rejections are exercised here)
    for bad in [
        r#"{"settings":{}}"#,                                       // no sources
        r#"{"source_ids":["../a"],"target_id":"b","settings":{}}"#, // an id that is no file name
        r#"{"source_ids":["a"],"target_id":"b","settings":{"source_face_mode":"some"}}"#,
    ] {
        assert!(
            call(json("POST", "/api/faces", bad))
                .await
                .0
                .is_client_error(),
            "{bad}"
        );
    }
}

#[tokio::test]
async fn stored_jobs_follow_their_lifecycle() {
    assert_eq!(
        call(json(
            "POST",
            "/api/stored-jobs",
            r#"{"id":"api-lifecycle"}"#
        ))
        .await
        .0,
        StatusCode::OK
    );
    let (_, listing) = call(plain("GET", "/api/stored-jobs")).await;
    let listing: serde_json::Value = serde_json::from_str(&listing).unwrap();
    assert!(
        listing["drafted"]
            .as_array()
            .unwrap()
            .iter()
            .any(|job| job["id"] == "api-lifecycle")
    );

    let (status, message) = call(json(
        "POST",
        "/api/stored-jobs",
        r#"{"id":"api-lifecycle"}"#,
    ))
    .await;
    assert_eq!(
        status,
        StatusCode::CONFLICT,
        "a job id is used once: {message}"
    );

    let (status, message) = call(plain("POST", "/api/stored-jobs/api-lifecycle/run")).await;
    assert_eq!(
        (status, message.as_str()),
        (StatusCode::CONFLICT, "only queued jobs can run")
    );
    let (status, _) = call(plain("POST", "/api/stored-jobs/api-lifecycle/submit")).await;
    assert_eq!(
        status,
        StatusCode::CONFLICT,
        "an empty job cannot be submitted"
    );

    assert_eq!(
        call(plain("DELETE", "/api/stored-jobs/api-lifecycle"))
            .await
            .0,
        StatusCode::NO_CONTENT
    );
    assert_eq!(
        call(plain("DELETE", "/api/stored-jobs/api-lifecycle"))
            .await
            .0,
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn files_are_only_served_from_their_own_folders() {
    assert_eq!(
        call(plain("GET", "/api/outputs/..%2Fsecret")).await.0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        call(plain("GET", "/api/job-files/..%2Fx/file")).await.0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        call(plain("PUT", "/api/uploads/not%20an%20id?name=a.png"))
            .await
            .0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        call(plain("POST", "/api/jobs/..%2Fx/cancel")).await.0,
        StatusCode::BAD_REQUEST
    );
    // an id the browser chose ends up in a file name, so a run cannot be named `../x`
    let run = r#"{"id":"../x","source_ids":[],"target_id":"t","settings":{}}"#;
    assert_eq!(
        call(json("POST", "/api/jobs", run)).await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
}

#[tokio::test]
async fn an_uploaded_image_is_stored_and_acknowledged() {
    let request = Request::builder()
        .method("PUT")
        .uri("/api/uploads/test-upload-1?name=face.png")
        .body(Body::from(vec![1u8, 2, 3]))
        .unwrap();
    let (status, body) = call(request).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&body).unwrap()["kind"],
        "image"
    );
    assert!(
        app()
            .config
            .uploads_dir()
            .join("test-upload-1.png")
            .is_file()
    );
}

#[tokio::test]
async fn a_kept_upload_can_be_recovered_and_fetched() {
    let request = Request::builder()
        .method("PUT")
        .uri("/api/uploads/test-kept-1?name=face.png&keep=test-tab-1")
        .body(Body::from(vec![7u8, 8, 9]))
        .unwrap();
    assert_eq!(call(request).await.0, StatusCode::OK);
    let (status, body) = call(plain("GET", "/api/recovery/test-tab-1")).await;
    assert_eq!(
        (status, body.as_str()),
        (StatusCode::OK, r#"["test-kept-1"]"#)
    );
    assert_eq!(call(plain("GET", "/api/recovery/test-tab-2")).await.1, "[]");
    let (status, body) = call(plain("GET", "/api/uploads/test-kept-1")).await;
    assert_eq!(
        (status, body.as_bytes()),
        (StatusCode::OK, &[7u8, 8, 9][..])
    );
    assert_eq!(
        call(plain("GET", "/api/uploads/never-sent")).await.0,
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn an_upload_that_arrived_can_be_kept_afterwards() {
    let request = Request::builder()
        .method("PUT")
        .uri("/api/uploads/test-later-1?name=face.png")
        .body(Body::from(vec![1u8]))
        .unwrap();
    assert_eq!(call(request).await.0, StatusCode::OK);
    let keep = r#"{"ids":["test-later-1","never-sent"]}"#;
    let (status, body) = call(json("POST", "/api/recovery/test-tab-3", keep)).await;
    assert_eq!(
        (status, body.as_str()),
        (StatusCode::OK, r#"["test-later-1"]"#)
    );
    assert_eq!(
        call(plain("GET", "/api/recovery/test-tab-3")).await.1,
        r#"["test-later-1"]"#
    );
}

#[tokio::test]
async fn a_step_says_where_it_goes_and_insert_and_remix_name_a_step() {
    assert_eq!(
        call(json("POST", "/api/stored-jobs", r#"{"id":"api-steps"}"#))
            .await
            .0,
        StatusCode::OK
    );
    let steps = "/api/stored-jobs/api-steps/steps";
    let step = |placement: &str| {
        format!(r#"{{{placement},"settings":{{"processors":["face_enhancer"]}}}}"#)
    };

    // the placement is part of the body's shape: no mode, an unknown mode, or insert and remix without an index
    for bad in [
        r#""index":0"#,
        r#""mode":"sideways""#,
        r#""mode":"insert""#,
        r#""mode":"remix""#,
    ] {
        assert_eq!(
            call(json("POST", steps, &step(bad))).await.0,
            StatusCode::UNPROCESSABLE_ENTITY,
            "{bad}"
        );
    }
    // a well-formed placement gets as far as the job itself
    let (status, message) = call(json("POST", steps, &step(r#""mode":"add""#))).await;
    assert_eq!(
        (status, message.as_str()),
        (StatusCode::BAD_REQUEST, "a step needs a target")
    );
    let (status, _) = call(json("POST", steps, &step(r#""mode":"remix","index":3"#))).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "there is no step 3 to remix");

    call(plain("DELETE", "/api/stored-jobs/api-steps")).await;
}
