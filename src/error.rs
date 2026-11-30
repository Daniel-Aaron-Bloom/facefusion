//! Errors that callers react to. Everything else is an `anyhow::Error` with a message for the user.

use crate::unit_id::UnitId;
use thiserror::Error;
pub use tokio_util::sync::CancellationToken;

/// The work was given up on (the user pressed cancel, or the client went away).
#[derive(Debug, Error)]
#[error("cancelled")]
pub struct Cancelled;

/// The content analyser flagged the target, so it is not processed.
#[derive(Debug, Error)]
#[error("the content analyser flagged the target as NSFW, so it was not processed")]
pub struct Blocked;

/// A model a job was waiting for could not be downloaded or loaded.
#[derive(Debug, Error)]
#[error("{unit}: {message}")]
pub struct ModelFailed {
    pub unit: UnitId,
    pub message: String,
}

/// The server stopped while something was still waiting on it.
#[derive(Debug, Error)]
#[error("server shutting down")]
pub struct ShuttingDown;

/// An upload a job refers to did not arrive.
#[derive(Debug, Error)]
#[error("{0}")]
pub struct UploadFailed(pub String);

/// How a piece of work ended when it produced no result. The workflows are written with `anyhow` (a failure is a
/// message for the user); what the callers need to tell apart is only whether it was stopped on purpose, blocked, or
/// broke, and `From<anyhow::Error>` is the one place that reads that off the error.
#[derive(Debug, Error)]
pub enum RunError {
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error(transparent)]
    Blocked(#[from] Blocked),
    #[error("{0:#}")]
    Failed(anyhow::Error),
}

impl From<anyhow::Error> for RunError {
    fn from(error: anyhow::Error) -> Self {
        for cause in error.chain() {
            match cause.downcast_ref::<RunError>() {
                Some(Self::Cancelled(_)) => return Self::Cancelled(Cancelled),
                Some(Self::Blocked(_)) => return Self::Blocked(Blocked),
                Some(Self::Failed(_)) => break,
                None if cause.is::<Cancelled>() => return Self::Cancelled(Cancelled),
                None if cause.is::<Blocked>() => return Self::Blocked(Blocked),
                None => {}
            }
        }
        Self::Failed(error)
    }
}

/// `token.check()?` as the one-line way for long loops to stop when cancelled.
pub trait CancelExt {
    fn check(&self) -> Result<(), Cancelled>;
}

impl CancelExt for CancellationToken {
    fn check(&self) -> Result<(), Cancelled> {
        if self.is_cancelled() {
            Err(Cancelled)
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;

    #[test]
    fn cancellation_is_recognised_through_added_context() {
        let token = CancellationToken::new();
        assert!(token.check().is_ok());
        token.cancel();
        let error: anyhow::Error = token.check().unwrap_err().into();
        assert!(matches!(RunError::from(error), RunError::Cancelled(_)));
        let error: anyhow::Error = token.check().unwrap_err().into();
        let wrapped = Err::<(), _>(error)
            .context("benchmark 720p failed")
            .unwrap_err();
        assert!(
            matches!(RunError::from(wrapped), RunError::Cancelled(_)),
            "context must not hide it"
        );
        assert!(
            matches!(
                RunError::from(anyhow::anyhow!("cancelled")),
                RunError::Failed(_)
            ),
            "the word alone is just a message"
        );
    }

    #[test]
    fn a_classified_error_stays_classified_when_it_passes_through_anyhow_again() {
        let blocked: anyhow::Error = RunError::from(anyhow::Error::from(Blocked)).into();
        let wrapped = blocked.context("step 2 of nightly");
        assert!(matches!(RunError::from(wrapped), RunError::Blocked(_)));
        let failed: anyhow::Error = RunError::from(anyhow::anyhow!("disk full")).into();
        let message = RunError::from(failed.context("step 1")).to_string();
        assert_eq!(message, "step 1: disk full");
    }

    #[test]
    fn child_tokens_follow_their_parent_but_not_the_other_way() {
        let parent = CancellationToken::new();
        let child = parent.child_token();
        child.cancel();
        assert!(!parent.is_cancelled());
        let child = parent.child_token();
        parent.cancel();
        assert!(child.is_cancelled());
    }
}
