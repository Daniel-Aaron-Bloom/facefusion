//! What a long piece of work is handed besides its inputs: the way to stop it and the way it says how far it got.

use crate::error::{CancelExt as _, CancellationToken, Cancelled};

/// The cancel token and the progress report of one run, passed around as one value.
#[derive(Clone, Copy)]
pub struct Control<'a> {
    cancel: &'a CancellationToken,
    report: &'a dyn Fn(f32, &str),
}

fn ignore(_: f32, _: &str) {}

impl<'a> Control<'a> {
    /// `report(fraction, message)` is told how far the work has got, `fraction` being 0 to 1.
    pub fn new(cancel: &'a CancellationToken, report: &'a dyn Fn(f32, &str)) -> Self {
        Self { cancel, report }
    }

    /// Cancellable, but nobody is told about progress.
    pub fn quiet(cancel: &'a CancellationToken) -> Self {
        Self::new(cancel, &ignore)
    }

    pub fn token(&self) -> &'a CancellationToken {
        self.cancel
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    /// `control.check()?` as the one-line way for long loops to stop when cancelled.
    pub fn check(&self) -> Result<(), Cancelled> {
        self.cancel.check()
    }

    pub fn progress(&self, fraction: f32, message: &str) {
        (self.report)(fraction, message);
    }

    /// Run `body` with a control whose reports are rewritten by `map` before they reach this one: the part of the
    /// work it does is one slice of the whole, and its messages may want a prefix.
    pub fn remap<T>(
        &self,
        map: impl Fn(f32, &str) -> (f32, String),
        body: impl FnOnce(Control<'_>) -> T,
    ) -> T {
        let report = |fraction: f32, message: &str| {
            let (fraction, message) = map(fraction, message);
            self.progress(fraction, &message);
        };
        body(Control::new(self.cancel, &report))
    }

    /// Run `body` as the part of the work that spans `start..start + span` of this one.
    pub fn within<T>(&self, start: f32, span: f32, body: impl FnOnce(Control<'_>) -> T) -> T {
        let report = |fraction: f32, message: &str| self.progress(start + span * fraction, message);
        body(Control::new(self.cancel, &report))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn a_slice_of_the_work_reports_into_its_place_in_the_whole() {
        let seen = RefCell::new(Vec::new());
        let token = CancellationToken::new();
        let report = |f: f32, m: &str| seen.borrow_mut().push((f, m.to_string()));
        let whole = Control::new(&token, &report);
        whole.within(0.5, 0.25, |part| part.progress(0.5, "half of the slice"));
        whole.remap(
            |f, m| (f / 2.0, format!("step 1 · {m}")),
            |part| part.progress(1.0, "done"),
        );
        assert_eq!(
            *seen.borrow(),
            [
                (0.625, "half of the slice".to_string()),
                (0.5, "step 1 · done".to_string())
            ]
        );
    }

    #[test]
    fn cancelling_is_visible_through_every_slice() {
        let token = CancellationToken::new();
        let whole = Control::quiet(&token);
        whole.within(0.0, 1.0, |part| {
            assert!(part.check().is_ok());
            token.cancel();
            assert!(part.check().is_err());
        });
    }
}
