use super::{Ctx, Frame, Result};
use crate::{error::CancelExt, swapper::Swapper};
use anyhow::anyhow;

pub fn run(ctx: &Ctx, frame: &mut Frame) -> Result<()> {
    let source = ctx.source_face.ok_or_else(|| anyhow!("no source face"))?;
    let source_frame = ctx.source_frame.ok_or_else(|| anyhow!("no source image"))?;
    if ctx.faces.is_empty() {
        return Ok(());
    }
    let swapper = Swapper::new(ctx.engine, ctx.registry, ctx.s, source, source_frame)?;
    for face in ctx.faces_for(&frame.img) {
        swapper.swap(&mut frame.img, &face)?;
        ctx.cancel.check()?;
    }
    Ok(())
}
