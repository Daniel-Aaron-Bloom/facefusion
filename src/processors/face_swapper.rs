use super::{Ctx, Frame, Result};
use crate::{error::CancelExt, swapper::Swapper};
use anyhow::anyhow;

pub fn run(ctx: &Ctx, frame: &mut Frame) -> Result<()> {
    let identities = &ctx.source.identities;
    if identities.is_empty() {
        return Err(anyhow!("no source face"));
    }
    // a source face is set up the first time a face takes it, and kept for the faces after it
    let mut swappers: Vec<Option<Swapper>> = identities.iter().map(|_| None).collect();
    for (face, taken) in ctx.swap_faces_for(&frame.img).iter().zip(ctx.cast) {
        let Some(index) = *taken else { continue };
        let swapper = match &mut swappers[index] {
            Some(swapper) => swapper,
            slot @ None => {
                let identity = &identities[index];
                slot.insert(Swapper::new(
                    ctx.engine,
                    ctx.registry,
                    ctx.s,
                    &identity.face,
                    &identity.frame,
                )?)
            }
        };
        let neighbours = ctx.neighbours(face, &frame.img);
        swapper.swap(&mut frame.img, face, &neighbours)?;
        ctx.cancel.check()?;
    }
    Ok(())
}
