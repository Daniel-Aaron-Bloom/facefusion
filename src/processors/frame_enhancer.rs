use super::{Ctx, Frame, Img, Result, blend};
use crate::infer::{self, Input};
use crate::options::FileKey;

pub fn run(ctx: &Ctx, frame: &mut Frame) -> Result<()> {
    let s = ctx.s;
    let model = ctx.model(&s.frame_enhancer.model)?;
    let unit = &model.id;
    let size = model.tile()?;
    let scale = model.scale()?;
    let img = &frame.img;

    // create_tile_frames: zero-pad, then overlapping tiles of `size[0]`, stepping by tile_width
    let tile_width = size[0] - 2 * size[2];
    let pad_top = size[1] + size[2];
    let pad_bottom = pad_top + tile_width - (img.h + 2 * size[1]) % tile_width;
    let pad_right = pad_top + tile_width - (img.w + 2 * size[1]) % tile_width;
    let (pad_w, pad_h) = (img.w + pad_top + pad_right, img.h + pad_top + pad_bottom);
    let mut padded = Img::new(pad_w, pad_h);
    padded.paste(img, pad_top, pad_top);
    let rows: Vec<usize> = (size[2]..pad_h - size[2]).step_by(tile_width).collect();
    let cols: Vec<usize> = (size[2]..pad_w - size[2]).step_by(tile_width).collect();

    let out_tile = size[0] * scale;
    let margin = size[2] * scale;
    let inner = out_tile - 2 * margin;
    let (merge_w, merge_h) = (pad_w * scale, pad_h * scale);
    let mut merged = Img::new(merge_w, merge_h);

    for (ri, &row) in rows.iter().enumerate() {
        for (ci, &col) in cols.iter().enumerate() {
            let (top, left) = (row - size[2], col - size[2]);
            let tile = padded.crop(left, top, size[0], size[0]);
            let data = tile.to_nchw(255.0, [0.0; 3], [1.0; 3]);
            let out = infer::run(
                ctx.engine,
                unit,
                FileKey::FrameEnhancer,
                vec![Input::new(
                    "input",
                    vec![1, 3, size[0] as i64, size[0] as i64],
                    data,
                )],
            )?;
            let o = &out[0];
            let (oh, ow) = (o.shape[2] as usize, o.shape[3] as usize);
            // normalize_tile_frame (×255, clip, truncate), then drop the overlap margin and place it
            let tile = Img::from_planar(&o.data, ow, oh, |v, _| {
                (v * 255.0).clamp(0.0, 255.0).trunc()
            });
            let (dx, dy) = (ci * inner, ri * inner);
            let (width, height) = (
                inner.min(merge_w.saturating_sub(dx)),
                inner.min(merge_h.saturating_sub(dy)),
            );
            for (dst, src) in merged
                .rows_mut()
                .skip(dy)
                .zip(tile.rows().skip(margin))
                .take(height)
            {
                dst[dx..dx + width].copy_from_slice(&src[margin..margin + width]);
            }
        }
    }

    // crop away the padding
    let (out_w, out_h) = (img.w * scale, img.h * scale);
    let off = size[1] * scale;
    let enhanced = merged.crop(off, off, out_w, out_h);

    let base = img.resize(out_w, out_h);
    *frame = Frame {
        img: blend(&base, &enhanced, s.frame_enhancer.blend.fraction()),
        mask: frame.mask.resize(out_w, out_h),
    };
    Ok(())
}
