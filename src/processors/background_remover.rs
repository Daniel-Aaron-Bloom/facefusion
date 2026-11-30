use super::{Ctx, Frame, Img, Mask, RemoverKind, Result, Rgba};
use crate::infer::{self, Input};
use crate::options::FileKey;

pub fn run(ctx: &Ctx, frame: &mut Frame) -> Result<()> {
    let s = ctx.s;
    let model = ctx.model(&s.background_remover.model)?;
    let kind: RemoverKind = model.kind()?;
    let size = model.size()?;
    let (mean, std) = (model.mean()?, model.standard_deviation()?);
    let unit = &model.id;
    let img = &frame.img;

    // prepare_temp_frame (RGB, normalised); corridor_key also gets a coarse green-screen matte channel
    let resized = img.resize(size.w, size.h);
    let mut data = resized.to_nchw(255.0, mean, std);
    let mut channels = 3;
    if kind == RemoverKind::CorridorKey {
        let coarse = Mask {
            w: img.w,
            h: img.h,
            data: img
                .data
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| {
                    let (r, g, b) = (p[0] / 255.0, p[1] / 255.0, p[2] / 255.0);
                    1.0 - ((g - r.max(b)) * 2.0).clamp(0.0, 1.0)
                })
                .collect(),
        };
        data.extend(coarse.resize(size.w, size.h).data);
        channels = 4;
    }
    let shape = vec![1, channels, size.h as i64, size.w as i64];
    let outputs = infer::run(
        ctx.engine,
        unit,
        FileKey::BackgroundRemover,
        vec![Input::new("input", shape, data)],
    )?;

    let mut new_img = img.clone();
    let raw_mask: Vec<f32>;
    let (mw, mh);
    if kind == RemoverKind::CorridorKey {
        let (m, f) = (&outputs[0], &outputs[1]);
        mh = m.shape[m.shape.len() - 2] as usize;
        mw = m.shape[m.shape.len() - 1] as usize;
        raw_mask = m.data.clone();
        let (fh, fw) = f.height_width()?;
        let fimg = Img::from_planar(&f.data, fw, fh, |v, _| {
            (v * 255.0).clamp(0.0, 255.0).trunc()
        });
        new_img = fimg.resize(img.w, img.h);
    } else {
        let o = &outputs[0];
        mh = o.shape[o.shape.len() - 2] as usize;
        mw = o.shape[o.shape.len() - 1] as usize;
        if kind == RemoverKind::U2netCloth {
            // [1, classes, H, W] → class id per pixel
            let classes = o.shape[1] as usize;
            let plane = mh * mw;
            raw_mask = (0..plane)
                .map(|i| infer::argmax_class(&o.data, classes, plane, i) as f32)
                .collect();
        } else {
            raw_mask = o.data.clone();
        }
    }
    // normalize_vision_mask: clip(0, 1), quantised to bytes, then resized to the frame
    let mut mask = Mask::new(mw, mh);
    mask.data = raw_mask
        .iter()
        .take(mw * mh)
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).trunc() / 255.0)
        .collect();
    let mask = mask.resize(img.w, img.h);

    let new_img = despill(&new_img, s.background_remover.despill_color);
    let new_img = fill(&new_img, &mask, s.background_remover.fill_color);

    // process_frame: keep the stricter of the new and existing masks
    let mut combined = mask;
    combined
        .data
        .iter_mut()
        .zip(&frame.mask.data)
        .for_each(|(a, b)| *a = a.min(*b));
    *frame = Frame {
        img: new_img,
        mask: combined,
    };
    Ok(())
}

fn fill(img: &Img, mask: &Mask, color: Rgba) -> Img {
    let mut out = img.clone();
    let (rgb, alpha) = (color.rgb_f32(), color.opacity());
    for (px, m) in out.data.as_chunks_mut::<3>().0.iter_mut().zip(&mask.data) {
        let k = (1.0 - m) * alpha;
        for (p, c) in px.iter_mut().zip(rgb) {
            *p = (*p * (1.0 - k) + c * k).trunc();
        }
    }
    out
}

fn despill(img: &Img, color: Rgba) -> Img {
    let alpha = color.opacity();
    let rgb = color.rgb_f32();
    let max = rgb.into_iter().fold(1.0f32, f32::max);
    let weight = rgb.map(|c| c / max);
    let mut out = img.clone();
    for px in out.data.as_chunks_mut::<3>().0.iter_mut() {
        let orig = *px;
        for ch in 0..3 {
            // numpy.roll(.., 1, 2) + numpy.roll(.., -1, 2): the other two channels
            let limit = orig[(ch + 2) % 3] + orig[(ch + 1) % 3];
            let limited = orig[ch].min(limit * 0.5);
            px[ch] = (orig[ch] + (limited - orig[ch]) * alpha * weight[ch]).trunc();
        }
    }
    out
}
