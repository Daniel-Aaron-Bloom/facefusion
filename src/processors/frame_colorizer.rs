use super::{
    ColorizerKind, Ctx, Frame, Image, Img, Result, blend, lab_to_rgb, lab8_to_rgb, rgb_to_lab,
    rgb_to_lab8,
};
use crate::infer::{self, Input};
use crate::options::FileKey;

pub fn run(ctx: &Ctx, frame: &mut Frame) -> Result<()> {
    let s = ctx.s;
    let model = ctx.model(&s.frame_colorizer.model)?;
    let kind: ColorizerKind = model.kind()?;
    let unit = &model.id;
    let size = s.frame_colorizer.size;
    let img = &frame.img;

    // prepare_temp_frame: grey → RGB, ddcolor additionally rebuilds from the L channel only
    let mut gray = Img::new(img.w, img.h);
    for (dst, px) in gray
        .data
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(img.data.as_chunks::<3>().0.iter())
    {
        // cv2 BGR2GRAY on the (BGR) frame; our px is RGB
        let g = (0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2]).round();
        dst.fill(g);
    }
    let input_frame = if kind == ColorizerKind::Ddcolor {
        let mut l_only = gray.clone();
        for px in l_only.data.as_chunks_mut::<3>().0.iter_mut() {
            let lab = rgb_to_lab(px[0] / 255.0, px[1] / 255.0, px[2] / 255.0);
            let rgb = lab_to_rgb(lab[0], 0.0, 0.0);
            px.copy_from_slice(&[rgb[0], rgb[1], rgb[2]]); // stays in 0..1 for the model
        }
        l_only
    } else {
        gray.clone()
    };
    let resized = input_frame.resize(size.w, size.h);
    let data = resized.to_nchw(1.0, [0.0; 3], [1.0; 3]);
    let out = infer::run(
        ctx.engine,
        unit,
        FileKey::FrameColorizer,
        vec![Input::new(
            "input",
            vec![1, 3, size.h as i64, size.w as i64],
            data,
        )],
    )?;
    let o = &out[0];
    let (oh, ow) = o.height_width()?;

    let merged = if kind == ColorizerKind::Ddcolor {
        // L from the source frame, a/b (two channels) from the model → Lab → RGB
        let ab = Image::<2>::from_planar(&o.data, ow, oh, |v, _| v).resize(img.w, img.h);
        let mut out = Img::new(img.w, img.h);
        for ((dst, px), ab) in out
            .data
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(img.data.as_chunks::<3>().0)
            .zip(ab.data.as_chunks::<2>().0)
        {
            let l = rgb_to_lab(px[0] / 255.0, px[1] / 255.0, px[2] / 255.0)[0];
            let rgb = lab_to_rgb(l, ab[0], ab[1]);
            for (o, v) in dst.iter_mut().zip(rgb) {
                *o = (v * 255.0).round();
            }
        }
        out
    } else {
        // deoldify: the original's blue channel plays "L", the model's Lab a/b give the colour
        let color = Img::from_planar(&o.data, ow, oh, |v, _| v).resize(img.w, img.h);
        let mut out = Img::new(img.w, img.h);
        for ((dst, px), model) in out
            .data
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(img.data.as_chunks::<3>().0)
            .zip(color.data.as_chunks::<3>().0)
        {
            let blue = px[2];
            let model_rgb = model.map(|v| v.trunc().clamp(0.0, 255.0));
            // OpenCV treats these bytes as BGR when taking Lab, so feed it the channel-swapped triple
            let lab = rgb_to_lab8([model_rgb[2], model_rgb[1], model_rgb[0]]);
            let rgb = lab8_to_rgb([blue, lab[1], lab[2]]);
            *dst = [rgb[2], rgb[1], rgb[0]];
        }
        out
    };
    frame.img = blend(img, &merged, s.frame_colorizer.blend.fraction());
    Ok(())
}
