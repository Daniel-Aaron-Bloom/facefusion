use super::{Ctx, DebuggerItem, Face, Frame, MaskType, Result, Size, Template, masks};
use crate::{
    draw,
    faces::warp_face_by_landmark_5,
    imgops::{Border, Img},
};

const RED: draw::Color = [255.0, 0.0, 0.0];
const LIGHT_RED: draw::Color = [255.0, 100.0, 100.0];
const GREEN: draw::Color = [0.0, 255.0, 0.0];
const CYAN: draw::Color = [0.0, 255.0, 255.0];

pub fn run(ctx: &Ctx, frame: &mut Frame) -> Result<()> {
    for face in ctx.faces_for(&frame.img) {
        debug_face(ctx, &face, &mut frame.img)?;
    }
    Ok(())
}

fn scale_for(img: &Img) -> i64 {
    ((img.h as f64 / 270.0).round() as i64).clamp(1, 10)
}

fn points(img: &mut Img, pts: &[[f64; 2]], color: draw::Color) {
    let r = scale_for(img);
    for p in pts {
        draw::disc(img, p[0] as i64, p[1] as i64, r, color);
    }
}

fn debug_face(ctx: &Ctx, face: &Face, img: &mut Img) -> Result<()> {
    let items = &ctx.s.face_debugger.items;
    let has = |i: DebuggerItem| items.contains(&i);
    let scale = scale_for(img);

    if has(DebuggerItem::BoundingBox) {
        let b = [face.bbox.x1, face.bbox.y1, face.bbox.x2, face.bbox.y2].map(|v| v as i64);
        draw::rect(img, (b[0], b[1]), (b[2], b[3]), scale, RED);
        // angle is always 0 on the single-angle path: mark the top edge
        draw::line(img, (b[0], b[1]), (b[2], b[1]), scale + 1, LIGHT_RED);
    }
    if has(DebuggerItem::FaceMask) {
        draw_mask(ctx, face, img)?;
    }
    if has(DebuggerItem::FaceLandmark5) {
        points(img, &face.lm5, RED);
    }
    if has(DebuggerItem::FaceLandmark5To68) {
        points(
            img,
            &face.lm5_68,
            if face.lm5 == face.lm5_68 { CYAN } else { GREEN },
        );
    }
    if has(DebuggerItem::FaceLandmark68) {
        points(img, &face.lm68, GREEN);
    }
    if has(DebuggerItem::FaceLandmark68To5) {
        // 68/5 is not kept on the Face, so show the 68 set in the "estimated" colour
        points(img, &face.lm68, CYAN);
    }
    Ok(())
}

fn draw_mask(ctx: &Ctx, face: &Face, img: &mut Img) -> Result<()> {
    let s = ctx.s;
    let has = |t: MaskType| s.mask.has(t);
    let (crop, affine) =
        warp_face_by_landmark_5(img, &face.lm5_68, Template::Arcface128, Size::square(512));
    let mut list = Vec::new();
    if has(MaskType::Box) {
        list.push(masks::box_mask(crop.w, crop.h, 0.0, s.mask.padding));
    }
    if has(MaskType::Occlusion) {
        list.push(masks::occlusion_mask(ctx.engine, &crop, &s.mask)?);
    }
    if has(MaskType::Area) {
        let lm = affine.map_points(&face.lm68);
        list.push(masks::area_mask(crop.w, crop.h, &lm, &s.mask.areas));
    }
    if has(MaskType::Region) {
        list.push(masks::region_mask(ctx.engine, &crop, &s.mask)?);
    }
    if list.is_empty() {
        return Ok(());
    }
    let mask = masks::min_masks(&list);
    let back = mask.warp_affine(&affine.inverse(), img.w, img.h, Border::Constant);
    let mut binary = back;
    binary
        .data
        .iter_mut()
        .for_each(|v| *v = if *v * 255.0 > 100.0 { 1.0 } else { 0.0 });
    let color = if face.lm5 == face.lm5_68 { CYAN } else { GREEN };
    let thickness = scale_for(img);
    draw::contour(img, &binary, thickness, color);
    Ok(())
}
