//! Face swapper processor.

use crate::{
    engine::Engine,
    faces::{BBox, Face, warp_face_by_landmark_5, with_unit_length},
    imgops::{Affine, Border, Img, Mask},
    infer::{self, Input},
    masks,
    model_name::{Family, Model, family},
    onnx_init::Tensor,
    options::{FileKey, Margin, MaskType, Size, SwapperKind, Template},
    registry::Registry,
    settings::{FaceSwapperSettings, MaskSettings, Settings},
    unit_id::UnitId,
};
use anyhow::{Result, anyhow};
use std::path::PathBuf;

pub struct ModelOptions {
    pub kind: SwapperKind,
    pub template: Template,
    pub size: Size,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// inswapper only: the model file whose last initializer is the 512×512 matrix that projects an arcface
    /// embedding into the swapper's identity space. Read on first use, so the model need not be downloaded yet.
    pub initializer_path: Option<PathBuf>,
}

impl SwapperKind {
    /// Whether the target embedding is normalised before it is blended with the source one.
    const fn normalizes_target_embedding(self) -> bool {
        matches!(
            self,
            Self::Alphaface | Self::Hififace | Self::Hyperswap | Self::Inswapper | Self::Simswap
        )
    }

    /// Whether the output was normalised like the input and must be mapped back to 0..1.
    const fn undoes_normalization(self) -> bool {
        matches!(
            self,
            Self::Ghost | Self::Hififace | Self::Hyperswap | Self::Uniface
        )
    }

    /// The models that take a picture of the source face instead of an embedding: its template and size.
    const fn source_crop(self) -> Option<(Template, usize)> {
        match self {
            Self::Blendswap => Some((Template::Arcface112V2, 112)),
            Self::Uniface => Some((Template::Ffhq512, 256)),
            _ => None,
        }
    }
}

impl ModelOptions {
    pub fn load(registry: &Registry, model: &Model<family::FaceSwapper>) -> Result<Self> {
        let unit = registry.model(family::FaceSwapper::MODULE, model)?;
        let kind: SwapperKind = unit.kind()?;
        let initializer_path = match kind {
            SwapperKind::Inswapper => unit
                .files
                .iter()
                .find(|f| f.key == FileKey::FaceSwapper)
                .map(|f| registry.models_dir.join(&f.source_path)),
            _ => None,
        };
        Ok(Self {
            kind,
            initializer_path,
            template: unit.template()?,
            size: unit.size()?,
            mean: unit.mean()?,
            std: unit.standard_deviation()?,
        })
    }
}

fn convert_embedding(
    engine: &Engine,
    unit: &UnitId,
    embedding: &[f32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let out = infer::run(
        engine,
        unit,
        FileKey::EmbeddingConverter,
        vec![Input::new("input", vec![1, 512], embedding.to_vec())],
    )?;
    Ok(with_unit_length(infer::first(out, unit)?.data))
}

/// `numpy.dot(embedding, matrix) / numpy.linalg.norm(embedding)`
fn project_embedding(matrix: &Tensor, embedding: &[f32]) -> Vec<f32> {
    let cols = matrix.dims[1];
    let norm = embedding.iter().map(|v| v * v).sum::<f32>().sqrt();
    let mut out = vec![0f32; cols];
    for (row, e) in matrix.data.chunks_exact(cols).zip(embedding) {
        for (o, m) in out.iter_mut().zip(row) {
            *o += e * m;
        }
    }
    for v in &mut out {
        *v /= norm;
    }
    out
}

/// The source face as the swapper model wants to be told about it.
enum Identity {
    /// An embedding in the model's own space, not yet blended with the target's.
    Embedding(Vec<f32>),
    /// A picture of the face: the models that do not use embeddings.
    Picture { size: usize, data: Vec<f32> },
}

/// A face swap set up for one frame: the model, and the source identity prepared once for every face (and every pixel
/// boost tile) that is swapped in it.
pub struct Swapper<'a> {
    engine: &'a Engine,
    settings: &'a FaceSwapperSettings,
    mask: &'a MaskSettings,
    opts: ModelOptions,
    unit: UnitId,
    identity: Identity,
}

impl<'a> Swapper<'a> {
    pub fn new(
        engine: &'a Engine,
        registry: &Registry,
        s: &'a Settings,
        source: &Face,
        source_frame: &Img,
    ) -> Result<Self> {
        let opts = ModelOptions::load(registry, &s.face_swapper.model)?;
        let unit = s.face_swapper.model.unit_id();
        let identity = match opts.kind.source_crop() {
            Some((template, size)) => {
                let (crop, _) = warp_face_by_landmark_5(
                    source_frame,
                    &source.lm5_68,
                    template,
                    Size::square(size),
                );
                Identity::Picture {
                    size,
                    data: crop.to_nchw(255.0, [0.0; 3], [1.0; 3]),
                }
            }
            None => Identity::Embedding(source_embedding(engine, &opts, &unit, source)?),
        };
        Ok(Self {
            engine,
            settings: &s.face_swapper,
            mask: &s.mask,
            opts,
            unit,
            identity,
        })
    }

    /// The model's input for the source: its shape and samples.
    fn source_input(&self, target: &Face) -> (Vec<i64>, Vec<f32>) {
        match &self.identity {
            Identity::Picture { size, data } => {
                (vec![1, 3, *size as i64, *size as i64], data.clone())
            }
            Identity::Embedding(source) => {
                let blended = balance(self.opts.kind, self.settings.weight.get(), source, target);
                (vec![1, blended.len() as i64], blended)
            }
        }
    }

    fn forward(&self, source: &(Vec<i64>, Vec<f32>), tile: &Img) -> Result<Img> {
        let opts = &self.opts;
        let source_input = Input::new("source", source.0.clone(), source.1.clone());
        let target_input = Input::new(
            "target",
            vec![1, 3, tile.h as i64, tile.w as i64],
            tile.to_nchw(255.0, opts.mean, opts.std),
        );
        let out = infer::run(
            self.engine,
            &self.unit,
            FileKey::FaceSwapper,
            vec![source_input, target_input],
        )?;

        // CHW -> HWC, undo normalisation for the models that were trained with it, back to 0..255
        let undo = opts.kind.undoes_normalization();
        Ok(Img::from_planar(&out[0].data, tile.w, tile.h, |v, ch| {
            let v = if undo {
                v * opts.std[ch] + opts.mean[ch]
            } else {
                v
            };
            v.clamp(0.0, 1.0) * 255.0
        }))
    }

    /// Swap `target`'s face for the source face, in `frame`, leaving the faces in the `neighbours` boxes alone.
    pub fn swap(&self, frame: &mut Img, target: &Face, neighbours: &[BBox]) -> Result<()> {
        let (engine, mask, opts) = (self.engine, self.mask, &self.opts);
        let total = (self.settings.pixel_boost.w / opts.size.w).max(1);
        let boost = Size::new(opts.size.w * total, opts.size.h * total);
        let (crop, affine) = warp_face_by_landmark_5(frame, &target.lm5_68, opts.template, boost);
        let mut masks_list = Vec::new();

        if mask.has(MaskType::Box) {
            masks_list.push(masks::box_mask(
                crop.w,
                crop.h,
                mask.blur.get(),
                mask.padding,
            ));
        }
        if mask.has(MaskType::Occlusion) {
            masks_list.push(masks::occlusion_mask(engine, &crop, mask)?);
        }

        let source = self.source_input(target);
        let tiles = implode(&crop, total, opts.size)
            .iter()
            .map(|tile| self.forward(&source, tile))
            .collect::<Result<Vec<_>>>()?;
        let swapped = explode(&tiles, total, opts.size);

        if mask.has(MaskType::Area) {
            let lm = affine.map_points(&target.lm68);
            masks_list.push(masks::area_mask(swapped.w, swapped.h, &lm, &mask.areas));
        }
        if mask.has(MaskType::Region) {
            masks_list.push(masks::region_mask(engine, &swapped, mask)?);
        }
        if masks_list.is_empty() {
            masks_list.push(masks::box_mask(
                swapped.w,
                swapped.h,
                0.0,
                Margin::default(),
            ));
        }
        masks_list.push(masks::own_part(
            swapped.w,
            swapped.h,
            &affine.inverse(),
            &target.bbox,
            neighbours,
        ));
        paste_back(frame, &swapped, &masks::min_masks(&masks_list), &affine);
        Ok(())
    }
}

fn source_embedding(
    engine: &Engine,
    opts: &ModelOptions,
    unit: &UnitId,
    source: &Face,
) -> Result<Vec<f32>> {
    Ok(match opts.kind {
        SwapperKind::Alphaface => source.embedding.to_vec(),
        SwapperKind::Ghost => convert_embedding(engine, unit, &source.embedding)?.0,
        SwapperKind::Hyperswap => source.embedding_norm.to_vec(),
        SwapperKind::Inswapper => {
            let path = opts
                .initializer_path
                .as_ref()
                .ok_or_else(|| anyhow!("inswapper model file is unknown"))?;
            let matrix = engine.last_initializer(path)?;
            if matrix.dims != [512, 512] {
                return Err(anyhow!(
                    "{}: expected a 512x512 initializer matrix, found {:?}",
                    path.display(),
                    matrix.dims
                ));
            }
            project_embedding(&matrix, &source.embedding)
        }
        SwapperKind::Hififace | SwapperKind::Simswap => {
            convert_embedding(engine, unit, &source.embedding)?.1
        }
        // these take a picture of the source, not an embedding
        SwapperKind::Blendswap | SwapperKind::Uniface => {
            return Err(anyhow!(
                "{:?} takes a picture of the source, not an embedding",
                opts.kind
            ));
        }
    })
}

/// The source embedding moved toward the target's by the swap weight.
fn balance(kind: SwapperKind, weight: f32, source: &[f32], target: &Face) -> Vec<f32> {
    // numpy.interp(weight, [0, 1], [0.35, -0.35])
    let w = 0.35 + (-0.35 - 0.35) * weight.clamp(0.0, 1.0);
    let mut t = target.embedding.to_vec();
    if kind.normalizes_target_embedding() {
        let n = t.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut t {
            *v /= n;
        }
    }
    source
        .iter()
        .zip(&t)
        .map(|(a, b)| a * (1.0 - w) + b * w)
        .collect()
}

/// Pixel boost: split a crop into `total × total` interleaved tiles of `size`, tile `(a, b)` holding every
/// `total`-th pixel starting at row `a`, column `b`.
fn implode(crop: &Img, total: usize, size: Size) -> Vec<Img> {
    let mut tiles = Vec::with_capacity(total * total);
    for a in 0..total {
        for b in 0..total {
            let mut tile = Img::new(size.w, size.h);
            for (dst, src) in tile.rows_mut().zip(crop.rows().skip(a).step_by(total)) {
                dst.iter_mut()
                    .zip(src.iter().skip(b).step_by(total))
                    .for_each(|(d, s)| *d = *s);
            }
            tiles.push(tile);
        }
    }
    tiles
}

/// The inverse of [`implode`].
fn explode(tiles: &[Img], total: usize, size: Size) -> Img {
    let mut crop = Img::new(size.w * total, size.h * total);
    for (index, tile) in tiles.iter().enumerate() {
        let (a, b) = (index / total, index % total);
        for (dst, src) in crop.rows_mut().skip(a).step_by(total).zip(tile.rows()) {
            dst.iter_mut()
                .skip(b)
                .step_by(total)
                .zip(src)
                .for_each(|(d, s)| *d = *s);
        }
    }
    crop
}

/// Blend `crop` (warped back by the inverse of `affine`) into `frame` where `mask` says so.
pub fn paste_back(frame: &mut Img, crop: &Img, mask: &Mask, affine: &Affine) {
    let inv = affine.inverse();
    let corners = inv.map_points(&[
        [0.0, 0.0],
        [crop.w as f64, 0.0],
        [crop.w as f64, crop.h as f64],
        [0.0, crop.h as f64],
    ]);
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for c in &corners {
        min_x = min_x.min(c[0]);
        max_x = max_x.max(c[0]);
        min_y = min_y.min(c[1]);
        max_y = max_y.max(c[1]);
    }
    let x1 = (min_x.floor().max(0.0) as usize).min(frame.w);
    let y1 = (min_y.floor().max(0.0) as usize).min(frame.h);
    let x2 = (max_x.ceil().max(0.0) as usize).min(frame.w);
    let y2 = (max_y.ceil().max(0.0) as usize).min(frame.h);
    let (pw, ph) = (x2.saturating_sub(x1), y2.saturating_sub(y1));
    if pw == 0 || ph == 0 {
        return;
    }
    let paste = inv.then_translate(-(x1 as f64), -(y1 as f64));
    let inv_mask = mask.warp_affine(&paste, pw, ph, Border::Constant);
    let inv_crop = crop.warp_affine(&paste, pw, ph, Border::Replicate);
    let rows = frame
        .rows_mut()
        .skip(y1)
        .zip(inv_mask.rows().zip(inv_crop.rows()));
    for (row, (alphas, colors)) in rows {
        for ((pixel, [alpha]), color) in row[x1..x1 + pw].iter_mut().zip(alphas).zip(colors) {
            let a = alpha.clamp(0.0, 1.0);
            for (p, c) in pixel.iter_mut().zip(color) {
                *p = (*p * (1.0 - a) + c * a).trunc();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture whose every pixel says where it is.
    fn numbered(w: usize, h: usize) -> Img {
        let mut img = Img::new(w, h);
        for (i, px) in img.pixels_mut().iter_mut().enumerate() {
            *px = [i as f32, 0.0, 0.0];
        }
        img
    }

    #[test]
    fn pixel_boost_tiles_put_back_what_was_taken_apart() {
        let crop = numbered(12, 8);
        let tiles = implode(&crop, 2, Size::new(6, 4));
        assert_eq!(tiles.len(), 4);
        // tile (a, b) holds the pixels at rows a, a + 2, ... and columns b, b + 2, ...
        assert_eq!(tiles[1].pixels()[0], crop.row(0)[1]);
        assert_eq!(tiles[2].pixels()[0], crop.row(1)[0]);
        assert_eq!(explode(&tiles, 2, Size::new(6, 4)).data, crop.data);
    }

    #[test]
    fn pasting_back_changes_only_what_the_mask_lets_through() {
        let mut frame = Img::new(8, 8);
        frame.data.fill(100.0);
        let mut crop = Img::new(8, 8);
        crop.data.fill(200.0);
        let mut mask = Mask::new(8, 8);
        mask.data.fill(1.0);
        let identity = Affine::from_rows([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);

        let mut pasted = frame.clone();
        paste_back(&mut pasted, &crop, &mask, &identity);
        assert!(pasted.data.iter().all(|v| *v == 200.0));

        mask.data.fill(0.0);
        let mut untouched = frame.clone();
        paste_back(&mut untouched, &crop, &mask, &identity);
        assert_eq!(untouched.data, frame.data);

        // a crop whose place lies outside the frame leaves it alone
        let far = Affine::from_rows([1.0, 0.0, -100.0, 0.0, 1.0, -100.0]);
        mask.data.fill(1.0);
        let mut outside = frame.clone();
        paste_back(&mut outside, &crop, &mask, &far);
        assert_eq!(outside.data, frame.data);
    }
}
