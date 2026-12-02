//! Thin wrapper turning "named f32 tensors in, f32 tensors out" into one call.

use crate::{
    engine::{Engine, SharedSession},
    options::FileKey,
    residency::is_out_of_memory,
    unit_id::UnitId,
};
use anyhow::{Context, Result, anyhow};
use ort::value::{DynValue, TensorElementType, TensorRef};

pub struct Input<'a> {
    pub name: &'a str,
    pub shape: Vec<i64>,
    pub data: Data,
}

/// The samples of one input. Almost every model takes `f32`; a few take `f64` (CodeFormer's `weight`).
pub enum Data {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl From<Vec<f32>> for Data {
    fn from(data: Vec<f32>) -> Self {
        Self::F32(data)
    }
}

impl From<Vec<f64>> for Data {
    fn from(data: Vec<f64>) -> Self {
        Self::F64(data)
    }
}

impl<'a> Input<'a> {
    pub fn new(name: &'a str, shape: Vec<i64>, data: impl Into<Data>) -> Self {
        Self {
            name,
            shape,
            data: data.into(),
        }
    }
}

pub struct Output {
    pub shape: Vec<i64>,
    pub data: Vec<f32>,
}

/// The first output of a model run (most models have exactly one).
pub fn first(outputs: Vec<Output>, unit: &UnitId) -> Result<Output> {
    outputs
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("{unit} returned no outputs"))
}

/// The index of the largest of `classes` values laid out as `[class][plane]` at position `i` (0 for no classes).
pub fn argmax_class(data: &[f32], classes: usize, plane: usize, i: usize) -> usize {
    (0..classes)
        .max_by(|&a, &b| data[a * plane + i].total_cmp(&data[b * plane + i]))
        .unwrap_or(0)
}

impl Output {
    /// The last two dimensions: height and width of an image-shaped output.
    pub fn height_width(&self) -> Result<(usize, usize)> {
        match self.shape[..] {
            [.., h, w] => Ok((usize::try_from(h)?, usize::try_from(w)?)),
            _ => Err(anyhow!(
                "expected an image-shaped output, the model returned shape {:?}",
                self.shape
            )),
        }
    }
}

/// The loaded model `key` of `unit` (loaded again first if it gave way to another model).
fn pool(engine: &Engine, unit: &UnitId, key: FileKey) -> Result<SharedSession> {
    engine.pool(unit, key)
}

/// Whether a loaded model declares an input called `name` (models in one family differ in what they accept).
pub fn has_input(engine: &Engine, unit: &UnitId, key: FileKey, name: &str) -> Result<bool> {
    Ok(pool(engine, unit, key)?.has_input(name))
}

/// Declared shape of one input (dynamic dimensions are negative).
pub fn input_shape(engine: &Engine, unit: &UnitId, key: FileKey, name: &str) -> Result<Vec<i64>> {
    let pool = pool(engine, unit, key)?;
    pool.input_shape(name)
        .map(<[i64]>::to_vec)
        .ok_or_else(|| anyhow!("{unit}/{key} has no tensor input {name}"))
}

/// Run a model whose outputs are float tensors (nearly all of them). A few models (ben_2) declare half precision
/// outputs, those are widened to `f32`.
pub fn run(
    engine: &Engine,
    unit: &UnitId,
    key: FileKey,
    inputs: Vec<Input>,
) -> Result<Vec<Output>> {
    execute(engine, unit, key, inputs, float_output)
}

fn float_output(value: &DynValue) -> ort::Result<Output> {
    if value.dtype().tensor_type() == Some(TensorElementType::Float16) {
        let (shape, data) = value.try_extract_tensor::<half::f16>()?;
        return Ok(Output {
            shape: shape.to_vec(),
            data: data.iter().map(|v| v.to_f32()).collect(),
        });
    }
    let (shape, data) = value.try_extract_tensor::<f32>()?;
    Ok(Output {
        shape: shape.to_vec(),
        data: data.to_vec(),
    })
}

/// Run a model whose outputs are integer tensors (class ids), one list of ids per output.
pub fn run_ids(
    engine: &Engine,
    unit: &UnitId,
    key: FileKey,
    inputs: Vec<Input>,
) -> Result<Vec<Vec<i64>>> {
    execute(engine, unit, key, inputs, |value| {
        Ok(value.try_extract_tensor::<i64>()?.1.to_vec())
    })
}

fn execute<T>(
    engine: &Engine,
    unit: &UnitId,
    key: FileKey,
    inputs: Vec<Input>,
    extract: impl Fn(&DynValue) -> ort::Result<T>,
) -> Result<Vec<T>> {
    let pool = pool(engine, unit, key)?;
    // The device can run out of memory because other models hold it. Dropping one of those that are not running and
    // trying again usually helps; what can be dropped is finite, so this ends.
    let mut dropped = 0;
    loop {
        match run_once(&pool, unit, key, &inputs, &extract) {
            Err(e) if is_out_of_memory(&format!("{e:#}")) && engine.free_memory_for(unit) => {
                dropped += 1;
                tracing::warn!(
                    "{unit}/{key}: out of video memory, dropped another model ({dropped}) and trying again"
                );
            }
            result => return result,
        }
    }
}

fn run_once<T>(
    pool: &SharedSession,
    unit: &UnitId,
    key: FileKey,
    inputs: &[Input],
    extract: &impl Fn(&DynValue) -> ort::Result<T>,
) -> Result<Vec<T>> {
    let mut session = pool.lock();
    let mut named: Vec<(&str, ort::session::SessionInputValue<'_>)> =
        Vec::with_capacity(inputs.len());
    for Input { name, shape, data } in inputs {
        let value: ort::session::SessionInputValue<'_> = match data {
            Data::F32(data) => TensorRef::from_array_view((shape.as_slice(), data.as_slice()))
                .with_context(|| format!("{unit}: bad input {name}"))?
                .into(),
            Data::F64(data) => TensorRef::from_array_view((shape.as_slice(), data.as_slice()))
                .with_context(|| format!("{unit}: bad input {name}"))?
                .into(),
        };
        named.push((name, value));
    }
    let outputs = session
        .run(named)
        .with_context(|| format!("{unit}/{key} inference failed"))?;
    outputs
        .iter()
        .map(|(_, value)| {
            extract(&value).with_context(|| format!("{unit}/{key}: unexpected output type"))
        })
        .collect()
}
