//! Reads one initializer (a weight tensor) out of an `.onnx` file without an ONNX or protobuf dependency.
//!
//! The inswapper graph carries its identity projection matrix (512×512) as the *last* initializer
//! (`onnx.load(path).graph.initializer[-1]`).
//! The file is parsed by seeking over every field we do not need, so a 550 MB model is never loaded into memory.

use anyhow::{Context, Result, bail};
use std::{
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::Path,
};

/// A dense float tensor (row-major).
#[derive(Debug, PartialEq)]
pub struct Tensor {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

fn varint<R: Read>(r: &mut R) -> Result<u64> {
    let (mut value, mut shift) = (0u64, 0);
    loop {
        let mut b = [0u8];
        r.read_exact(&mut b)?;
        value |= u64::from(b[0] & 0x7f) << shift;
        if b[0] & 0x80 == 0 {
            return Ok(value);
        }
        shift += 7;
        if shift > 63 {
            bail!("malformed varint");
        }
    }
}

/// One field of a protobuf message, as far as this reader needs to know it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Field {
    /// A number.
    Varint { number: u64, value: u64 },
    /// A byte string or a nested message, which sits at `offset..offset + len` of the file.
    Bytes { number: u64, offset: u64, len: u64 },
    /// A fixed-width number (32 or 64 bits). Nothing here reads one, so only its place is kept.
    Fixed { number: u64 },
}

/// Every top-level field of the message occupying `[start, end)`.
fn fields<R: Read + Seek>(r: &mut R, start: u64, end: u64) -> Result<Vec<Field>> {
    let mut out = Vec::new();
    r.seek(SeekFrom::Start(start))?;
    let mut pos = start;
    while pos < end {
        let tag = varint(r)?;
        let number = tag >> 3;
        match tag & 7 {
            0 => out.push(Field::Varint {
                number,
                value: varint(r)?,
            }),
            1 => {
                r.seek_relative(8)?;
                out.push(Field::Fixed { number });
            }
            2 => {
                let len = varint(r)?;
                let offset = r.stream_position()?;
                if offset + len > end {
                    bail!("field {number} runs past the end of its message");
                }
                out.push(Field::Bytes {
                    number,
                    offset,
                    len,
                });
                r.seek(SeekFrom::Start(offset + len))?;
            }
            5 => {
                r.seek_relative(4)?;
                out.push(Field::Fixed { number });
            }
            other => bail!("unsupported protobuf wire type {other}"),
        }
        pos = r.stream_position()?;
    }
    Ok(out)
}

fn read_bytes<R: Read + Seek>(r: &mut R, offset: u64, len: u64) -> Result<Vec<u8>> {
    r.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

fn packed_varints(bytes: &[u8]) -> Result<Vec<u64>> {
    let mut cursor = std::io::Cursor::new(bytes);
    let mut out = Vec::new();
    while (cursor.position() as usize) < bytes.len() {
        out.push(varint(&mut cursor)?);
    }
    Ok(out)
}

fn half_to_f32(h: u16) -> f32 {
    let sign = u32::from((h >> 15) & 1);
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x3ff);
    let bits = match (exp, frac) {
        (0, 0) => sign << 31,
        (0, f) => {
            // subnormal half: renormalise
            let shift = f.leading_zeros() - 21;
            let f = (f << shift) & 0x3ff;
            (sign << 31) | ((113 - shift) << 23) | (f << 13)
        }
        (0x1f, f) => (sign << 31) | (0xff << 23) | (f << 13),
        (e, f) => (sign << 31) | ((e + 112) << 23) | (f << 13),
    };
    f32::from_bits(bits)
}

fn decode_tensor<R: Read + Seek>(r: &mut R, start: u64, len: u64) -> Result<Tensor> {
    const FLOAT: u64 = 1;
    const FLOAT16: u64 = 10;
    const DOUBLE: u64 = 11;

    let mut dims = Vec::new();
    let mut data_type = 0;
    let (mut raw, mut float_data, mut int32_data, mut double_data) = (None, None, None, None);
    for field in fields(r, start, start + len)? {
        match field {
            Field::Varint { number: 1, value } => dims.push(value as usize),
            Field::Bytes {
                number: 1,
                offset,
                len,
            } => dims.extend(
                packed_varints(&read_bytes(r, offset, len)?)?
                    .into_iter()
                    .map(|d| d as usize),
            ),
            Field::Varint { number: 2, value } => data_type = value,
            Field::Bytes {
                number: 4,
                offset,
                len,
            } => float_data = Some(read_bytes(r, offset, len)?),
            Field::Bytes {
                number: 5,
                offset,
                len,
            } => int32_data = Some(read_bytes(r, offset, len)?),
            Field::Bytes {
                number: 9,
                offset,
                len,
            } => raw = Some(read_bytes(r, offset, len)?),
            Field::Bytes {
                number: 10,
                offset,
                len,
            } => double_data = Some(read_bytes(r, offset, len)?),
            Field::Varint { number: 14, value } if value != 0 => {
                bail!("initializer is stored in an external file")
            }
            _ => {}
        }
    }

    let count: usize = dims.iter().product();
    let data: Vec<f32> = match (data_type, raw, float_data, int32_data, double_data) {
        (FLOAT, Some(raw), ..) => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        (FLOAT, None, Some(packed), ..) => packed
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        (FLOAT16, Some(raw), ..) => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        // half floats may also be stored one per int32 (low 16 bits)
        (FLOAT16, None, _, Some(packed), _) => packed_varints(&packed)?
            .into_iter()
            .map(|v| half_to_f32(v as u16))
            .collect(),
        (DOUBLE, Some(raw), ..) => raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c) as f32)
            .collect(),
        (DOUBLE, None, _, _, Some(packed)) => packed
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c) as f32)
            .collect(),
        (other, ..) => bail!("unsupported initializer data type {other}"),
    };
    if data.len() != count {
        bail!(
            "initializer has {} values but dims {dims:?} need {count}",
            data.len()
        );
    }
    Ok(Tensor { dims, data })
}

/// `model.graph.initializer[-1]` as float32.
pub fn last_initializer(path: &Path) -> Result<Tensor> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let total = file.metadata()?.len();
    let mut r = BufReader::new(file);

    // ModelProto.graph = 7, GraphProto.initializer = 5
    let Some(Field::Bytes {
        offset: graph_start,
        len: graph_len,
        ..
    }) = fields(&mut r, 0, total)?
        .into_iter()
        .find(|f| matches!(f, Field::Bytes { number: 7, .. }))
    else {
        bail!("{} has no graph", path.display())
    };
    let Some(Field::Bytes { offset, len, .. }) =
        fields(&mut r, graph_start, graph_start + graph_len)?
            .into_iter()
            .rfind(|f| matches!(f, Field::Bytes { number: 5, .. }))
    else {
        bail!("{} has no initializers", path.display())
    };
    decode_tensor(&mut r, offset, len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn put_varint(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push((v & 0x7f) as u8 | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }

    fn put_len(out: &mut Vec<u8>, field: u64, payload: &[u8]) {
        put_varint(out, field << 3 | 2);
        put_varint(out, payload.len() as u64);
        out.extend_from_slice(payload);
    }

    fn tensor(dims: &[u64], data_type: u64, raw: &[u8]) -> Vec<u8> {
        let mut t = Vec::new();
        for d in dims {
            put_varint(&mut t, 1 << 3);
            put_varint(&mut t, *d);
        }
        put_varint(&mut t, 2 << 3);
        put_varint(&mut t, data_type);
        put_len(&mut t, 9, raw);
        t
    }

    fn model(tensors: &[Vec<u8>]) -> Vec<u8> {
        let mut graph = Vec::new();
        put_len(&mut graph, 1, b"a node we skip");
        for t in tensors {
            put_len(&mut graph, 5, t);
            put_len(&mut graph, 11, b"input");
        }
        let mut m = Vec::new();
        put_varint(&mut m, 1 << 3);
        put_varint(&mut m, 8); // ir_version
        put_len(&mut m, 7, &graph);
        m
    }

    #[test]
    fn half_conversion() {
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0xc000), -2.0);
        assert_eq!(half_to_f32(0x0000), 0.0);
        assert_eq!(half_to_f32(0x3555), 0.333_251_95);
        assert_eq!(half_to_f32(0x0001), 2f32.powi(-24)); // smallest subnormal
        assert_eq!(half_to_f32(0x7c00), f32::INFINITY);
    }

    #[test]
    fn picks_the_last_initializer_float32_and_float16() {
        let first = tensor(&[1], 1, &9.0f32.to_le_bytes());
        let raw: Vec<u8> = [1.5f32, -2.0, 0.25, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let last32 = tensor(&[2, 2], 1, &raw);
        let half: Vec<u8> = [0x3e00u16, 0xc000, 0x3400, 0x4400]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let last16 = tensor(&[2, 2], 10, &half);

        let dir = tempfile::tempdir().unwrap();
        for (name, tensors, expect) in [
            (
                "a.onnx",
                vec![first.clone(), last32],
                [1.5, -2.0, 0.25, 4.0],
            ),
            ("b.onnx", vec![first, last16], [1.5, -2.0, 0.25, 4.0]),
        ] {
            let path = dir.path().join(name);
            std::fs::File::create(&path)
                .unwrap()
                .write_all(&model(&tensors))
                .unwrap();
            let t = last_initializer(&path).unwrap();
            assert_eq!(
                t,
                Tensor {
                    dims: vec![2, 2],
                    data: expect.to_vec()
                }
            );
        }
    }

    /// Reference values from `onnx.numpy_helper.to_array(onnx.load(path).graph.initializer[-1])`.
    /// Needs `.assets/models/inswapper_128_fp16.onnx`; run with `cargo test inswapper_matrix -- --ignored`.
    #[test]
    #[ignore = "compares with the onnx package; needs inswapper_128_fp16.onnx in .assets/models"]
    fn inswapper_matrix_matches_onnx() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join(".assets/models/inswapper_128_fp16.onnx");
        let t = last_initializer(&path).unwrap();
        assert_eq!(t.dims, [512, 512]);
        let sum: f64 = t.data.iter().map(|v| f64::from(*v)).sum();
        let abs: f64 = t.data.iter().map(|v| f64::from(v.abs())).sum();
        assert!((sum - 126.06459819450083).abs() < 1e-6, "sum {sum}");
        assert!((abs - 35887.31524289049).abs() < 1e-6, "abs {abs}");
        assert_eq!(
            (t.data[0], t.data[12345], t.data[512 * 512 - 1]),
            (0.12484695, -0.044534594, -0.08580378)
        );
    }
}
