use std::collections::HashMap;
use std::os::fd::AsRawFd;
use std::path::Path;

use crate::config::{ModelConfig, QuantConfig};
use crate::loader::{LoadError, WeightLoader};

const GGUF_MAGIC: u32 = 0x46554747;
const GGUF_VERSION: u32 = 3;
const ALIGNMENT: usize = 32;

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    IQ1M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    TL1 = 38, // bitnet.cpp: ARM TL1 LUT format
    /// Upstream ggml MXFP4 (file id 39): 1 block of 32 E2M1 elems + a UE8M0
    /// scale = 17 B/block. File id 39 is ALSO what bitnet.cpp uses for its
    /// x86 I2_S/TL2 LUT format — the two are disambiguated BY ARCH at parse
    /// time (`from_u32`): bitnet-class files map 39 -> I2S, everything else
    /// (upstream GGUF, e.g. nemochonk's MXFP4 experts) -> Mxfp4. Do not
    /// "fix" these ids without checking loader + producers (AGENTS.md).
    Mxfp4 = 43,
    I2S = 39, // bitnet.cpp: x86 TL2/I2_S LUT format; NOTE: upstream GGUF uses 39 for MXFP4
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42, // PrismML: 2-bit ternary, group size 128, f16 scale
}

impl GgmlType {
    fn from_u32(v: u32, arch: &str) -> Result<Self, LoadError> {
        // The type-39 collision (upstream MXFP4 vs bitnet.cpp I2S) resolves
        // per-arch: bitnet.cpp files declare arch "bitnet"; upstream GGUFs
        // (nemochonk's MXFP4_MOE experts among them) use the ggml-canonical
        // id 39 for MXFP4. Gated both ways by
        // test_type39_bitnet_vs_upstream below.
        match v {
            0 => Ok(GgmlType::F32),
            1 => Ok(GgmlType::F16),
            2 => Ok(GgmlType::Q4_0),
            3 => Ok(GgmlType::Q4_1),
            6 => Ok(GgmlType::Q5_0),
            7 => Ok(GgmlType::Q5_1),
            8 => Ok(GgmlType::Q8_0),
            9 => Ok(GgmlType::Q8_1),
            10 => Ok(GgmlType::Q2K),
            11 => Ok(GgmlType::Q3K),
            12 => Ok(GgmlType::Q4K),
            13 => Ok(GgmlType::Q5K),
            14 => Ok(GgmlType::Q6K),
            15 => Ok(GgmlType::Q8K),
            16 => Ok(GgmlType::IQ2XXS),
            17 => Ok(GgmlType::IQ2XS),
            18 => Ok(GgmlType::IQ3XXS),
            19 => Ok(GgmlType::IQ1S),
            20 => Ok(GgmlType::IQ4NL),
            21 => Ok(GgmlType::IQ3S),
            22 => Ok(GgmlType::IQ2S),
            23 => Ok(GgmlType::IQ4XS),
            29 => Ok(GgmlType::IQ1M),
            30 => Ok(GgmlType::BF16),
            34 => Ok(GgmlType::TQ1_0),
            35 => Ok(GgmlType::TQ2_0),
            // bitnet.cpp GGUF uses 36 for TL2/I2S (x86 LUT format); some model files encode it here
            36 => Ok(GgmlType::I2S),
            38 => Ok(GgmlType::TL1),
            39 => {
                if arch.contains("bitnet") {
                    Ok(GgmlType::I2S)
                } else {
                    Ok(GgmlType::Mxfp4)
                }
            }
            40 => Ok(GgmlType::NVFP4),
            41 => Ok(GgmlType::Q1_0),
            42 => Ok(GgmlType::Q2_0),
            _ => Err(LoadError::GgufParse(format!("unsupported GGML type: {v}"))),
        }
    }
}

struct TensorInfo {
    name: String,
    dims: Vec<u64>,
    dtype: GgmlType,
    offset: u64,
}

fn read_u8(data: &[u8], offset: &mut usize) -> Result<u8, LoadError> {
    if *offset + 1 > data.len() {
        return Err(LoadError::GgufParse("unexpected EOF reading u8".into()));
    }
    let v = data[*offset];
    *offset += 1;
    Ok(v)
}

fn read_i8(data: &[u8], offset: &mut usize) -> Result<i8, LoadError> {
    Ok(read_u8(data, offset)? as i8)
}

fn read_u16(data: &[u8], offset: &mut usize) -> Result<u16, LoadError> {
    if *offset + 2 > data.len() {
        return Err(LoadError::GgufParse("unexpected EOF reading u16".into()));
    }
    let v = u16::from_le_bytes([data[*offset], data[*offset + 1]]);
    *offset += 2;
    Ok(v)
}

fn read_i16(data: &[u8], offset: &mut usize) -> Result<i16, LoadError> {
    Ok(read_u16(data, offset)? as i16)
}

fn read_u32(data: &[u8], offset: &mut usize) -> Result<u32, LoadError> {
    if *offset + 4 > data.len() {
        return Err(LoadError::GgufParse("unexpected EOF reading u32".into()));
    }
    let v = u32::from_le_bytes([
        data[*offset],
        data[*offset + 1],
        data[*offset + 2],
        data[*offset + 3],
    ]);
    *offset += 4;
    Ok(v)
}

fn read_i32(data: &[u8], offset: &mut usize) -> Result<i32, LoadError> {
    if *offset + 4 > data.len() {
        return Err(LoadError::GgufParse("unexpected EOF reading i32".into()));
    }
    let v = i32::from_le_bytes([
        data[*offset],
        data[*offset + 1],
        data[*offset + 2],
        data[*offset + 3],
    ]);
    *offset += 4;
    Ok(v)
}

fn read_f32(data: &[u8], offset: &mut usize) -> Result<f32, LoadError> {
    if *offset + 4 > data.len() {
        return Err(LoadError::GgufParse("unexpected EOF reading f32".into()));
    }
    let v = f32::from_le_bytes([
        data[*offset],
        data[*offset + 1],
        data[*offset + 2],
        data[*offset + 3],
    ]);
    *offset += 4;
    Ok(v)
}

fn read_u64(data: &[u8], offset: &mut usize) -> Result<u64, LoadError> {
    if *offset + 8 > data.len() {
        return Err(LoadError::GgufParse("unexpected EOF reading u64".into()));
    }
    let v = u64::from_le_bytes([
        data[*offset],
        data[*offset + 1],
        data[*offset + 2],
        data[*offset + 3],
        data[*offset + 4],
        data[*offset + 5],
        data[*offset + 6],
        data[*offset + 7],
    ]);
    *offset += 8;
    Ok(v)
}

fn read_i64(data: &[u8], offset: &mut usize) -> Result<i64, LoadError> {
    if *offset + 8 > data.len() {
        return Err(LoadError::GgufParse("unexpected EOF reading i64".into()));
    }
    let v = i64::from_le_bytes([
        data[*offset],
        data[*offset + 1],
        data[*offset + 2],
        data[*offset + 3],
        data[*offset + 4],
        data[*offset + 5],
        data[*offset + 6],
        data[*offset + 7],
    ]);
    *offset += 8;
    Ok(v)
}

fn read_f64(data: &[u8], offset: &mut usize) -> Result<f64, LoadError> {
    if *offset + 8 > data.len() {
        return Err(LoadError::GgufParse("unexpected EOF reading f64".into()));
    }
    let v = f64::from_le_bytes([
        data[*offset],
        data[*offset + 1],
        data[*offset + 2],
        data[*offset + 3],
        data[*offset + 4],
        data[*offset + 5],
        data[*offset + 6],
        data[*offset + 7],
    ]);
    *offset += 8;
    Ok(v)
}

fn read_string(data: &[u8], offset: &mut usize) -> Result<String, LoadError> {
    let len = read_u64(data, offset)? as usize;
    if *offset + len > data.len() {
        return Err(LoadError::GgufParse("unexpected EOF reading string".into()));
    }
    let s = std::str::from_utf8(&data[*offset..*offset + len])
        .map_err(|e| LoadError::GgufParse(format!("invalid UTF-8 in string: {e}")))?
        .to_string();
    *offset += len;
    Ok(s)
}

fn read_metadata_value(
    data: &[u8],
    offset: &mut usize,
    value_type: u32,
) -> Result<GgufValue, LoadError> {
    match value_type {
        0 => Ok(GgufValue::U8(read_u8(data, offset)?)),
        1 => Ok(GgufValue::I8(read_i8(data, offset)?)),
        2 => Ok(GgufValue::U16(read_u16(data, offset)?)),
        3 => Ok(GgufValue::I16(read_i16(data, offset)?)),
        4 => Ok(GgufValue::U32(read_u32(data, offset)?)),
        5 => Ok(GgufValue::I32(read_i32(data, offset)?)),
        6 => Ok(GgufValue::F32(read_f32(data, offset)?)),
        7 => {
            let v = read_u8(data, offset)?;
            Ok(GgufValue::Bool(v != 0))
        }
        8 => Ok(GgufValue::String(read_string(data, offset)?)),
        9 => {
            let elem_type = read_u32(data, offset)?;
            let count = read_u64(data, offset)? as usize;
            let mut arr = Vec::with_capacity(count);
            for _ in 0..count {
                arr.push(read_metadata_value(data, offset, elem_type)?);
            }
            Ok(GgufValue::Array(arr))
        }
        10 => Ok(GgufValue::U64(read_u64(data, offset)?)),
        11 => Ok(GgufValue::I64(read_i64(data, offset)?)),
        12 => Ok(GgufValue::F64(read_f64(data, offset)?)),
        _ => Err(LoadError::GgufParse(format!(
            "unknown metadata type: {value_type}"
        ))),
    }
}

// dequantize functions removed -- now using tempura_kernels::ggml::dequantize::dequantize_row

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        let scale = f32::from_bits((127 - 14) << 23);
        let mantissa = frac as f32 / 1024.0;
        if sign == 0 {
            scale * mantissa
        } else {
            -scale * mantissa
        }
    } else if exp == 31 {
        if frac == 0 {
            f32::from_bits((sign << 31) | (0xff << 23))
        } else {
            f32::from_bits((sign << 31) | (0xff << 23) | (frac << 13))
        }
    } else {
        let f32_exp = exp + 127 - 15;
        f32::from_bits((sign << 31) | (f32_exp << 23) | (frac << 13))
    }
}

fn dequant_f32(data: &[u8], num_elements: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(num_elements);
    for i in 0..num_elements {
        let start = i * 4;
        let v = f32::from_le_bytes([
            data[start],
            data[start + 1],
            data[start + 2],
            data[start + 3],
        ]);
        out.push(v);
    }
    out
}

fn dequant_f16(data: &[u8], num_elements: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(num_elements);
    for i in 0..num_elements {
        let start = i * 2;
        let bits = u16::from_le_bytes([data[start], data[start + 1]]);
        out.push(f16_to_f32(bits));
    }
    out
}

fn dequant_bf16(data: &[u8], num_elements: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(num_elements);
    for i in 0..num_elements {
        let start = i * 2;
        let bits = u16::from_le_bytes([data[start], data[start + 1]]);
        out.push(bf16_to_f32(bits));
    }
    out
}

fn dequant_q4_0(data: &[u8], num_elements: usize) -> Vec<f32> {
    // ggml split-half nibble order: the LOW nibble of qs[j] is element j
    // and the HIGH nibble is element j+16 (ggml-quants.c
    // dequantize_row_q4_0) -- NOT sequential 2j/2j+1. The kernels crate's
    // ggml::dequantize has the correct layout; this private copy had it
    // wrong (found via gemma-3-1b's legacy-quant tensors, 2026-11-28).
    let num_blocks = num_elements / 32;
    let block_size = 18;
    let mut out = vec![0.0f32; num_elements];
    for b in 0..num_blocks {
        let bs = b * block_size;
        let scale = f16_to_f32(u16::from_le_bytes([data[bs], data[bs + 1]]));
        for j in 0..16 {
            let byte = data[bs + 2 + j];
            out[b * 32 + j] = ((byte & 0x0F) as i32 - 8) as f32 * scale;
            out[b * 32 + j + 16] = ((byte >> 4) as i32 - 8) as f32 * scale;
        }
    }
    out
}

fn dequant_q4_1(data: &[u8], num_elements: usize) -> Vec<f32> {
    // Split-half nibble order (see dequant_q4_0).
    let num_blocks = num_elements / 32;
    let block_size = 20;
    let mut out = vec![0.0f32; num_elements];
    for b in 0..num_blocks {
        let bs = b * block_size;
        let scale = f16_to_f32(u16::from_le_bytes([data[bs], data[bs + 1]]));
        let min = f16_to_f32(u16::from_le_bytes([data[bs + 2], data[bs + 3]]));
        for j in 0..16 {
            let byte = data[bs + 4 + j];
            out[b * 32 + j] = (byte & 0x0F) as f32 * scale + min;
            out[b * 32 + j + 16] = (byte >> 4) as f32 * scale + min;
        }
    }
    out
}

fn dequant_q8_0(data: &[u8], num_elements: usize) -> Vec<f32> {
    let num_blocks = num_elements / 32;
    let block_size = 34;
    let mut out = Vec::with_capacity(num_elements);
    for b in 0..num_blocks {
        let block_start = b * block_size;
        let scale_bits = u16::from_le_bytes([data[block_start], data[block_start + 1]]);
        let scale = f16_to_f32(scale_bits);
        for i in 0..32 {
            let q = data[block_start + 2 + i] as i8;
            out.push(q as f32 * scale);
        }
    }
    out
}

fn dequant_q5_0(data: &[u8], num_elements: usize) -> Vec<f32> {
    // Split-half nibble order (see dequant_q4_0) + the qh bit pairing:
    // element j takes qh bit j, element j+16 takes qh bit j+16
    // (ggml-quants.c: xh_1 = (qh >> (j + 12)) & 0x10 == bit j+16).
    let num_blocks = num_elements / 32;
    let block_size = 22; // 2 bytes scale + 4 bytes high-bits + 16 bytes low nibbles
    let mut out = vec![0.0f32; num_elements];
    for b in 0..num_blocks {
        let bs = b * block_size;
        let scale = f16_to_f32(u16::from_le_bytes([data[bs], data[bs + 1]]));
        let high_bits =
            u32::from_le_bytes([data[bs + 2], data[bs + 3], data[bs + 4], data[bs + 5]]);
        for j in 0..16 {
            let byte = data[bs + 6 + j];
            let lo = (((byte & 0x0F) as i32) | ((((high_bits >> j) & 1) as i32) << 4)) - 16;
            let hi = ((((byte >> 4) & 0x0F) as i32)
                | ((((high_bits >> (j + 16)) & 1) as i32) << 4))
                - 16;
            out[b * 32 + j] = lo as f32 * scale;
            out[b * 32 + j + 16] = hi as f32 * scale;
        }
    }
    out
}

pub fn dequant_q6k(data: &[u8], num_elements: usize) -> Vec<f32> {
    let num_blocks = num_elements / 256;
    let block_size = 210;
    let mut output = vec![0.0f32; num_elements];

    for b in 0..num_blocks {
        let bs = b * block_size;
        let ql = &data[bs..bs + 128];
        let qh = &data[bs + 128..bs + 192];
        let scales = &data[bs + 192..bs + 208];
        let d = f16_to_f32(u16::from_le_bytes([data[bs + 208], data[bs + 209]]));
        let out = &mut output[b * 256..(b + 1) * 256];

        for half in 0..2 {
            let ql_off = half * 64;
            let qh_off = half * 32;
            let y_off = half * 128;

            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[ql_off + l] & 0xF) | ((qh[qh_off + l] & 3) << 4)) as i32 - 32;
                let q2 =
                    ((ql[ql_off + l + 32] & 0xF) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 =
                    ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i32 - 32;

                let sc0 = scales[half * 8 + is] as i8 as f32;
                let sc1 = scales[half * 8 + is + 2] as i8 as f32;
                let sc2 = scales[half * 8 + is + 4] as i8 as f32;
                let sc3 = scales[half * 8 + is + 6] as i8 as f32;

                out[y_off + l] = d * sc0 * q1 as f32;
                out[y_off + l + 32] = d * sc1 * q2 as f32;
                out[y_off + l + 64] = d * sc2 * q3 as f32;
                out[y_off + l + 96] = d * sc3 * q4 as f32;
            }
        }
    }
    output
}

fn dequant_q5_1(data: &[u8], num_elements: usize) -> Vec<f32> {
    // Split-half nibble order + qh pairing (see dequant_q5_0).
    let num_blocks = num_elements / 32;
    let block_size = 24; // 2 bytes scale + 2 bytes min + 4 bytes high-bits + 16 bytes low nibbles
    let mut output = vec![0.0f32; num_elements];

    for b in 0..num_blocks {
        let bs = b * block_size;
        let scale = f16_to_f32(u16::from_le_bytes([data[bs], data[bs + 1]]));
        let min = f16_to_f32(u16::from_le_bytes([data[bs + 2], data[bs + 3]]));
        let high_bits =
            u32::from_le_bytes([data[bs + 4], data[bs + 5], data[bs + 6], data[bs + 7]]);

        for j in 0..16 {
            let byte = data[bs + 8 + j];
            let lo = ((byte & 0x0F) as i32) | ((((high_bits >> j) & 1) as i32) << 4);
            let hi = (((byte >> 4) & 0x0F) as i32) | ((((high_bits >> (j + 16)) & 1) as i32) << 4);
            output[b * 32 + j] = lo as f32 * scale + min;
            output[b * 32 + j + 16] = hi as f32 * scale + min;
        }
    }
    output
}

fn dequant_q2k(data: &[u8], num_elements: usize) -> Vec<f32> {
    let num_blocks = num_elements / 256;
    let block_size = 84;
    let mut output = Vec::with_capacity(num_elements);

    for b in 0..num_blocks {
        let bs = b * block_size;
        let scales = &data[bs..bs + 16];
        let qs = &data[bs + 16..bs + 80];
        let d = f16_to_f32(u16::from_le_bytes([data[bs + 80], data[bs + 81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([data[bs + 82], data[bs + 83]]));

        for (j, &scale_byte) in scales.iter().enumerate() {
            let sc = (scale_byte & 0xF) as f32;
            let m = (scale_byte >> 4) as f32;

            for i in 0..16 {
                let elem = j * 16 + i;
                let byte_idx = elem / 4;
                let shift = (elem % 4) * 2;
                let q = ((qs[byte_idx] >> shift) & 3) as f32;
                output.push(d * sc * q - dmin * m);
            }
        }
    }
    output
}

fn dequant_q3k(data: &[u8], num_elements: usize) -> Vec<f32> {
    let num_blocks = num_elements / 256;
    let block_size = 110;
    let mut output = Vec::with_capacity(num_elements);

    for b in 0..num_blocks {
        let bs = b * block_size;
        let hmask = &data[bs..bs + 32];
        let qs = &data[bs + 32..bs + 96];
        let packed_scales = &data[bs + 96..bs + 108];
        let d = f16_to_f32(u16::from_le_bytes([data[bs + 108], data[bs + 109]]));

        // Unpack 6-bit scales from 12 bytes into 16 scale values
        // The 12 bytes encode 16 6-bit values:
        //   scales[0..3]: low 6 bits from packed_scales[0..3] (mask 0x3F)
        //   scales[4..7]: low 6 bits from packed_scales[4..7] (mask 0x3F)
        //   scales[8..11]: combine packed_scales[0..3] >> 6 (2 bits) with packed_scales[8..11] low 4 bits
        //   scales[12..15]: combine packed_scales[4..7] >> 6 (2 bits) with packed_scales[8..11] high 4 bits
        let mut sc = [0i32; 16];
        for i in 0..4 {
            sc[i] = (packed_scales[i] & 0x3F) as i32;
            sc[i + 4] = (packed_scales[i + 4] & 0x3F) as i32;
            sc[i + 8] =
                (((packed_scales[i] >> 6) | ((packed_scales[i + 8] & 0x0F) << 2)) & 0x3F) as i32;
            sc[i + 12] =
                (((packed_scales[i + 4] >> 6) | ((packed_scales[i + 8] >> 4) << 2)) & 0x3F) as i32;
        }
        // Convert to signed: subtract 32
        for s in sc.iter_mut() {
            *s -= 32;
        }

        for j in 0..256 {
            let low2 = (qs[j / 4] >> (2 * (j % 4))) & 3;
            let high1 = (hmask[j / 8] >> (j % 8)) & 1;
            let q = ((low2 | (high1 << 2)) as i32) - 4;
            let scale_idx = j / 16;
            output.push(d * sc[scale_idx] as f32 * q as f32);
        }
    }
    output
}

fn unpack_q4k_scales(packed: &[u8]) -> ([f32; 8], [f32; 8]) {
    let mut sc = [0u8; 8];
    let mut m = [0u8; 8];

    for i in 0..4 {
        sc[i] = packed[i] & 0x3F;
        sc[i + 4] = ((packed[i + 8] & 0x0F) | ((packed[i] >> 6) << 4)) & 0x3F;
        m[i] = packed[i + 4] & 0x3F;
        m[i + 4] = ((packed[i + 8] >> 4) | ((packed[i + 4] >> 6) << 4)) & 0x3F;
    }

    let sc_f: [f32; 8] = std::array::from_fn(|i| sc[i] as f32);
    let m_f: [f32; 8] = std::array::from_fn(|i| m[i] as f32);
    (sc_f, m_f)
}

pub fn dequant_q4k_row(data: &[u8], output: &mut [f32], num_elements: usize) {
    let v = dequant_q4k(data, num_elements);
    output[..num_elements].copy_from_slice(&v);
}

pub fn dequant_q6k_row(data: &[u8], output: &mut [f32], num_elements: usize) {
    let v = dequant_q6k(data, num_elements);
    output[..num_elements].copy_from_slice(&v);
}

pub fn dequant_q5k_row(data: &[u8], output: &mut [f32], num_elements: usize) {
    let v = dequant_q5k(data, num_elements);
    output[..num_elements].copy_from_slice(&v);
}

/// Dequantize one row of any GGUF type used by weight tables (the Gemma-4
/// PLE embedding table is looked up per token, not dequantized wholesale).
pub fn dequant_table_row(
    dtype: tempura_kernels::ggml::GgmlType,
    data: &[u8],
    output: &mut [f32],
    num_elements: usize,
) -> bool {
    match dtype {
        tempura_kernels::ggml::GgmlType::F32 => {
            let n = num_elements * 4;
            if data.len() < n {
                return false;
            }
            for i in 0..num_elements {
                output[i] = f32::from_le_bytes([
                    data[i * 4],
                    data[i * 4 + 1],
                    data[i * 4 + 2],
                    data[i * 4 + 3],
                ]);
            }
            true
        }
        tempura_kernels::ggml::GgmlType::F16 => {
            let n = num_elements * 2;
            if data.len() < n {
                return false;
            }
            for i in 0..num_elements {
                output[i] = f16_to_f32(u16::from_le_bytes([data[i * 2], data[i * 2 + 1]]));
            }
            true
        }
        tempura_kernels::ggml::GgmlType::Q4K => {
            dequant_q4k_row(data, output, num_elements);
            true
        }
        tempura_kernels::ggml::GgmlType::Q5K => {
            dequant_q5k_row(data, output, num_elements);
            true
        }
        tempura_kernels::ggml::GgmlType::Q6K => {
            dequant_q6k_row(data, output, num_elements);
            true
        }
        tempura_kernels::ggml::GgmlType::Q8_0 => {
            let num_blocks = num_elements / 32;
            for b in 0..num_blocks {
                let bs = b * 34;
                if bs + 34 > data.len() {
                    return false;
                }
                let d = f16_to_f32(u16::from_le_bytes([data[bs], data[bs + 1]]));
                for l in 0..32 {
                    let q = data[bs + 2 + l] as i8 as f32;
                    output[b * 32 + l] = q * d;
                }
            }
            true
        }
        _ => false,
    }
}

pub fn dequant_q4k(data: &[u8], num_elements: usize) -> Vec<f32> {
    let num_blocks = num_elements / 256;
    let block_size = 144;
    let mut output = vec![0.0f32; num_elements];

    for b in 0..num_blocks {
        let bs = b * block_size;
        let d = f16_to_f32(u16::from_le_bytes([data[bs], data[bs + 1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([data[bs + 2], data[bs + 3]]));
        let packed_scales = &data[bs + 4..bs + 16];
        let qs = &data[bs + 16..bs + 144];

        let (sc, m) = unpack_q4k_scales(packed_scales);
        let out = &mut output[b * 256..(b + 1) * 256];

        for j in 0..4 {
            let q_off = j * 32;
            let d1 = d * sc[2 * j];
            let m1 = dmin * m[2 * j];
            let d2 = d * sc[2 * j + 1];
            let m2 = dmin * m[2 * j + 1];

            for l in 0..32 {
                out[j * 64 + l] = d1 * (qs[q_off + l] & 0x0F) as f32 - m1;
                out[j * 64 + l + 32] = d2 * (qs[q_off + l] >> 4) as f32 - m2;
            }
        }
    }
    output
}

fn dequant_q5k(data: &[u8], num_elements: usize) -> Vec<f32> {
    let num_blocks = num_elements / 256;
    let block_size = 176;
    let mut output = vec![0.0f32; num_elements];

    for b in 0..num_blocks {
        let bs = b * block_size;
        let d = f16_to_f32(u16::from_le_bytes([data[bs], data[bs + 1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([data[bs + 2], data[bs + 3]]));
        let packed_scales = &data[bs + 4..bs + 16];
        let qh = &data[bs + 16..bs + 48]; // 32 bytes = 256 high bits
        let qs = &data[bs + 48..bs + 176]; // 128 bytes = 256 nibbles (split layout)

        let (sc, m) = unpack_q4k_scales(packed_scales);
        let out = &mut output[b * 256..(b + 1) * 256];

        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        for j in 0..4 {
            let q_off = j * 32;
            let d1 = d * sc[2 * j];
            let m1 = dmin * m[2 * j];
            let d2 = d * sc[2 * j + 1];
            let m2 = dmin * m[2 * j + 1];

            for l in 0..32 {
                let hb1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                let hb2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                out[j * 64 + l] = d1 * ((qs[q_off + l] & 0x0F) + hb1) as f32 - m1;
                out[j * 64 + l + 32] = d2 * ((qs[q_off + l] >> 4) + hb2) as f32 - m2;
            }
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    output
}

pub fn dequant_q2_0_pub(data: &[u8], num_elements: usize) -> Vec<f32> {
    dequant_q2_0(data, num_elements)
}

fn dequant_q2_0(data: &[u8], num_elements: usize) -> Vec<f32> {
    // Upstream ggml Q2_0 (Bonsai 2): QK=64, 18 bytes per block (2-byte f16
    // scale + 16 bytes packed). Encoding: (q - 1) * scale -> 00=-1, 01=0,
    // 10=+1, 11=+2 (the old gen-1 PrismML QK=128/34 B layout is dropped).
    const QK: usize = 64;
    const BLOCK_BYTES: usize = 18;
    let num_blocks = num_elements / QK;
    let mut output = vec![0.0f32; num_elements];
    for blk in 0..num_blocks {
        let block = &data[blk * BLOCK_BYTES..(blk + 1) * BLOCK_BYTES];
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for i in 0..QK {
            let byte_idx = 2 + i / 4;
            let bit_shift = (i % 4) * 2;
            let q = ((block[byte_idx] >> bit_shift) & 0x03) as i32;
            output[blk * QK + i] = (q - 1) as f32 * scale;
        }
    }
    output
}

fn dequant_tq2(data: &[u8], num_elements: usize) -> Vec<f32> {
    // Real ggml TQ2_0 (id 35): QK_K=256, 66 B/block, STRIDE element
    // mapping -- the corrected kernels decode (C-vector-gated bit-exact,
    // tests-ggml tq2_0 vectors; wave-1 step 3). The OLD call into the
    // deleted quantized.rs island (consecutive mapping) mis-decoded every
    // llama.cpp TQ2_0 file.
    tempura_kernels::ggml::dequantize::dequantize_to_f32(
        tempura_kernels::ggml::GgmlType::TQ2_0,
        data,
        num_elements,
    )
}

fn dequant_tq1(data: &[u8], num_elements: usize) -> Vec<f32> {
    // Real ggml TQ1_0 (id 34): base-3, QK_K=256, 54 B/block, the
    // fixed-point pow3-cascade decode (C-vector-gated bit-exact). The
    // old route (TQ1_0 shared with the bitnet 2-bit decoder) applied
    // I2_S semantics to base-3 bytes.
    tempura_kernels::ggml::dequantize::dequantize_to_f32(
        tempura_kernels::ggml::GgmlType::TQ1_0,
        data,
        num_elements,
    )
}

fn dequant_tl1(data: &[u8], num_elements: usize) -> Vec<f32> {
    // bitnet.cpp TL1 (id 38): 2-bit packed (ne/4 bytes) + tail f32 scale --
    // NOT the ggml TQ1_0 layout despite the shared "ternary" family.
    let packed_bytes = num_elements / 4;
    let mut output = vec![0.0f32; num_elements];
    for i in 0..packed_bytes {
        let byte = data[i];
        for shift in (0..8).step_by(2) {
            let idx = i * 4 + (3 - shift / 2);
            if idx < num_elements {
                let bits = (byte >> shift) & 0x03;
                output[idx] = bits as f32 - 1.0;
            }
        }
    }
    output
}

/// Upstream Q2_0 is QK=64, 18 B/block. A byte_size below that floor
/// panics deep in dequant_q2_0/vec_dot (slice out of range); the dropped
/// gen-1 PrismML layout (QK=128, 34 B/block) always matches it -- fail
/// loudly at the loader boundary instead.
fn check_q2_0_layout(
    dtype: GgmlType,
    name: &str,
    byte_size: usize,
    ne: usize,
) -> Result<(), String> {
    if dtype != GgmlType::Q2_0 || byte_size >= (ne / 64) * 18 {
        return Ok(());
    }
    Err(if byte_size == (ne / 128) * 34 {
        format!(
            "tensor '{name}' uses the dropped gen-1 PrismML Q2_0 layout \
             (QK=128, {byte_size} bytes for {ne} elements). Re-convert the model \
             with a current PrismML/llama.cpp toolchain (the upstream Q2_0 it \
             produces, QK=64/18 B, is what tempura reads)"
        )
    } else {
        format!(
            "tensor '{name}' declares Q2_0 but holds {byte_size} bytes for \
             {ne} elements (expected {}): corrupt or unknown layout",
            (ne / 64) * 18
        )
    })
}

fn tensor_data_size(dtype: GgmlType, num_elements: u64, _dims: &[u64]) -> u64 {
    match dtype {
        GgmlType::F32 => num_elements * 4,
        GgmlType::F16 | GgmlType::BF16 => num_elements * 2,
        GgmlType::Q4_0 => (num_elements / 32) * 18,
        GgmlType::Q4_1 => (num_elements / 32) * 20,
        GgmlType::Q5_0 => (num_elements / 32) * 22,
        GgmlType::Q5_1 => (num_elements / 32) * 24,
        GgmlType::Q8_0 => (num_elements / 32) * 34,
        // upstream ggml MXFP4: 32 E2M1 elems + 1 UE8M0 scale byte = 17 B
        GgmlType::Mxfp4 => (num_elements / 32) * 17,
        GgmlType::Q2K => (num_elements / 256) * 84,
        GgmlType::Q3K => (num_elements / 256) * 110,
        GgmlType::Q4K => (num_elements / 256) * 144,
        GgmlType::Q5K => (num_elements / 256) * 176,
        GgmlType::Q6K => (num_elements / 256) * 210,
        // IQ4_NL: block_iq4_nl = 2 (f16 d) + 16 (qs[16]) = 18 bytes per 32 elements
        GgmlType::IQ4NL => (num_elements / 32) * 18,
        // IQ4_XS: block_iq4_xs = 2 (f16 d) + 2 (scales_h) + 4 (scales_l[4]) + 128 (qs[128]) = 136 bytes per 256
        GgmlType::IQ4XS => (num_elements / 256) * 136,
        // Real ggml TQ1_0 (QK_K=256, block = f16 d + qs[48] + qh[4] = 54 B;
        // see ggml-common.h block_tq1_0 -- the pre-2026-12-10 entry modeled
        // the bitnet.cpp I2_S layout (ne/4+4) and under-read real TQ1_0 rows)
        GgmlType::TQ1_0 => (num_elements / 256) * 54,
        GgmlType::TQ2_0 => (num_elements / 256) * 66,
        // Upstream ggml Q2_0 (Bonsai 2): QK=64, 2-byte f16 scale + 16 packed
        GgmlType::Q2_0 => (num_elements / 64) * 18,
        GgmlType::TL1 => {
            // ARM TL1 LUT format: 2-bit packed + 32-byte alignment
            num_elements / 4 + 32
        }
        // bitnet.cpp I2_S/TL2: 2-bit packed (ne/4 bytes) + one f32 scale per tensor
        GgmlType::I2S => num_elements / 4 + 4,
        GgmlType::Q8_1 => (num_elements / 32) * 36,
        GgmlType::Q8K => (num_elements / 256) * 292,
        GgmlType::IQ2XXS => (num_elements / 256) * 66,
        GgmlType::IQ2XS => (num_elements / 256) * 74,
        GgmlType::IQ3XXS => (num_elements / 256) * 98,
        GgmlType::IQ1S => (num_elements / 256) * 50,
        GgmlType::IQ3S => (num_elements / 256) * 110,
        GgmlType::IQ2S => (num_elements / 256) * 82,
        GgmlType::IQ1M => (num_elements / 256) * 56,
        GgmlType::NVFP4 => (num_elements / 64) * 36,
        GgmlType::Q1_0 => (num_elements / 32) * 18,
    }
}

/// Split a fused `blk.N.attn_qkv.weight` tensor (Phi-3/3.5, and GGUFs built
/// with llama.cpp's --fuse-qkv) into synthetic attn_q/attn_k/attn_v entries.
///
/// Layout matches llama.cpp's `llm_graph_context::build_qkv` fused path: the
/// matrix is a plain row concatenation -- Q rows [0, q_dim), K rows
/// [q_dim, q_dim+kv_dim), V rows last. Every row is a whole number of quant
/// blocks (block granularity is along the input dim), so the byte slices are
/// exact row ranges.
///
/// Returns (synthetic gguf name, dims, byte offset, byte length) per part, or
/// None when the name is not a fused QKV weight or the shape disagrees with
/// the metadata head counts.
fn split_fused_qkv(
    gguf_name: &str,
    dims: &[u64],
    byte_size: usize,
    metadata: &HashMap<String, GgufValue>,
) -> Option<Vec<(String, Vec<u64>, usize, usize)>> {
    let prefix = gguf_name.strip_suffix(".attn_qkv.weight")?;
    if dims.len() != 2 {
        return None;
    }
    let arch = metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .map(str::to_string)?;
    let get_usize = |key: &str| -> Option<usize> {
        metadata
            .get(&format!("{arch}.{key}"))
            .and_then(|v| v.as_u32())
            .map(|v| v as usize)
    };
    let heads = get_usize("attention.head_count")?;
    let kv_heads = get_usize("attention.head_count_kv").unwrap_or(heads);
    let hidden = get_usize("embedding_length")?;
    let head_dim = get_usize("attention.key_length").unwrap_or(hidden / heads);
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;

    let (k, total_rows) = (dims[0] as usize, dims[1] as usize);
    if total_rows != q_dim + 2 * kv_dim {
        // Shape does not match the metadata -- treat as an ordinary tensor
        // rather than guessing (the Deltanet ssm qkv has a different layout).
        return None;
    }
    let row_bytes = byte_size / total_rows;
    if row_bytes * total_rows != byte_size {
        return None;
    }
    let part = |suffix: &str, rows: usize, off: usize| {
        (
            format!("{prefix}.{suffix}"),
            vec![k as u64, rows as u64],
            off,
            rows * row_bytes,
        )
    };
    Some(vec![
        part("attn_q.weight", q_dim, 0),
        part("attn_k.weight", kv_dim, q_dim * row_bytes),
        part("attn_v.weight", kv_dim, (q_dim + kv_dim) * row_bytes),
    ])
}

/// Split a fused 3D deepseek2 expert tensor
/// (`blk.N.ffn_{gate,up,down}_exps.weight`, ggml ne = [n_embd, n_ff,
/// n_expert]) into per-expert 2D views. The blob is expert-major with each
/// expert's [n_ff][n_embd] slice contiguous (the convert script stacks the
/// per-expert HF tensors along dim 0), so the byte slices are exact.
/// Split a fused 3D `blk.N.ffn_gate_up_exps.weight` (llama.cpp
/// create_tensor_gate_up_exps, ggml ne = [n_embd, 2*n_ff, n_expert]) into
/// per-expert gate/up pairs. Expert-major, each expert's [2*n_ff][n_embd]
/// slice contiguous with gate rows first (llama.cpp build_moe_ffn reads
/// the same halves). n_ff is block-aligned for every standard quant type,
/// so the byte slices are exact.
fn split_fused_gate_up_exps(
    gguf_name: &str,
    dims: &[u64],
    byte_size: usize,
) -> Option<Vec<(String, Vec<u64>, usize, usize)>> {
    // ggml GGUF tensors carry up to 4 dims with trailing 1s (the official
    // nemochonk convert writes its 3-D expert tensors as [k, n, E, 1]);
    // normalize before the arity check.
    let dims: &[u64] = if dims.len() == 4 && dims[3] == 1 {
        &dims[..3]
    } else {
        dims
    };
    if dims.len() != 3 {
        return None;
    }
    let name = gguf_name.strip_suffix(".weight")?;
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    let blk_n = &rest[..dot];
    if !rest[dot + 1..].starts_with("ffn_gate_up_exps") {
        return None;
    }
    let n_expert = dims[2] as usize;
    let k = dims[0] as usize;
    let n_rows = dims[1] as usize;
    if n_rows % 2 != 0 || n_expert == 0 || byte_size % n_expert != 0 {
        return None;
    }
    let n_ff = n_rows / 2;
    let part_len = byte_size / n_expert;
    let row_bytes = part_len / n_rows;
    let mut out = Vec::with_capacity(2 * n_expert);
    for e in 0..n_expert {
        let base = e * part_len;
        out.push((
            format!("blk.{blk_n}.ffn_gate_exps.{e}.weight"),
            vec![k as u64, n_ff as u64],
            base,
            n_ff * row_bytes,
        ));
        out.push((
            format!("blk.{blk_n}.ffn_up_exps.{e}.weight"),
            vec![k as u64, n_ff as u64],
            base + n_ff * row_bytes,
            n_ff * row_bytes,
        ));
    }
    Some(out)
}

fn split_fused_deepseek_exps(
    gguf_name: &str,
    dims: &[u64],
    byte_size: usize,
) -> Option<Vec<(String, Vec<u64>, usize, usize)>> {
    // ggml GGUF tensors carry up to 4 dims with trailing 1s (the official
    // nemochonk convert writes its 3-D expert tensors as [k, n, E, 1]);
    // normalize before the arity check.
    let dims: &[u64] = if dims.len() == 4 && dims[3] == 1 {
        &dims[..3]
    } else {
        dims
    };
    if dims.len() != 3 {
        return None;
    }
    let (blk_n, proj, n_expert) = {
        let name = gguf_name.strip_suffix(".weight")?;
        let rest = name.strip_prefix("blk.")?;
        let dot = rest.find('.')?;
        let blk_n = &rest[..dot];
        let suffix = &rest[dot + 1..];
        // fused: "ffn_gate_exps"; pre-split view: "ffn_gate_exps.3" (skip)
        let (proj, e) = suffix.split_once("_exps")?;
        let e = if e.is_empty() {
            ""
        } else {
            e.strip_prefix('.')?
        };
        if !e.is_empty() {
            return None;
        }
        match proj {
            "ffn_gate" | "ffn_up" | "ffn_down" => (blk_n.to_string(), proj, dims[2] as usize),
            _ => return None,
        }
    };
    if n_expert == 0 || byte_size % n_expert != 0 {
        return None;
    }
    let part_len = byte_size / n_expert;
    Some(
        (0..n_expert)
            .map(|e| {
                (
                    format!("blk.{blk_n}.{proj}_exps.{e}.weight"),
                    vec![dims[0], dims[1]],
                    e * part_len,
                    part_len,
                )
            })
            .collect(),
    )
}

/// Split a fused `blk.N.ffn_up.weight` tensor (Phi-3/3.5: gate_up_proj, and
/// GGUFs built with --fuse-qkv-style FFN fusion) into separate ffn_gate +
/// ffn_up entries. Layout per llama.cpp phi3 + ggml_swiglu: the matrix is
/// [hidden, 2*intermediate] row-concatenated -- FIRST intermediate rows are
/// the gate, LAST intermediate rows are the up projection, and the FFN is
/// silu(gate) * up (LLM_FFN_SWIGLU).
///
/// Only fires when the row count is exactly 2x the metadata
/// feed_forward_length AND no separate ffn_gate tensor exists (the caller
/// cannot see the tensor list here, so the model-side consumer tolerates a
/// redundant gate; in practice fused GGUFs never carry both).
fn split_fused_ffn_up(
    gguf_name: &str,
    dims: &[u64],
    byte_size: usize,
    metadata: &HashMap<String, GgufValue>,
) -> Option<Vec<(String, Vec<u64>, usize, usize)>> {
    let prefix = gguf_name.strip_suffix(".ffn_up.weight")?;
    if dims.len() != 2 {
        return None;
    }
    let arch = metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .map(str::to_string)?;
    let inter = metadata
        .get(&format!("{arch}.feed_forward_length"))
        .and_then(|v| v.as_u32())
        .map(|v| v as usize)?;
    let (k, total_rows) = (dims[0] as usize, dims[1] as usize);
    if total_rows != 2 * inter {
        return None;
    }
    let row_bytes = byte_size / total_rows;
    if row_bytes * total_rows != byte_size {
        return None;
    }
    let part = |suffix: &str, rows: usize, off: usize| {
        (
            format!("{prefix}.{suffix}"),
            vec![k as u64, rows as u64],
            off,
            rows * row_bytes,
        )
    };
    Some(vec![
        part("ffn_gate.weight", inter, 0),
        part("ffn_up.weight", inter, inter * row_bytes),
    ])
}

// pub(crate): the R7b nemo shard exporter's loader-path verify maps its
// kept PHYSICAL tensor names to the ENGINE names the loader serves
// (single-sourced here — a drifted table fails closed in the verify).
pub(crate) fn map_gguf_name(gguf_name: &str, arch: &str) -> Option<String> {
    // MatMul-free (tempura#62): the GGUF names ARE the contract — the
    // M2 tensor inventory (blk.{l}.mlgru_{f,c,g,o}*, blk.{l}.ffn_*,
    // mixer_norm, token_embd, output_norm, output) is queried verbatim
    // by the MLGRU loader; no llama/HF remapping.
    if arch == "matmulfree" {
        return Some(gguf_name.into());
    }
    match gguf_name {
        "token_embd.weight" => return Some("model.embed_tokens.weight".into()),
        "output_norm.weight" => return Some("model.norm.weight".into()),
        "output.weight" => return Some("lm_head.weight".into()),
        // NemoChonk (llama.cpp nemochonk.cpp): the final wide-residual read.
        "hc_head_read.weight" => return Some("model.hc_head_read.weight".into()),
        // Gemma-4 PLE (per-layer embeddings) + proportional-rope factors.
        "per_layer_token_embd.weight" => return Some("model.per_layer_token_embd.weight".into()),
        "per_layer_token_embd.scale" => return Some("model.per_layer_token_embd.scale".into()),
        "per_layer_model_proj.weight" => return Some("model.per_layer_model_proj.weight".into()),
        "per_layer_proj_norm.weight" => return Some("model.per_layer_proj_norm.weight".into()),
        "rope_freqs.weight" => return Some("model.rope_freqs.weight".into()),
        // Qwen4 (qwen4exp) head hyper-connection mixer -- there is no
        // output_norm, the final HC mixer IS the output norm.
        "output_hc_norm.weight" => return Some("model.hc_head_norm.weight".into()),
        "output_hc_down.weight" => return Some("model.hc_head_down.weight".into()),
        "output_hc_up.weight" => return Some("model.hc_head_up.weight".into()),
        _ => {}
    }

    if let Some(rest) = gguf_name.strip_prefix("blk.") {
        let dot_pos = rest.find('.')?;
        let n = &rest[..dot_pos];
        let suffix = &rest[dot_pos + 1..];
        let hf_suffix = match suffix {
            "attn_norm.weight" => "input_layernorm.weight",
            "ffn_norm.weight" => "post_attention_layernorm.weight",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_output.weight" => "self_attn.o_proj.weight",
            // QKV biases: Qwen2/Phi-family (and GPT-2 o_proj). Without the
            // mapping these register under the raw GGUF name and the
            // model.rs lookups by HF name never find them (found via
            // Qwen2.5-7B, 2026-11-07: 1-token logit corr 0.91, argmax right,
            // everything else noise).
            "attn_q.bias" => "self_attn.q_proj.bias",
            "attn_k.bias" => "self_attn.k_proj.bias",
            "attn_v.bias" => "self_attn.v_proj.bias",
            "attn_output.bias" => "self_attn.o_proj.bias",
            "attn_qkv.weight" => "ssm.qkv_proj.weight",
            "attn_gate.weight" => "ssm.gate_proj.weight",
            "attn_q_norm.weight" => "self_attn.q_norm.weight",
            "attn_k_norm.weight" => "self_attn.k_norm.weight",
            "ffn_gate.weight" => "mlp.gate_proj.weight",
            "ffn_up.weight" => "mlp.up_proj.weight",
            "ffn_down.weight" => "mlp.down_proj.weight",
            "ffn_sub_norm.weight" => "mlp.ffn_sub_norm.weight",
            "attn_sub_norm.weight" => "self_attn.attn_sub_norm.weight",
            // Gemma-2's post-norms: the GGUF "post_attention_norm" is the
            // ATTENTION-OUTPUT norm (applied before the residual add) and
            // "post_ffw_norm" the FFN-OUTPUT norm -- NOT the Llama-style
            // pre-FFN residual norm ("ffn_norm" above). Mapping them onto
            // post_attention_layernorm collided with ffn_norm and left the
            // FFN output norm unloaded entirely (Gemma-2-9B probe corr 0.35).
            // NOTE: olmo2-style arches that use post_attention_norm as a
            // Llama-style pre-FFN norm would need their own mapping.
            // Gemma-2 maps post_attention_norm to the attention-OUTPUT norm
            // (applied before the residual add). The qwen35-family hybrids
            // (qwen35/qwen35moe/qwen3next -- Qwen3.5/3.6/3.8, PrismML Bonsai)
            // use it as a LLAMA-STYLE pre-FFN norm (llama.cpp qwen35.cpp:
            // attn -> residual -> attn_post_norm -> FFN).
            "post_attention_norm.weight" => {
                if matches!(arch, "qwen35" | "qwen35moe" | "qwen3next") {
                    "post_attention_layernorm.weight"
                } else {
                    "self_attn.post_attention_norm.weight"
                }
            }
            "post_ffw_norm.weight" => "mlp.post_ffw_norm.weight",
            "ssm_in.weight" => "ssm.in_proj.weight",
            "ssm_out.weight" => "ssm.out_proj.weight",
            "ssm_conv1d.weight" => "ssm.conv1d.weight",
            "ssm_conv1d.bias" => "ssm.conv1d.bias",
            "ssm_dt.weight" => "ssm.dt_proj.weight",
            "ssm_dt.bias" => "ssm.dt_proj.bias",
            "ssm_a" => "ssm.A_log",
            // nemochonk names its tensors with the full suffix (llama.cpp
            // tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i)); qwen4exp files use
            // the bare name above
            "ssm_a.weight" => "ssm.A_log.weight",
            "exp_probs_b.bias" => "mlp.exp_probs_bias.weight",
            "ssm_norm.weight" => "ssm.norm.weight",
            "ssm_beta_alpha.weight" => "ssm.beta_alpha.weight",
            "ssm_ba.weight" => "ssm.beta_alpha.weight",
            "ssm_alpha.weight" => "ssm.alpha.weight",
            "ssm_beta.weight" => "ssm.beta.weight",
            // NemoChonk (llama.cpp nemochonk.cpp): the 3-stream wide-residual
            // tensors (hc_*), the latent-shortcut-MoE projections, and the
            // DSA lightning-indexer projection set. NOTE: nemochonk's
            // `ssm_a` rides the existing ssm.A_log mapping above but is a RAW
            // decay multiplier (g = softplus(alpha(x)+dt_b) * ssm_a), NOT an
            // A_log that takes softplus — nemochonk.rs applies the raw form.
            "hc_attn_read.weight" => "hc_attn_read.weight",
            "hc_attn_write.weight" => "hc_attn_write.weight",
            "hc_attn_mix.weight" => "hc_attn_mix.weight",
            "hc_ffn_read.weight" => "hc_ffn_read.weight",
            "hc_ffn_write.weight" => "hc_ffn_write.weight",
            "hc_ffn_mix.weight" => "hc_ffn_mix.weight",
            "hc_moe_read.weight" => "hc_moe_read.weight",
            "ffn_pre_exp_norm.weight" => "mlp.pre_exp_norm.weight",
            "ffn_latent_down.weight" => "mlp.latent_down.weight",
            "ffn_latent_up.weight" => "mlp.latent_up.weight",
            "ffn_routed_norm.weight" => "mlp.routed_norm.weight",
            "indexer.attn_q_b.weight" => "self_attn.indexer_attn_q_b.weight",
            "indexer.attn_k.weight" => "self_attn.indexer_attn_k.weight",
            "indexer.q_norm.weight" => "self_attn.indexer_q_norm.weight",
            "indexer.q_norm.bias" => "self_attn.indexer_q_norm.bias",
            "indexer.k_norm.weight" => "self_attn.indexer_k_norm.weight",
            "indexer.k_norm.bias" => "self_attn.indexer_k_norm.bias",
            "indexer.proj.weight" => "self_attn.indexer_proj.weight",
            // Qwen4 (qwen4exp): hyper-connection mixers, the merged
            // [qkv | z] GDN projection, the QSA indexer, the shared-expert
            // router and the PLE n-gram module.
            "hc_attn_norm.weight" => "hc_attn_norm.weight",
            "hc_attn_down.weight" => "hc_attn_down.weight",
            "hc_attn_up.weight" => "hc_attn_up.weight",
            "hc_attn_inject.weight" => "hc_attn_inject.weight",
            "hc_attn_down_inject.weight" => "hc_attn_down_inject.weight",
            "hc_ffn_norm.weight" => "hc_ffn_norm.weight",
            "hc_ffn_down.weight" => "hc_ffn_down.weight",
            "hc_ffn_up.weight" => "hc_ffn_up.weight",
            "hc_ffn_inject.weight" => "hc_ffn_inject.weight",
            "hc_ffn_down_inject.weight" => "hc_ffn_down_inject.weight",
            "attn_qkv_gate.weight" => "ssm.qkvz_proj.weight",
            "indexer.q_proj.weight" => "self_attn.indexer_q_proj.weight",
            "indexer.k_proj.weight" => "self_attn.indexer_k_proj.weight",
            "indexer.q_norm.weight" => "self_attn.indexer_q_norm.weight",
            "indexer.k_norm.weight" => "self_attn.indexer_k_norm.weight",
            "ffn_gate_inp_shexp.weight" => "mlp.gate_inp_shexp.weight",
            "ple_key.weight" => "ple.key.weight",
            "ple_value.weight" => "ple.value.weight",
            "ple_norm_key.weight" => "ple.norm_key.weight",
            "ple_norm_query.weight" => "ple.norm_query.weight",
            "ple_norm_conv.weight" => "ple.norm_conv.weight",
            "ple_conv1d.weight" => "ple.conv1d.weight",
            // deepseek2 MLA (llama.cpp deepseek2.cpp; the split k_b/v_b form
            // from fresh conversions -- the fused attn_kv_b of old GGUFs is
            // NOT supported, re-convert with a current llama.cpp)
            "attn_q_a.weight" => "self_attn.q_a_proj.weight",
            "attn_q_a_norm.weight" => "self_attn.q_a_layernorm.weight",
            "attn_q_b.weight" => "self_attn.q_b_proj.weight",
            "attn_kv_a_mqa.weight" => "self_attn.kv_a_proj_with_mqa.weight",
            "attn_kv_a_norm.weight" => "self_attn.kv_a_layernorm.weight",
            "attn_k_b.weight" => "self_attn.k_b_proj.weight",
            "attn_v_b.weight" => "self_attn.v_b_proj.weight",
            // deepseek2 MoE (router / shared experts / V3 selection bias)
            "ffn_gate_inp.weight" => "mlp.gate.weight",
            "ffn_gate_shexp.weight" => "mlp.shared_experts.gate_proj.weight",
            "ffn_up_shexp.weight" => "mlp.shared_experts.up_proj.weight",
            "ffn_down_shexp.weight" => "mlp.shared_experts.down_proj.weight",
            // Gemma-4 PLE per-layer tensors + the layer output scalar.
            // (These MUST stay ABOVE the `_` catch-all -- the mla merge
            // left them below it, silently dropping every PLE mapping and
            // breaking gemma-4 loading on main.)
            "inp_gate.weight" => "ple.inp_gate.weight",
            "proj.weight" => "ple.proj.weight",
            "post_norm.weight" => "ple.post_norm.weight",
            "layer_output_scale.weight" => "layer_output_scale.weight",
            "ffn_exp_probs_b.weight" => "mlp.exp_probs_bias.weight",
            _ => {
                // deepseek2 fused 3D expert tensors, pre-split by
                // split_fused_deepseek_exps into per-expert views named
                // ffn_{gate,up,down}_exps.{e}.weight
                if let Some(rest) = suffix.strip_suffix(".weight") {
                    if let Some((proj, e)) = rest.split_once("_exps.") {
                        let hf_proj = match proj {
                            "ffn_gate" => "gate_proj",
                            "ffn_up" => "up_proj",
                            "ffn_down" => "down_proj",
                            _ => return None,
                        };
                        if e.chars().all(|c| c.is_ascii_digit()) && !e.is_empty() {
                            return Some(format!(
                                "model.layers.{n}.mlp.experts.{e}.{hf_proj}.weight"
                            ));
                        }
                    }
                }
                return None;
            }
        };
        return Some(format!("model.layers.{n}.{hf_suffix}"));
    }

    None
}

impl GgufValue {
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            GgufValue::U32(v) => Some(*v),
            GgufValue::I32(v) => Some(*v as u32),
            GgufValue::U64(v) => Some(*v as u32),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            GgufValue::U64(v) => Some(*v),
            GgufValue::U32(v) => Some(*v as u64),
            GgufValue::I32(v) => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_string_array(&self) -> Option<Vec<&str>> {
        match self {
            GgufValue::Array(arr) => {
                let mut result = Vec::with_capacity(arr.len());
                for v in arr {
                    result.push(v.as_str()?);
                }
                Some(result)
            }
            _ => None,
        }
    }

    pub fn as_u32_array(&self) -> Option<Vec<u32>> {
        match self {
            GgufValue::Array(arr) => {
                let mut result = Vec::with_capacity(arr.len());
                for v in arr {
                    match v {
                        GgufValue::U32(x) => result.push(*x),
                        GgufValue::I32(x) => result.push(*x as u32),
                        GgufValue::U64(x) => result.push(*x as u32),
                        _ => return None,
                    }
                }
                Some(result)
            }
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            GgufValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Full-width integer array (PLE hash multipliers are 45-bit u64s;
    /// as_u32_array would truncate them).
    pub fn as_u64_array(&self) -> Option<Vec<u64>> {
        match self {
            GgufValue::Array(arr) => {
                let mut result = Vec::with_capacity(arr.len());
                for v in arr {
                    match v {
                        GgufValue::U64(x) => result.push(*x),
                        GgufValue::I64(x) => result.push(*x as u64),
                        GgufValue::U32(x) => result.push(*x as u64),
                        GgufValue::I32(x) => result.push(*x as u64),
                        _ => return None,
                    }
                }
                Some(result)
            }
            _ => None,
        }
    }

    pub fn as_i32_array(&self) -> Option<Vec<i32>> {
        match self {
            GgufValue::Array(arr) => {
                let mut result = Vec::with_capacity(arr.len());
                for v in arr {
                    match v {
                        GgufValue::I32(x) => result.push(*x),
                        GgufValue::U32(x) => result.push(*x as i32),
                        GgufValue::I64(x) => result.push(*x as i32),
                        GgufValue::U64(x) => result.push(*x as i32),
                        _ => return None,
                    }
                }
                Some(result)
            }
            _ => None,
        }
    }

    pub fn as_f32_array(&self) -> Option<Vec<f32>> {
        match self {
            GgufValue::Array(arr) => {
                let mut result = Vec::with_capacity(arr.len());
                for v in arr {
                    result.push(v.as_f32()?);
                }
                Some(result)
            }
            _ => None,
        }
    }

    fn as_f32(&self) -> Option<f32> {
        match self {
            GgufValue::F32(v) => Some(*v),
            GgufValue::F64(v) => Some(*v as f32),
            _ => None,
        }
    }
}

fn get_usize_from_meta(metadata: &HashMap<String, GgufValue>, suffix: &str) -> Option<usize> {
    let arch = metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("llama");
    let key = format!("{arch}.{suffix}");
    if let Some(val) = metadata.get(&key) {
        if let Some(n) = val.as_u64() {
            return Some(n as usize);
        }
    }
    None
}

fn detect_and_apply_hybrid_layers(
    config: &mut ModelConfig,
    tensor_names: &[&str],
    metadata: &HashMap<String, GgufValue>,
) {
    use crate::config::LayerKind;

    let arch = metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("llama");

    // Qwen4 sets layer_kinds (and the GDN geometry) in extract_config,
    // including the attention.recurrent_layers array form.
    if config.layer_kinds.is_some() {
        return;
    }

    // Primary detection: full_attention_interval metadata (Qwen3.5/3.6)
    let interval = metadata
        .get(&format!("{arch}.full_attention_interval"))
        .and_then(|v| v.as_u64())
        .or_else(|| {
            metadata
                .get("full_attention_interval")
                .and_then(|v| v.as_u64())
        });

    if let Some(interval) = interval {
        let interval = interval as usize;
        let mut kinds = Vec::with_capacity(config.num_layers);
        for layer in 0..config.num_layers {
            if (layer + 1) % interval == 0 {
                kinds.push(LayerKind::Attention);
            } else {
                kinds.push(LayerKind::DeltaNet);
            }
        }
        config.layer_kinds = Some(kinds);
    } else {
        // Fallback: scan tensor names for DeltaNet markers (ssm_alpha, ssm_ba, ssm_beta_alpha)
        let has_ssm = tensor_names.iter().any(|n| {
            n.contains("ssm_alpha")
                || n.contains("ssm.alpha")
                || n.contains("ssm_ba")
                || n.contains("ssm.beta_alpha")
                || n.contains("ssm_beta_alpha")
        });
        if !has_ssm {
            return;
        }

        let mut kinds = Vec::with_capacity(config.num_layers);
        for layer in 0..config.num_layers {
            let markers = [
                format!("blk.{layer}.ssm_alpha.weight"),
                format!("blk.{layer}.ssm_ba.weight"),
                format!("blk.{layer}.ssm_beta_alpha.weight"),
                format!("model.layers.{layer}.ssm.alpha.weight"),
                format!("model.layers.{layer}.ssm.beta_alpha.weight"),
            ];
            let has_ssm_layer = tensor_names.iter().any(|n| markers.iter().any(|m| n == m));

            if has_ssm_layer {
                kinds.push(LayerKind::DeltaNet);
            } else {
                kinds.push(LayerKind::Attention);
            }
        }

        if kinds.iter().all(|k| *k == LayerKind::Attention) {
            return;
        }
        config.layer_kinds = Some(kinds);
    }

    // SSM dimensions from metadata
    config.deltanet_num_heads = metadata
        .get(&format!("{arch}.ssm.time_step_rank"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .or(Some(config.num_kv_heads));

    config.deltanet_head_dim = metadata
        .get(&format!("{arch}.ssm.state_size"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .or(Some(config.head_dim));

    config.ssm_a = metadata
        .get(&format!("{arch}.ssm.time_step_a"))
        .and_then(|v| v.as_f32())
        .or_else(|| metadata.get("ssm.time_step_a").and_then(|v| v.as_f32()));
}

/// Parse prism.hadamard.* metadata (PrismML Bonsai 2) into the activation
/// runtime. Weight names are GGUF names -- mapped to tempura HF-style names.
fn build_hadamard_runtime(
    metadata: &HashMap<String, GgufValue>,
    config: &ModelConfig,
) -> Option<crate::hadamard::HadamardRuntime> {
    if metadata.get("prism.hadamard.version").is_none() {
        return None;
    }
    let arch = metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("llama");
    let block_size = metadata
        .get("prism.hadamard.block_size")
        .and_then(|v| v.as_u64())
        .unwrap_or(1024) as usize;
    let transform = metadata
        .get("prism.hadamard.transform")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let axis = metadata
        .get("prism.hadamard.axis")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let sign_mode = metadata
        .get("prism.hadamard.sign_mode")
        .and_then(|v| v.as_str())
        .unwrap_or("identity");
    assert_eq!(
        transform, "normalized-sylvester-walsh-hadamard",
        "unsupported prism.hadamard.transform: {transform}"
    );
    assert_eq!(
        axis, "input-last-dimension",
        "unsupported prism.hadamard.axis: {axis}"
    );
    assert!(
        block_size.is_power_of_two(),
        "bad prism.hadamard.block_size"
    );

    let mut signs = std::collections::HashMap::new();
    if sign_mode == "explicit" {
        let widths = metadata
            .get("prism.hadamard.sign_widths")
            .and_then(|v| v.as_u32_array())
            .unwrap_or_default();
        let values = metadata
            .get("prism.hadamard.sign_values")
            .and_then(|v| v.as_i32_array())
            .unwrap_or_default();
        let mut off = 0usize;
        for &w in &widths {
            let w = w as usize;
            assert!(off + w <= values.len(), "prism.hadamard sign overflow");
            let vec: Vec<f32> = values[off..off + w].iter().map(|&v| v as f32).collect();
            signs.insert(w, vec);
            off += w;
        }
    }

    let weight_names = metadata
        .get("prism.hadamard.weight_names")
        .and_then(|v| v.as_string_array())
        .unwrap_or_default();
    let folded: std::collections::HashSet<String> = weight_names
        .iter()
        .map(|n| map_gguf_name(n, arch).unwrap_or_else(|| (*n).to_string()))
        .collect();

    let inverse = metadata
        .get("prism.hadamard.inverse_weight_names")
        .and_then(|v| v.as_string_array())
        .unwrap_or_default()
        .iter()
        .map(|n| map_gguf_name(n, arch).unwrap_or_else(|| (*n).to_string()))
        .collect();

    // GDN v-head permutation geometry: hd = ssm.state_size,
    // n_k = ssm.group_count, rep = time_step_rank / group_count
    let gdn_v_grouped = if metadata
        .get("prism.hadamard.gdn_v_grouped")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        let hd = metadata
            .get(&format!("{arch}.ssm.state_size"))
            .and_then(|v| v.as_u64())
            .unwrap_or(128) as usize;
        let nk = metadata
            .get(&format!("{arch}.ssm.group_count"))
            .and_then(|v| v.as_u64())
            .unwrap_or(16) as usize;
        let dt_rank = metadata
            .get(&format!("{arch}.ssm.time_step_rank"))
            .and_then(|v| v.as_u64())
            .unwrap_or(48) as usize;
        assert!(dt_rank % nk == 0);
        Some((hd, nk, dt_rank / nk))
    } else {
        None
    };

    // Version 2 (tied output): no output.weight in weight_names -- the
    // lm_head IS the latent token embedding; the forward transform applies
    // to the final hidden before the lm_head matmul (llama.cpp
    // load_hparams_hadamard ties token_embd into weight_blocks).
    let mut folded = folded;
    if metadata
        .get("prism.hadamard.tied_output")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        folded.insert("lm_head.weight".to_string());
    }

    Some(crate::hadamard::HadamardRuntime {
        block_size,
        signs,
        folded,
        inverse,
        gdn_v_grouped,
    })
}

pub fn extract_config(metadata: &HashMap<String, GgufValue>) -> Result<ModelConfig, LoadError> {
    let arch = metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("llama");

    let get_usize = |suffix: &str| -> Option<usize> {
        let key = format!("{arch}.{suffix}");
        if let Some(val) = metadata.get(&key) {
            if let Some(n) = val.as_u64() {
                return Some(n as usize);
            }
            if let Some(n) = val.as_u32() {
                return Some(n as usize);
            }
        }
        let general_key = format!("general.{suffix}");
        if let Some(val) = metadata.get(&general_key) {
            if let Some(n) = val.as_u64() {
                return Some(n as usize);
            }
            if let Some(n) = val.as_u32() {
                return Some(n as usize);
            }
        }
        None
    };

    // MatMul-free LM (tempura#62 T1): a dedicated parse arm, taken BEFORE
    // the transformer keys — the file carries NO attention.* KVs, so the
    // common path would fail on `attention.head_count`. The dashi M2
    // contract (dashi #4 issuecomment-8290275000) pins: the dims, one EPS
    // governing ALL RMSNorms (block norms + the per-projection BitLinear
    // gains), and `mixer.initial_state = "zeros"` (h_{-1} = 0). The two
    // silent-corruption points the exporter pins ABSENT, the loader
    // refuses PRESENT: zero `llama.*` KVs, zero `rope.*` KVs (the state
    // carries position implicitly — nothing to inherit a rotation from).
    if arch == "matmulfree" {
        return extract_matmulfree_config(metadata);
    }

    let hidden_size = get_usize("embedding_length")
        .ok_or_else(|| LoadError::GgufParse("missing embedding_length in metadata".into()))?;

    // Gemma-4 use_double_wide_mlp ships feed_forward_length as a per-layer
    // ARRAY (KV-shared layers run 2x). Everything else is a scalar.
    let gemma4_ffn_sizes: Option<Vec<usize>> = metadata
        .get(&format!("{arch}.feed_forward_length"))
        .and_then(|v| v.as_u32_array())
        .filter(|_| arch == "gemma4")
        .map(|arr| arr.into_iter().map(|v| v as usize).collect());

    let intermediate_size = get_usize("feed_forward_length")
        .or_else(|| gemma4_ffn_sizes.as_ref().and_then(|a| a.first().copied()))
        // nemochonk ships feed_forward_length as a per-block ARRAY (dense
        // blocks 12288, others 0) — take the first nonzero (informational
        // only; the forward reads the per-block sizes from NemoChonkExtras)
        .or_else(|| {
            if arch == "nemochonk" {
                metadata
                    .get(&format!("{arch}.feed_forward_length"))
                    .and_then(|v| v.as_u32_array())
                    .and_then(|a| a.iter().find(|v| **v > 0).map(|v| *v as usize))
            } else {
                None
            }
        })
        // all-MoE models (qwen4: every layer routed) carry only the
        // expert sizes -- llama.cpp n_ff falls back the same way
        .or_else(|| get_usize("expert_feed_forward_length"))
        .or_else(|| get_usize("expert_shared_feed_forward_length"))
        .ok_or_else(|| LoadError::GgufParse("missing feed_forward_length in metadata".into()))?;

    let num_attention_heads = get_usize("attention.head_count")
        .ok_or_else(|| LoadError::GgufParse("missing attention.head_count in metadata".into()))?;

    let num_kv_heads = get_usize("attention.head_count_kv")
        .or_else(|| {
            // Gemma-4 can ship head_count_kv as a per-layer array (SWA vs
            // full layers) -- take the first value. (Arch-gated: nemochonk's
            // per-block array starts at a GDP block whose kv count is 0 —
            // ungated, this arm zeroed num_kv_heads and the KV cache sized
            // to nothing.)
            if arch == "gemma4" {
                metadata
                    .get(&format!("{arch}.attention.head_count_kv"))
                    .and_then(|v| v.as_u32_array())
                    .and_then(|arr| arr.first().map(|v| *v as usize))
            } else {
                None
            }
        })
        // nemochonk: the per-block array is 0 for GDP blocks (no KV) and 1
        // for the sparse-MQA blocks — the MQA head count is the MAX.
        .or_else(|| {
            if arch == "nemochonk" {
                metadata
                    .get(&format!("{arch}.attention.head_count_kv"))
                    .and_then(|v| v.as_u32_array())
                    .and_then(|a| a.iter().max().map(|v| *v as usize))
            } else {
                None
            }
        })
        .unwrap_or(num_attention_heads);

    let num_layers = get_usize("block_count")
        .ok_or_else(|| LoadError::GgufParse("missing block_count in metadata".into()))?;

    let vocab_size = get_usize("vocab_size").unwrap_or(32000);

    let max_seq_len = get_usize("context_length").unwrap_or(4096);

    let rope_theta = metadata
        .get(&format!("{arch}.rope.freq_base"))
        .and_then(|v| v.as_f32())
        .unwrap_or(10000.0);

    // Gemma-3/4: local (SWA-layer) rope base -- llama.cpp
    // {arch}.rope.freq_base_swa, DEFAULTING to 10000 when the key is
    // absent (llama-hparams rope_freq_base_train_swa = 10000.0f; the
    // official gemma-3 GGUFs do not carry the key).
    let rope_theta_swa = if arch == "gemma3" || arch == "llama4" || arch == "gemma4" {
        Some(
            metadata
                .get(&format!("{arch}.rope.freq_base_swa"))
                .and_then(|v| v.as_f32())
                .unwrap_or(10000.0),
        )
    } else {
        None
    };

    // Gemma-3 / Llama-4 interleaved attention pattern (GGUF
    // {arch}.attention.sliding_window_pattern; gemma3: 6, llama4: 4 --
    // llama.cpp's load_swa_pattern defaults when the key/array is
    // absent).
    let sliding_window_pattern = get_usize("attention.sliding_window_pattern").or(match arch {
        "gemma3" => Some(6),
        "llama4" => Some(4),
        _ => None,
    });

    let layer_norm_eps = metadata
        .get(&format!("{arch}.attention.layer_norm_rms_epsilon"))
        .and_then(|v| v.as_f32())
        .unwrap_or(1e-5);

    let head_dim = get_usize("attention.key_length").unwrap_or(hidden_size / num_attention_heads);

    // deepseek2 (MLA): force the MQA-shaped latent cache -- 1 kv "head" of
    // width kv_lora_rank + qk_rope (the GGUF attention.key_length already IS
    // the latent width: the convert script writes key_length = kv_lora +
    // qk_rope). head_count_kv is whatever the HF config said -- irrelevant,
    // the absorbed path attends over one shared latent per token.
    let mut num_kv_heads = num_kv_heads;
    let mut mla: Option<crate::config::MlaConfig> = None;
    let mut deepseek_moe: Option<crate::config::DeepSeekMoeConfig> = None;
    if matches!(arch, "qwen4exp" | "qwen4") && get_usize("expert_count").unwrap_or(0) > 0 {
        // qwen4 MoE shape for moe_ffn's width fallback (softmax gating,
        // norm weights, sigmoid-gated shared expert handled by the qwen4
        // forward itself; unsloth UD quants mix Q4K/Q5K/Q8_0/IQ* per layer,
        // so the expert width cannot always be derived from the tensor
        // accessor)
        deepseek_moe = Some(crate::config::DeepSeekMoeConfig {
            expert_intermediate_size: get_usize("expert_feed_forward_length")
                .unwrap_or(intermediate_size),
            n_shared_experts: 1,
            leading_dense_layers: 0,
            sigmoid_gating: false,
            weights_norm: true,
            routed_scaling_factor: metadata
                .get(&format!("{arch}.expert_weights_scale"))
                .and_then(|v| v.as_f32()),
        });
    }
    if matches!(arch, "deepseek2" | "deepseek2-ocr" | "kimi_k2") {
        let kv_lora_rank = get_usize("attention.kv_lora_rank").ok_or_else(|| {
            LoadError::GgufParse("missing attention.kv_lora_rank (deepseek2 MLA)".into())
        })?;
        let qk_rope = get_usize("rope.dimension_count")
            .ok_or_else(|| LoadError::GgufParse("missing rope.dimension_count".into()))?;
        // key_length_mla = qk_nope + qk_rope (per-head q width)
        let q_head_dim = get_usize("attention.key_length_mla").unwrap_or(192);
        let qk_nope = q_head_dim - qk_rope;
        let v_head_dim = get_usize("attention.value_length_mla").unwrap_or(128);
        let q_lora_rank = get_usize("attention.q_lora_rank").unwrap_or(0);
        // llama.cpp TAG_DEEPSEEK2_YARN_LOG_MUL_FIX: the convert script writes
        // 0.1 * mscale_all_dim; the loader divides it back out.
        let yarn_log_mul = metadata
            .get(&format!("{arch}.rope.scaling.yarn_log_multiplier"))
            .and_then(|v| v.as_f32())
            .map(|v| v / 0.1)
            .unwrap_or(1.0);
        mla = Some(crate::config::MlaConfig {
            q_lora_rank,
            kv_lora_rank,
            qk_rope_head_dim: qk_rope,
            qk_nope_head_dim: qk_nope,
            v_head_dim,
            q_head_dim,
            yarn_log_mul,
        });
        num_kv_heads = 1;
        if get_usize("expert_count").unwrap_or(0) > 0 {
            deepseek_moe = Some(crate::config::DeepSeekMoeConfig {
                expert_intermediate_size: get_usize("expert_feed_forward_length")
                    .unwrap_or(intermediate_size),
                n_shared_experts: get_usize("expert_shared_count").unwrap_or(0),
                leading_dense_layers: get_usize("leading_dense_block_count").unwrap_or(0),
                sigmoid_gating: metadata
                    .get(&format!("{arch}.expert_gating_func"))
                    .and_then(|v| v.as_str())
                    .map(|s| s == "sigmoid")
                    .unwrap_or(false),
                weights_norm: metadata
                    .get(&format!("{arch}.expert_weights_norm"))
                    .and_then(|v| match v {
                        GgufValue::Bool(b) => Some(*b),
                        _ => None,
                    })
                    .unwrap_or(false),
                routed_scaling_factor: metadata
                    .get(&format!("{arch}.expert_weights_scale"))
                    .and_then(|v| v.as_f32()),
            });
        }
    }
    // Gemma-3 query pre-attention scale: llama.cpp derives 1/sqrt(hidden/
    // heads) for the 27B (62 layers) and 1/sqrt(head_dim) otherwise.
    // Gemma-4: NO pre-attention scaling (self.scaling = 1.0).
    let attn_scale_denominator = if arch == "gemma4" {
        Some(1.0)
    } else if arch == "gemma3" {
        Some(if num_layers == 62 {
            hidden_size as f32 / num_attention_heads as f32
        } else {
            head_dim as f32
        })
    } else {
        None
    };
    let is_bitnet = arch.contains("bitnet");

    let file_type = metadata.get("general.file_type").and_then(|v| v.as_u32());
    let quantization = if is_bitnet {
        Some(QuantConfig {
            format: crate::config::QuantFormat::Tq2,
            bits: 2,
            group_size: 256,
            symmetric: true,
        })
    } else {
        file_type.and_then(|ft| match ft {
            0 | 1 => None,
            2 | 3 => Some(QuantConfig::gguf(4)),
            7 => Some(QuantConfig::gguf(8)),
            _ => Some(QuantConfig::gguf(4)),
        })
    };

    let hidden_act = if is_bitnet {
        crate::config::HiddenAct::SquaredRelu
    } else {
        match arch {
            "gpt2" | "gptj" | "gptneox" | "starcoder" | "refact" => crate::config::HiddenAct::Gelu,
            // phi3: llama.cpp master uses LLM_FFN_SWIGLU (silu-gated) for the
            // fused gate_up FFN; Phi-3.5-mini's config.json confirms silu
            // (original Phi-3-mini was gelu_new, but llama.cpp is the
            // reference and treats all phi3 as swiglu).
            "phi3" => crate::config::HiddenAct::SiluGate,
            "phi2" | "phimoe" => crate::config::HiddenAct::Gelu,
            "gemma" | "gemma2" | "gemma3" | "gemma4" => crate::config::HiddenAct::GeGLU,
            "falcon" | "mpt" => crate::config::HiddenAct::Gelu,
            _ => crate::config::HiddenAct::SiluGate,
        }
    };

    // RoPE pairing per GGUF architecture, matching llama.cpp's
    // llama_model_rope_type() table (src/llama-model.cpp). The GGUF
    // converter permutes Q/K weight rows into adjacent-pair order for
    // NORM-rope arches and leaves split-half order for NEOX arches --
    // reading permuted weights with split-half RoPE (the old default)
    // silently destroys positional information: logits match the reference
    // at 1-2 tokens but diverge progressively with distance (found
    // 2026-10-30 via the llama.cpp K-cache diff; Llama-3.1 WikiText-2 ppl
    // was 640 vs llama.cpp's 7.1).
    // NORM (adjacent pairs (2i, 2i+1)): llama, llama4, baichuan, internlm2,
    //   minicpm, xverse, command-r, cohere2, olmo, arctic, deepseek,
    //   deepseek2, chatglm, glm4, granite, smollm3, ernie4.5, mistral3/4.
    // NEOX (split pairs (i, i+n/2)): qwen*, phi*, gemma*, falcon, gptneox,
    //   starcoder2, olmo2, plamo, stablelm, bitnet (also forced below).
    // Qwen3.5/3.6/3.8 use IMROPE -- llama.cpp runs it through the SAME
    // split-half rotate_pairs as NEOX (ggml-cpu/ops.cpp: MROPE|IMROPE ->
    // rotate_pairs(n_dims, n_dims/2)) over the first rope.dimension_count
    // channels, rest passed through (verified against llama.cpp 786da859,
    // Qwen3.8-27B, 2026-11-28: the old "adjacent-pair" note was wrong --
    // one of the reasons the first hybrid attempt failed).
    let rope_type = if matches!(
        arch,
        "llama"
            | "llama4"
            | "baichuan"
            | "internlm2"
            | "minicpm"
            | "xverse"
            | "command-r"
            | "cohere2"
            | "olmo"
            | "arctic"
            | "deepseek"
            | "deepseek2"
            | "chatglm"
            | "glm4"
            | "granite"
            | "smollm3"
            | "ernie45"
            | "ernie45moe"
            | "mistral3"
            | "mistral4"
    ) {
        crate::config::RopeType::Norm
    } else {
        crate::config::RopeType::Neox
    };

    let architecture = crate::config::Architecture::from_gguf_name(arch);

    // Gemma-4 extras (llama.cpp src/models/gemma4.cpp + conversion/gemma.py
    // Gemma4Model.set_gguf_parameters):
    // - attention.sliding_window_pattern as a per-layer ARRAY (1 = SWA),
    // - attention.key_length_swa = SWA head dim (key_length = full),
    // - attention.shared_kv_layers,
    // - embedding_length_per_layer_input = PLE dim (0 = none),
    // - per-layer feed_forward_length array (double-wide MLP),
    // - full layers rotate only the pairs with ~1.0 factors in the
    //   rope_freqs tensor (rot_pairs_full, patched in after tensor parse).
    let gemma4 = if arch == "gemma4" {
        let num_layers_l = num_layers;
        let swa_pattern: Vec<bool> = metadata
            .get(&format!("{arch}.attention.sliding_window_pattern"))
            .and_then(|v| v.as_u32_array())
            .map(|arr| arr.iter().map(|v| *v != 0).collect())
            .unwrap_or_else(|| (0..num_layers_l).map(|il| il % 5 != 4).collect());
        let head_dim_swa = get_usize("attention.key_length_swa").unwrap_or(head_dim);
        let kv_shared_layers = get_usize("attention.shared_kv_layers").unwrap_or(0);
        let ple_dim = get_usize("embedding_length_per_layer_input").unwrap_or(0);
        let ffn_sizes = gemma4_ffn_sizes.unwrap_or_else(|| vec![intermediate_size; num_layers_l]);
        Some(crate::config::Gemma4Extras {
            swa_pattern,
            head_dim_swa,
            head_dim_full: head_dim,
            rot_pairs_full: head_dim / 2,
            kv_shared_layers,
            ple_dim,
            ffn_sizes,
        })
    } else {
        None
    };

    // Qwen4 extras (llama.cpp src/models/qwen4exp.cpp load_arch_hparams).
    // The GGUF arch name is "qwen4exp" (Qwen3.8-Flash-Next AND Qwen4 share
    // it; llama.cpp PR #33626 maps Qwen4* HF classes onto the same
    // converter).
    let qwen4: Option<crate::config::Qwen4Extras> = if matches!(arch, "qwen4exp" | "qwen4") {
        let hc = get_usize("hyper_connection.count").unwrap_or(4);
        let hc_low_rank = get_usize("hyper_connection.low_rank").unwrap_or(256);
        let indexer_n_heads = get_usize("attention.indexer.head_count").unwrap_or(4);
        let indexer_head_dim = get_usize("attention.indexer.key_length").unwrap_or(128);
        let indexer_top_k = get_usize("attention.indexer.top_k").unwrap_or(2048);
        let kpool = metadata
            .get(&format!("{arch}.attention.compress_ratios"))
            .and_then(|v| v.as_u32_array())
            .and_then(|a| a.iter().find(|r| **r > 0).map(|r| *r as usize))
            .unwrap_or(4);
        let mut rope_sections = [0u32; 4];
        if let Some(sections) = metadata
            .get(&format!("{arch}.rope.dimension_sections"))
            .and_then(|v| v.as_u32_array())
        {
            for (i, s) in sections.iter().take(4).enumerate() {
                rope_sections[i] = *s;
            }
        }
        let mtp_layers = get_usize("nextn_predict_layers").unwrap_or(0);

        // PLE n-gram hash embedding: {arch}.ple.layers is 0-BASED (the
        // converter already subtracts 1 from HF's 1-based ple_layer_ids).
        let ple_layers: Vec<usize> = metadata
            .get(&format!("{arch}.ple.layers"))
            .and_then(|v| v.as_u32_array())
            .map(|a| a.iter().map(|v| *v as usize).collect())
            .unwrap_or_default();
        let ple = if ple_layers.len() == 1 {
            let ngram_size = get_usize("ple.ngram_size").unwrap_or(3);
            let heads_per_ngram = get_usize("ple.heads_per_ngram").unwrap_or(8);
            let conv_kernel = get_usize("ple.conv_kernel").ok_or_else(|| {
                LoadError::GgufParse("missing ple.conv_kernel (qwen4 PLE)".into())
            })?;
            let eos_token = get_usize("ple.eos_token_id").unwrap_or(0) as u32;
            let image_token = get_usize("ple.image_token_id").map(|v| v as u32);
            let head_dim = get_usize("embedding_length_per_layer").unwrap_or_else(|| {
                // ple_head_dim * n_heads must equal n_embd; the row dim is
                // the table's width.
                hidden_size / ((ngram_size - 1) * heads_per_ngram)
            });
            let multipliers = metadata
                .get(&format!("{arch}.ple.layer_multipliers"))
                .and_then(|v| v.as_u64_array())
                .ok_or_else(|| {
                    LoadError::GgufParse("missing ple.layer_multipliers (qwen4 PLE)".into())
                })?;
            let head_offsets = metadata
                .get(&format!("{arch}.ple.head_offsets"))
                .and_then(|v| v.as_u64_array())
                .ok_or_else(|| {
                    LoadError::GgufParse("missing ple.head_offsets (qwen4 PLE)".into())
                })?;
            let head_vocab_sizes = metadata
                .get(&format!("{arch}.ple.head_vocab_sizes"))
                .and_then(|v| v.as_u64_array())
                .ok_or_else(|| {
                    LoadError::GgufParse("missing ple.head_vocab_sizes (qwen4 PLE)".into())
                })?;
            Some(crate::config::Qwen4Ple {
                layer: ple_layers[0],
                ngram_size,
                heads_per_ngram,
                conv_kernel,
                eos_token,
                image_token,
                head_dim,
                n_heads: (ngram_size - 1) * heads_per_ngram,
                multipliers,
                head_offsets,
                head_vocab_sizes,
            })
        } else {
            if !ple_layers.is_empty() {
                return Err(LoadError::GgufParse(
                    "qwen4: only one PLE layer is supported".into(),
                ));
            }
            None
        };

        Some(crate::config::Qwen4Extras {
            hc,
            hc_low_rank,
            indexer_n_heads,
            indexer_head_dim,
            indexer_top_k,
            kpool,
            // qwen4exp build_norm_gated: sigmoid output gate, not silu (the
            // one numerical delta from qwen35's GDN).
            gdn_sigmoid_z: true,
            rope_sections,
            mtp_layers,
            ple,
        })
    } else {
        None
    };

    // Qwen4 layer kinds: attention.recurrent_layers array (1/true = GDN),
    // or full_attention_interval (default 4, qwen4exp.cpp), 1-based from
    // the end like qwen35: layer i is attention iff (i+1) % interval == 0.
    let qwen4_layer_kinds: Option<Vec<crate::config::LayerKind>> = if qwen4.is_some() {
        let recr_bool: Option<Vec<bool>> = metadata
            .get(&format!("{arch}.attention.recurrent_layers"))
            .and_then(|v| match v {
                GgufValue::Array(arr) => {
                    let mut out = Vec::with_capacity(arr.len());
                    for item in arr {
                        match item {
                            GgufValue::Bool(b) => out.push(*b),
                            GgufValue::U32(x) => out.push(*x != 0),
                            GgufValue::I32(x) => out.push(*x != 0),
                            GgufValue::U64(x) => out.push(*x != 0),
                            GgufValue::I64(x) => out.push(*x != 0),
                            _ => return None,
                        }
                    }
                    Some(out)
                }
                _ => None,
            });
        Some(
            (0..num_layers)
                .map(|l| {
                    let is_recr = match &recr_bool {
                        Some(a) => a.get(l).map(|v| *v).unwrap_or(false),
                        None => (l + 1) % 4 != 0,
                    };
                    if is_recr {
                        crate::config::LayerKind::DeltaNet
                    } else {
                        crate::config::LayerKind::Attention
                    }
                })
                .collect(),
        )
    } else {
        None
    };

    // NemoChonk extras (llama.cpp src/models/nemochonk.cpp load_arch_hparams
    // — the keys as emitted by the official ggml-org convert; verified
    // against the MXFP4_MOE GGUF's 54-KV header). householder=3 and
    // relu_clamp=16 are HARDCODED in llama.cpp's nemochonk (not GGUF keys).
    let nemochonk: Option<crate::config::NemoChonkExtras> = if arch == "nemochonk" {
        let get_f32 = |suffix: &str| -> Option<f32> {
            metadata
                .get(&format!("{arch}.{suffix}"))
                .and_then(|v| v.as_f32())
        };
        let ffn_len: Vec<usize> = metadata
            .get(&format!("{arch}.feed_forward_length"))
            .and_then(|v| v.as_u32_array())
            .map(|a| a.iter().map(|v| *v as usize).collect())
            .ok_or_else(|| {
                LoadError::GgufParse("missing nemochonk.feed_forward_length array".into())
            })?;
        let ffn_exp_len: Vec<usize> = metadata
            .get(&format!("{arch}.expert_feed_forward_length"))
            .and_then(|v| v.as_u32_array())
            .map(|a| a.iter().map(|v| *v as usize).collect())
            .ok_or_else(|| {
                LoadError::GgufParse("missing nemochonk.expert_feed_forward_length array".into())
            })?;
        let kv_heads: Vec<u32> = metadata
            .get(&format!("{arch}.attention.head_count_kv"))
            .and_then(|v| v.as_u32_array())
            .ok_or_else(|| {
                LoadError::GgufParse(
                    "missing nemochonk.attention.head_count_kv per-layer array".into(),
                )
            })?;
        let bias_space = metadata
            .get(&format!("{arch}.router_bias_space"))
            .and_then(|v| v.as_str())
            .ok_or_else(|| LoadError::GgufParse("missing nemochonk.router_bias_space".into()))?;
        if bias_space != "score" && bias_space != "logit" {
            return Err(LoadError::GgufParse(format!(
                "unsupported nemochonk.router_bias_space: {bias_space}"
            )));
        }
        Some(crate::config::NemoChonkExtras {
            hc: get_usize("hyper_connection.count").unwrap_or(3),
            gdp_groups: get_usize("ssm.group_count")
                .ok_or_else(|| LoadError::GgufParse("missing nemochonk.ssm.group_count".into()))?,
            gdp_state: get_usize("ssm.state_size")
                .ok_or_else(|| LoadError::GgufParse("missing nemochonk.ssm.state_size".into()))?,
            gdp_inner: get_usize("ssm.inner_size")
                .ok_or_else(|| LoadError::GgufParse("missing nemochonk.ssm.inner_size".into()))?,
            gdp_conv: get_usize("ssm.conv_kernel")
                .ok_or_else(|| LoadError::GgufParse("missing nemochonk.ssm.conv_kernel".into()))?,
            gdp_householder: 3,
            gdp_dt_rank: get_usize("ssm.time_step_rank").unwrap_or(0),
            mqa_heads: get_usize("attention.head_count").ok_or_else(|| {
                LoadError::GgufParse("missing nemochonk.attention.head_count".into())
            })?,
            mqa_head_dim: get_usize("attention.key_length").ok_or_else(|| {
                LoadError::GgufParse("missing nemochonk.attention.key_length".into())
            })?,
            idx_heads: get_usize("attention.indexer.head_count").unwrap_or(0),
            idx_head_dim: get_usize("attention.indexer.key_length").unwrap_or(0),
            idx_top_k: get_usize("attention.indexer.top_k").unwrap_or(0),
            norm_eps: get_f32("attention.layer_norm_epsilon").unwrap_or(1e-5),
            rms_eps: get_f32("attention.layer_norm_rms_epsilon").ok_or_else(|| {
                LoadError::GgufParse("missing nemochonk.attention.layer_norm_rms_epsilon".into())
            })?,
            n_experts: get_usize("expert_count").unwrap_or(0),
            n_experts_used: get_usize("expert_used_count").unwrap_or(0),
            n_experts_shared: get_usize("expert_shared_count").unwrap_or(0),
            moe_latent: get_usize("moe_latent_size").unwrap_or(0),
            routed_scale: get_f32("expert_weights_scale").unwrap_or(1.0),
            weights_norm: metadata
                .get(&format!("{arch}.expert_weights_norm"))
                .and_then(|v| match v {
                    GgufValue::Bool(b) => Some(*b),
                    _ => None,
                })
                .unwrap_or(false),
            router_bias_on_logits: bias_space == "logit",
            relu_clamp: 16.0,
            ffn_len,
            ffn_exp_len,
        })
        .map(|nx| {
            // llama.cpp validation invariants (load_arch_hparams), fail-closed
            let _ = &kv_heads;
            assert_eq!(
                nx.gdp_dt_rank, nx.gdp_groups,
                "nemochonk: ssm.time_step_rank must equal group_count"
            );
            assert_eq!(
                nx.gdp_inner,
                64 * nx.gdp_groups,
                "nemochonk: ssm.inner_size must be 64*group_count"
            );
            assert_eq!(nx.gdp_conv, 4, "nemochonk: ssm.conv_kernel must be 4");
            assert_eq!(nx.hc, 3, "nemochonk: hyper_connection.count must be 3");
            assert_eq!(
                nx.n_experts_shared, 1,
                "nemochonk: expert_shared_count must be 1"
            );
            assert!(nx.idx_top_k > 0, "nemochonk: indexer.top_k must be nonzero");
            assert!(
                nx.moe_latent > 0,
                "nemochonk: moe_latent_size must be nonzero"
            );
            nx
        })
    } else {
        None
    };

    // NemoChonk layer kinds from the per-layer KV-head array: kv=0 -> GDP
    // (recurrent), kv=1 -> sparse MQA. Also sized for DeltaNetState.
    let nemochonk_layer_kinds: Option<Vec<crate::config::LayerKind>> = if nemochonk.is_some() {
        let kv_heads: Vec<bool> = metadata
            .get(&format!("{arch}.attention.head_count_kv"))
            .and_then(|v| v.as_u32_array())
            .map(|a| a.iter().map(|v| *v != 0).collect())
            .unwrap_or_default();
        Some(
            (0..num_layers)
                .map(|l| {
                    if kv_heads.get(l).copied().unwrap_or(false) {
                        crate::config::LayerKind::Attention
                    } else {
                        crate::config::LayerKind::DeltaNet
                    }
                })
                .collect(),
        )
    } else {
        None
    };

    Ok(ModelConfig {
        hidden_size,
        intermediate_size,
        num_attention_heads,
        num_kv_heads,
        num_layers,
        vocab_size,
        max_seq_len,
        head_dim,
        rope_theta,
        layer_norm_eps,
        tensor_parallel_size: 1,
        quantization,
        w4a16: None,
        use_qk_norm: false,
        // llama.cpp stores KV cache in F16 for all models; enable for Q4K/Q6K (LLaMA/Qwen).
        // Use F32 for BitNet (SquaredRelu) since KvCache::new handles that separately.
        use_f16_kv: matches!(
            hidden_act,
            crate::config::HiddenAct::SiluGate
                | crate::config::HiddenAct::Gelu
                | crate::config::HiddenAct::GeluQuick
                | crate::config::HiddenAct::GeGLU
        ),
        // .filter: a GGUF carrying sliding_window=0 means "no window"
        // (llama.cpp's n_swa>0 guard, PR #13676) -- Some(0) would reach
        // the kernels as a window that masks the query's own position
        // (kv_start = kv_len - 0) and NaN the softmax (#27).
        sliding_window: get_usize("attention.sliding_window").filter(|w| *w > 0),
        sliding_window_pattern,
        rope_theta_swa,
        attn_scale_denominator,
        no_rope_layer_step: if arch == "llama4" { Some(4) } else { None },
        hidden_act,
        rope_type,
        architecture,
        n_experts: get_usize("expert_count").unwrap_or(0),
        n_experts_used: get_usize("expert_used_count").unwrap_or(0),
        use_layernorm: matches!(
            architecture,
            crate::config::Architecture::Falcon
                | crate::config::Architecture::Mpt
                | crate::config::Architecture::Phi
        ),
        use_alibi: matches!(architecture, crate::config::Architecture::Mpt),
        alibi_max_bias: if matches!(architecture, crate::config::Architecture::Mpt) {
            metadata
                .get(&format!("{arch}.attention.alibi_bias_max"))
                .and_then(|v| v.as_f32())
                .unwrap_or(8.0)
        } else {
            0.0
        },
        // phi2 is parallel attn+FFN; phi3/phimoe switched to SEQUENTIAL
        // (llama.cpp models/phi3.cpp: attn -> residual -> ffn_norm -> FFN ->
        // residual). The parallel flag here previously covered all of Phi --
        // wrong for phi3 and the source of Phi-3.5's constant-logits failure
        // (the FFN read the attention branch's norm output).
        parallel_attn_ffn: if matches!(arch, "phi3" | "phimoe") {
            false
        } else {
            matches!(architecture, crate::config::Architecture::Phi)
                || metadata
                    .get(&format!("{arch}.attention.use_parallel_residual"))
                    .and_then(|v| match v {
                        GgufValue::Bool(b) => Some(*b),
                        _ => None,
                    })
                    .unwrap_or(false)
        },
        // The GGUF converter (conversion/gemma.py modify_tensors) bakes the
        // Gemma (1 + w) offset into every norm.weight at conversion time --
        // llama.cpp's runtime applies plain rms_norm x weight. Adding 1
        // again here would double the offset (found via Gemma-2-9B, 2026-11-
        // 09: 17-token probe corr 0.35 vs llama.cpp). The HF-safetensors
        // path (config.rs) keeps the offset -- raw HF weights do NOT carry
        // the +1.
        rmsnorm_offset: false,
        // GGUF key is {arch}.attn_logit_softcapping (llama.cpp
        // LLM_KV_ATTN_LOGIT_SOFTCAPPING) -- NOT {arch}.attention.logit_...
        // (Gemma-2: gemma2.attn_logit_softcapping = 50.0).
        attn_logit_softcapping: metadata
            .get(&format!("{arch}.attn_logit_softcapping"))
            .and_then(|v| v.as_f32())
            .or_else(|| {
                metadata
                    .get(&format!("{arch}.attention.logit_softcapping"))
                    .and_then(|v| v.as_f32())
            }),
        final_logit_softcapping: metadata
            .get(&format!("{arch}.final_logit_softcapping"))
            .and_then(|v| v.as_f32()),
        embedding_scale: matches!(architecture, crate::config::Architecture::Gemma),
        layer_kinds: qwen4_layer_kinds.or(nemochonk_layer_kinds),
        // qwen4 GDN geometry: V heads = ssm.time_step_rank, head dim =
        // ssm.state_size (llama.cpp: n_v_heads = dt_rank, head_k/v_dim =
        // d_state). Set here so DeltaNetState::new sizes without relying
        // on detect_and_apply_hybrid_layers.
        deltanet_num_heads: qwen4
            .as_ref()
            .map(|_| get_usize("ssm.time_step_rank").unwrap_or(num_kv_heads))
            .or_else(|| nemochonk.as_ref().map(|nx| nx.gdp_groups)),
        deltanet_head_dim: qwen4
            .as_ref()
            .map(|_| get_usize("ssm.state_size").unwrap_or(head_dim))
            .or_else(|| nemochonk.as_ref().map(|nx| nx.gdp_state)),
        ssm_a: None,
        dt_bias: None,
        rope_attn_factor: metadata
            .get(&format!("{arch}.rope.scaling.attn_factor"))
            .and_then(|v| v.as_f32())
            .unwrap_or(1.0),
        gemma4,
        qwen4,
        nemochonk,
        rope_dim: if std::env::var("TEMPURA_FULL_ROPE").is_ok() {
            None
        } else {
            get_usize("rope.dimension_count")
        },
        mla,
        deepseek_moe,
        rope_scaling: {
            let scaling_type_str = metadata
                .get(&format!("{arch}.rope.scaling.type"))
                .and_then(|v| v.as_str().map(|s| s.to_string()));
            scaling_type_str.and_then(|s| {
                let st = match s.as_str() {
                    "linear" => crate::config::RopeScalingType::Linear,
                    "ntk" => crate::config::RopeScalingType::NTK,
                    "yarn" => crate::config::RopeScalingType::YaRN,
                    "llama3" | "longrope" => crate::config::RopeScalingType::LLaMA3,
                    _ => return None,
                };
                let factor = metadata
                    .get(&format!("{arch}.rope.scaling.factor"))
                    .and_then(|v| v.as_f32())
                    .unwrap_or(1.0);
                let original_context_length = metadata
                    .get(&format!("{arch}.rope.scaling.original_context_length"))
                    .and_then(|v| v.as_u32())
                    .unwrap_or(0);
                let yarn_beta_fast = metadata
                    .get(&format!("{arch}.rope.scaling.yarn_beta_fast"))
                    .and_then(|v| v.as_f32())
                    .unwrap_or(32.0);
                let yarn_beta_slow = metadata
                    .get(&format!("{arch}.rope.scaling.yarn_beta_slow"))
                    .and_then(|v| v.as_f32())
                    .unwrap_or(1.0);
                let yarn_attn_factor = metadata
                    .get(&format!("{arch}.rope.scaling.yarn_attn_factor"))
                    .and_then(|v| v.as_f32())
                    .unwrap_or(1.0);
                let low_freq_factor = metadata
                    .get(&format!("{arch}.rope.scaling.low_freq_factor"))
                    .and_then(|v| v.as_f32())
                    .unwrap_or(1.0);
                let high_freq_factor = metadata
                    .get(&format!("{arch}.rope.scaling.high_freq_factor"))
                    .and_then(|v| v.as_f32())
                    .unwrap_or(4.0);
                Some(crate::config::RopeScalingConfig {
                    scaling_type: st,
                    factor,
                    original_context_length,
                    yarn_beta_fast,
                    yarn_beta_slow,
                    yarn_attn_factor,
                    low_freq_factor,
                    high_freq_factor,
                })
            })
        },
    })
}

/// The MatMul-free (MLGRU) config arm (tempura#62 T1) — the GGUF contract
/// with dashi's M2 exporter. Fails CLOSED: every dimension key is required
/// (no transformer-era defaults like vocab 32000), the one-EPS rule comes
/// from `matmulfree.layer_norm_rms_epsilon`, and `mixer.initial_state`
/// must be exactly `"zeros"` — any other state convention is an explicit
/// refusal, never a silent reinterpretation. The corruption points the
/// exporter pins absent (`llama.*` KVs, `rope.*` KVs) are refused present:
/// a matmulfree file carrying either is not a file this loader knows how
/// to serve.
fn extract_matmulfree_config(
    metadata: &HashMap<String, GgufValue>,
) -> Result<ModelConfig, LoadError> {
    let require_usize = |key: &str| -> Result<usize, LoadError> {
        metadata
            .get(key)
            .and_then(|v| v.as_u64().map(|n| n as usize))
            .or_else(|| {
                metadata
                    .get(key)
                    .and_then(|v| v.as_u32().map(|n| n as usize))
            })
            .ok_or_else(|| LoadError::GgufParse(format!("matmulfree: missing {key}")))
    };

    // Corruption point 1 (dashi #4 M2): zero `llama.*` KVs — the arch
    // namespace is `matmulfree.*`, nothing may leak in from the llama
    // mapping.
    if let Some(key) = metadata.keys().find(|k| k.starts_with("llama.")) {
        return Err(LoadError::GgufParse(format!(
            "matmulfree: found llama-namespace key {key:?} — the contract pins zero llama.* KVs"
        )));
    }
    // Corruption point 2 (dashi #4 M2): zero rope/positional KVs — the
    // recurrence's state carries position implicitly.
    if let Some(key) = metadata
        .keys()
        .find(|k| k.starts_with("matmulfree.rope.") || k.starts_with("rope."))
    {
        return Err(LoadError::GgufParse(format!(
            "matmulfree: found positional key {key:?} — the MLGRU has no rope (corruption point 2)"
        )));
    }

    let hidden_size = require_usize("matmulfree.embedding_length")?;
    let intermediate_size = require_usize("matmulfree.feed_forward_length")?;
    let num_layers = require_usize("matmulfree.block_count")?;
    let vocab_size = require_usize("matmulfree.vocab_size")?;
    let max_seq_len = require_usize("matmulfree.context_length")?;
    let layer_norm_eps = metadata
        .get("matmulfree.layer_norm_rms_epsilon")
        .and_then(|v| v.as_f32())
        .ok_or_else(|| LoadError::GgufParse("matmulfree: missing layer_norm_rms_epsilon".into()))?;

    // Corruption point 3 (dashi #4 M2): the state convention is explicit —
    // `mixer.initial_state = "zeros"` (h_{-1} = 0). Anything else (or a
    // missing key) is a file this family does not know how to seed.
    let initial_state = metadata
        .get("matmulfree.mixer.initial_state")
        .and_then(|v| v.as_str())
        .ok_or_else(|| LoadError::GgufParse("matmulfree: missing mixer.initial_state".into()))?;
    if initial_state != "zeros" {
        return Err(LoadError::GgufParse(format!(
            "matmulfree: mixer.initial_state = {initial_state:?} is unsupported \
             (the v1 contract serves \"zeros\" only)"
        )));
    }

    // No attention: the head counts are inert (the session's KV cache is
    // never touched by the MLGRU forward — the state carrier owns the
    // context); 1/1 keeps the inert allocation trivial.
    Ok(ModelConfig {
        hidden_size,
        intermediate_size,
        num_attention_heads: 1,
        num_kv_heads: 1,
        num_layers,
        vocab_size,
        max_seq_len,
        head_dim: hidden_size,
        rope_theta: 10000.0,
        layer_norm_eps,
        tensor_parallel_size: 1,
        quantization: None,
        w4a16: None,
        use_qk_norm: false,
        use_f16_kv: false,
        sliding_window: None,
        hidden_act: crate::config::HiddenAct::SiluGate,
        rope_type: crate::config::RopeType::Neox,
        architecture: crate::config::Architecture::MatmulFree,
        n_experts: 0,
        n_experts_used: 0,
        use_layernorm: false,
        use_alibi: false,
        alibi_max_bias: 0.0,
        parallel_attn_ffn: false,
        rmsnorm_offset: false,
        attn_logit_softcapping: None,
        final_logit_softcapping: None,
        embedding_scale: false,
        layer_kinds: None,
        deltanet_num_heads: None,
        deltanet_head_dim: None,
        ssm_a: None,
        dt_bias: None,
        rope_dim: None,
        sliding_window_pattern: None,
        rope_theta_swa: None,
        attn_scale_denominator: None,
        no_rope_layer_step: None,
        rope_attn_factor: 1.0,
        rope_scaling: None,
        mla: None,
        deepseek_moe: None,
        gemma4: None,
        qwen4: None,
        nemochonk: None,
    })
}

fn convert_ggml_type(dtype: GgmlType) -> tempura_kernels::ggml::GgmlType {
    use tempura_kernels::ggml::GgmlType as GT;
    match dtype {
        GgmlType::F32 => GT::F32,
        GgmlType::F16 => GT::F16,
        GgmlType::Q4_0 => GT::Q4_0,
        GgmlType::Q4_1 => GT::Q4_1,
        GgmlType::Q5_0 => GT::Q5_0,
        GgmlType::Q5_1 => GT::Q5_1,
        GgmlType::Q8_0 => GT::Q8_0,
        GgmlType::Mxfp4 => GT::MXFP4,
        GgmlType::Q8_1 => GT::Q8_1,
        GgmlType::Q2K => GT::Q2K,
        GgmlType::Q3K => GT::Q3K,
        GgmlType::Q4K => GT::Q4K,
        GgmlType::Q5K => GT::Q5K,
        GgmlType::Q6K => GT::Q6K,
        GgmlType::Q8K => GT::Q8K,
        GgmlType::IQ2XXS => GT::IQ2XXS,
        GgmlType::IQ2XS => GT::IQ2XS,
        GgmlType::IQ3XXS => GT::IQ3XXS,
        GgmlType::IQ1S => GT::IQ1S,
        GgmlType::IQ4NL => GT::IQ4NL,
        GgmlType::IQ3S => GT::IQ3S,
        GgmlType::IQ2S => GT::IQ2S,
        GgmlType::IQ4XS => GT::IQ4XS,
        GgmlType::IQ1M => GT::IQ1M,
        GgmlType::BF16 => GT::BF16,
        GgmlType::TQ1_0 => GT::TQ1_0,
        GgmlType::TQ2_0 => GT::TQ2_0,
        // bitnet.cpp 2-bit layouts (ids 36/38, plus 39 as documented in the
        // loader enum): tagged with the tempura-internal GgmlType::I2S so
        // the engine's typed-weights dtype can distinguish them from real
        // ggml TQ1_0 -- the pre-alignment aliasing of I2S onto GT::TQ1_0
        // made one tag mean two different byte layouts.
        GgmlType::TL1 => GT::I2S,
        GgmlType::I2S => GT::I2S,
        GgmlType::NVFP4 => GT::NVFP4,
        GgmlType::Q1_0 => GT::Q1_0,
        GgmlType::Q2_0 => GT::Q2_0,
    }
}

/// A contiguous virtual concatenation of split GGUF shards (the
/// mmap-streaming split path): one PROT_NONE reservation with each
/// shard's file mapped MAP_FIXED into its slot, so the union addresses
/// as ONE `&[u8]` and every registered tensor offset is global (shard
/// base + in-shard offset). No shard is ever read into RAM — the
/// `from_path_quantized` std::fs::read merge OOMs at the 217-GiB class
/// (NemoChonk-Flash vs a 125-GB host) and stays off this route.
pub struct VirtualConcat {
    base: *const u8,
    len: usize,
}

impl VirtualConcat {
    /// Map `files` (in shard order) into one contiguous PROT_READ region.
    /// Returns the concatenation plus each shard's (base, len) span in it.
    fn map_all(files: &[std::fs::File]) -> Result<(Self, Vec<(usize, usize)>), LoadError> {
        let lens: Vec<usize> = files
            .iter()
            .map(|f| Ok(f.metadata()?.len() as usize))
            .collect::<Result<_, LoadError>>()?;
        // Each shard's slot must be page-aligned: GGUF shard files are
        // arbitrary byte lengths and a MAP_FIXED mapping demands an
        // aligned address (EINVAL otherwise). The slot is rounded up; the
        // slice stays the file's own length, and the kernel zero-fills the
        // tail of the last partial page (never read — the parser bounds
        // itself against the slice).
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let page = if page == 0 { 4096 } else { page };
        let slots: Vec<usize> = lens.iter().map(|&l| l.div_ceil(page) * page).collect();
        let total: usize = slots.iter().sum();
        // Reserve the whole span PROT_NONE first: the MAP_FIXED mapping
        // below then only ever replaces pages we own — it cannot clobber
        // any other mapping in the process.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(LoadError::Io(std::io::Error::last_os_error()));
        }
        let mut spans = Vec::with_capacity(files.len());
        let mut off = 0usize;
        for (f, &len) in files.iter().zip(&lens) {
            let r = unsafe {
                libc::mmap(
                    base.add(off),
                    len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE | libc::MAP_FIXED,
                    f.as_raw_fd(),
                    0,
                )
            };
            if r == libc::MAP_FAILED {
                let e = std::io::Error::last_os_error();
                unsafe { libc::munmap(base, total) };
                return Err(LoadError::Io(e));
            }
            spans.push((off, len));
            off += slots[spans.len() - 1];
        }
        // Same treatment the single-file loader gives its mapping (the
        // GB10 minor-fault cost); a no-op elsewhere.
        #[cfg(target_os = "linux")]
        unsafe {
            libc::madvise(base, total, libc::MADV_POPULATE_READ);
        }
        Ok((
            Self {
                base: base as *const u8,
                len: total,
            },
            spans,
        ))
    }
}

impl std::ops::Deref for VirtualConcat {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: [base, base+len) is mapped PROT_READ for the struct's
        // lifetime and nothing in the process writes it.
        unsafe { std::slice::from_raw_parts(self.base, self.len) }
    }
}

// SAFETY: the region is read-only for the struct's lifetime.
unsafe impl Send for VirtualConcat {}
unsafe impl Sync for VirtualConcat {}

impl Drop for VirtualConcat {
    fn drop(&mut self) {
        // One munmap frees the reservation AND every MAP_FIXED shard
        // mapping inside it (they are sub-ranges of the same span).
        unsafe { libc::munmap(self.base as *mut libc::c_void, self.len) };
    }
}

/// The weight-side mmap backing: one file's mapping, or the joined
/// virtual concatenation of split shards. Both Deref to the contiguous
/// byte space the registered offsets index, so every reader is agnostic
/// to which it holds.
pub enum MmapBacking {
    Single(memmap2::Mmap),
    Joined(VirtualConcat),
}

impl std::ops::Deref for MmapBacking {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            MmapBacking::Single(m) => &m[..],
            MmapBacking::Joined(v) => &v[..],
        }
    }
}

pub struct GgufLoader {
    mmap: Option<MmapBacking>,
    tensors: HashMap<String, Vec<f32>>,
    raw_tensors: HashMap<String, Vec<u8>>,
    raw_tensor_dims: HashMap<String, Vec<u64>>,
    tensor_dtypes: HashMap<String, GgmlType>,
    f16_raw_tensors: HashMap<String, Vec<u8>>,
    mmap_ranges: HashMap<String, (usize, usize, GgmlType)>,
    pub config: ModelConfig,
    pub metadata: HashMap<String, GgufValue>,
    /// R7b (#50): the stamped composed-TP plan when this file IS a
    /// nemochonk TP shard (`tempura.tp.{rank,world}` present and parsed)
    /// — the exact `NemoTpDims` the loader's local-config stamping
    /// derived, so the R7c composed forward + its gate runner consume
    /// the plan WITHOUT re-deriving it (a second derivation could drift
    /// from the config the session was built with). `None` on full
    /// models and the RAM path (no stamps there).
    pub nemo_tp_dims: Option<crate::tp::NemoTpDims>,
}

impl std::fmt::Debug for GgufLoader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufLoader")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

/// Detect split GGUF shards (pattern: `prefix-NNNNN-of-MMMMM.gguf`) and return all shard paths
/// in order. Returns a single-element vec for non-split files.
fn find_split_shards(path: &Path) -> Result<Vec<std::path::PathBuf>, LoadError> {
    let filename = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let stem = match filename.strip_suffix(".gguf") {
        Some(s) => s,
        None => return Ok(vec![path.to_path_buf()]),
    };
    // Look for `-NNNNN-of-MMMMM` suffix
    let of_idx = match stem.rfind("-of-") {
        Some(i) => i,
        None => return Ok(vec![path.to_path_buf()]),
    };
    let total_str = &stem[of_idx + 4..];
    let total: usize = match total_str.parse() {
        Ok(n) if n > 0 => n,
        _ => return Ok(vec![path.to_path_buf()]),
    };
    let before_of = &stem[..of_idx];
    let dash_idx = match before_of.rfind('-') {
        Some(i) => i,
        None => return Ok(vec![path.to_path_buf()]),
    };
    if before_of[dash_idx + 1..].parse::<usize>().is_err() {
        return Ok(vec![path.to_path_buf()]);
    }
    let prefix = &before_of[..dash_idx];
    let dir = path.parent().unwrap_or(std::path::Path::new("."));
    let mut shards = Vec::with_capacity(total);
    for i in 1..=total {
        let name = format!("{prefix}-{i:05}-of-{total:05}.gguf");
        let shard = dir.join(&name);
        if !shard.exists() {
            return Err(LoadError::GgufParse(format!(
                "missing GGUF shard: {}",
                shard.display()
            )));
        }
        shards.push(shard);
    }
    Ok(shards)
}

impl GgufLoader {
    pub fn from_file(path: &Path) -> Result<Self, LoadError> {
        let data = std::fs::read(path)?;
        Self::from_bytes(&data)
    }

    /// Load a GGUF model, transparently handling split multi-file shards.
    /// Accepts any shard path (e.g. `model-00001-of-00004.gguf`) and loads all shards.
    pub fn from_path(path: &Path) -> Result<Self, LoadError> {
        let shards = find_split_shards(path)?;
        if shards.len() <= 1 {
            return Self::from_file(path);
        }
        let data0 = std::fs::read(&shards[0])?;
        let mut loader = Self::from_bytes(&data0)?;
        for shard_path in &shards[1..] {
            let data = std::fs::read(shard_path)?;
            let shard = Self::from_bytes(&data)?;
            loader.tensors.extend(shard.tensors);
            loader.raw_tensors.extend(shard.raw_tensors);
            loader.tensor_dtypes.extend(shard.tensor_dtypes);
            loader.raw_tensor_dims.extend(shard.raw_tensor_dims);
            loader.f16_raw_tensors.extend(shard.f16_raw_tensors);
            loader.mmap_ranges.extend(shard.mmap_ranges);
        }
        Ok(loader)
    }

    /// Load a quantized GGUF model, transparently handling split multi-file shards.
    pub fn from_path_quantized(path: &Path) -> Result<Self, LoadError> {
        let shards = find_split_shards(path)?;
        if shards.len() <= 1 {
            return Self::from_file_quantized(path);
        }
        // Quantized path uses mmap; for multi-shard we fall back to from_bytes_quantized
        // which loads without mmap so we can merge shards.
        let data0 = std::fs::read(&shards[0])?;
        let mut loader = Self::from_bytes_quantized(&data0, false, true, None)?;
        // The continuation parses inherit shard 1's arch (type-39 per-arch
        // resolution; continuation shards carry no general.architecture).
        let arch: String = loader
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
            .to_string();
        for shard_path in &shards[1..] {
            let data = std::fs::read(shard_path)?;
            // unsloth-style splitters write the metadata ONLY into shard 1:
            // continuation shards carry tensors + name table and NO config
            // keys — extract_config must run for shard 1 only (the merged
            // loader keeps shard 1's config/metadata).
            let shard = Self::from_bytes_quantized(&data, false, false, Some(&arch))?;
            loader.tensors.extend(shard.tensors);
            loader.raw_tensors.extend(shard.raw_tensors);
            loader.tensor_dtypes.extend(shard.tensor_dtypes);
            loader.raw_tensor_dims.extend(shard.raw_tensor_dims);
            loader.f16_raw_tensors.extend(shard.f16_raw_tensors);
            loader.mmap_ranges.extend(shard.mmap_ranges);
        }
        Ok(loader)
    }

    fn arch_name(&self) -> &str {
        self.metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
    }

    pub fn from_file_quantized(path: &Path) -> Result<Self, LoadError> {
        let shards = find_split_shards(path)?;
        if shards.len() > 1 {
            return Self::from_split_shards_quantized(&shards);
        }
        let file = std::fs::File::open(path)?;
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        // GB10 (Grace-Blackwell unified memory): every file-backed minor fault
        // in a process with heavy CUDA engagement costs ~458us via the
        // GPU-coherent PTE path — an 8.5M-page model scan becomes ~65 minutes.
        // MADV_POPULATE_READ bulk-prefaults all PTEs in ~0.07s (measured,
        // 2026-12-23); a no-op on ordinary hosts.
        #[cfg(target_os = "linux")]
        unsafe {
            libc::madvise(
                mmap.as_ptr() as *mut libc::c_void,
                mmap.len(),
                libc::MADV_POPULATE_READ,
            );
        }
        let mut loader = Self::from_bytes_quantized(&mmap, true, true, None)?;
        loader.mmap = Some(MmapBacking::Single(mmap));
        Ok(loader)
    }

    /// The mmap-streamed split-shard load (`find_split_shards`): every
    /// shard is mapped into ONE contiguous virtual region, each shard's
    /// tensor table is parsed against its own slice, and the merged
    /// loader's `mmap_ranges` carry GLOBAL offsets into that region —
    /// the weights side indexes it exactly like a single-file mapping.
    /// The ggml-org split writes the full KV metadata ONLY into shard 1
    /// (continuation shards carry the 3 split.* keys): the config and
    /// the arch come from shard 1, and that arch is threaded into the
    /// continuation parses — GGUF type 39 resolves per-arch (MXFP4
    /// upstream vs I2S for bitnet-class files), so a continuation shard
    /// parsed alone would silently default to the llama table.
    fn from_split_shards_quantized(shards: &[std::path::PathBuf]) -> Result<Self, LoadError> {
        let mut files = Vec::with_capacity(shards.len());
        for p in shards {
            files.push(std::fs::File::open(p)?);
        }
        let (concat, spans) = VirtualConcat::map_all(&files)?;
        drop(files); // the mappings persist past fd close
        let region: &[u8] = &concat;
        let mut loader: Option<Self> = None;
        for (i, (base, len)) in spans.iter().enumerate() {
            let data = &region[*base..*base + *len];
            let arch_hint = match &loader {
                Some(l) => l
                    .metadata
                    .get("general.architecture")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                None => None,
            };
            let shard = Self::from_bytes_quantized(data, true, i == 0, arch_hint.as_deref())?;
            match loader {
                None => loader = Some(shard),
                Some(ref mut l) => {
                    l.tensors.extend(shard.tensors);
                    l.raw_tensors.extend(shard.raw_tensors);
                    l.tensor_dtypes.extend(shard.tensor_dtypes);
                    l.raw_tensor_dims.extend(shard.raw_tensor_dims);
                    l.f16_raw_tensors.extend(shard.f16_raw_tensors);
                    for (name, (off, tlen, dtype)) in shard.mmap_ranges {
                        l.mmap_ranges.insert(name, (*base + off, tlen, dtype));
                    }
                }
            }
        }
        let mut loader = loader.expect("find_split_shards returns >= 1 shard");
        loader.mmap = Some(MmapBacking::Joined(concat));
        Ok(loader)
    }

    fn from_bytes_quantized(
        data: &[u8],
        has_mmap: bool,
        need_config: bool,
        arch_hint: Option<&str>,
    ) -> Result<Self, LoadError> {
        let mut offset = 0usize;

        let magic = read_u32(data, &mut offset)?;
        if magic != GGUF_MAGIC {
            return Err(LoadError::GgufParse(format!(
                "invalid magic: expected 0x{GGUF_MAGIC:08X}, got 0x{magic:08X}"
            )));
        }
        let version = read_u32(data, &mut offset)?;
        if version != GGUF_VERSION {
            return Err(LoadError::GgufParse(format!(
                "unsupported GGUF version: {version} (expected {GGUF_VERSION})"
            )));
        }

        let tensor_count = read_u64(data, &mut offset)? as usize;
        let metadata_kv_count = read_u64(data, &mut offset)? as usize;

        let mut metadata = HashMap::new();
        for _ in 0..metadata_kv_count {
            let key = read_string(data, &mut offset)?;
            let value_type = read_u32(data, &mut offset)?;
            let value = read_metadata_value(data, &mut offset, value_type)?;
            metadata.insert(key, value);
        }
        // The arch hint carries shard 1's declaration into continuation
        // shards (the ggml-org split writes general.architecture ONLY into
        // shard 1); without it the type-39 per-arch resolution (upstream
        // MXFP4 vs bitnet.cpp I2S) and the qwen35 attn-norm naming would
        // silently fall to the llama defaults.
        let arch = arch_hint.unwrap_or_else(|| {
            metadata
                .get("general.architecture")
                .and_then(|v| v.as_str())
                .unwrap_or("llama")
        });

        let mut tensor_infos = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = read_string(data, &mut offset)?;
            let n_dims = read_u32(data, &mut offset)? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(read_u64(data, &mut offset)?);
            }
            let dtype = GgmlType::from_u32(read_u32(data, &mut offset)?, arch)?;
            let tensor_offset = read_u64(data, &mut offset)?;
            tensor_infos.push(TensorInfo {
                name,
                dims,
                dtype,
                offset: tensor_offset,
            });
        }

        let data_start = offset.div_ceil(ALIGNMENT) * ALIGNMENT;

        // Compute tensor byte sizes from adjacent offsets (robust against unknown quant formats).
        let mut sorted_by_offset_nonq: Vec<usize> = (0..tensor_infos.len()).collect();
        sorted_by_offset_nonq.sort_by_key(|&i| tensor_infos[i].offset);
        let mut tensor_byte_sizes_nonq: Vec<usize> = vec![0; tensor_infos.len()];
        for k in 0..sorted_by_offset_nonq.len() {
            let idx = sorted_by_offset_nonq[k];
            let abs_off = data_start + tensor_infos[idx].offset as usize;
            let end = if k + 1 < sorted_by_offset_nonq.len() {
                data_start + tensor_infos[sorted_by_offset_nonq[k + 1]].offset as usize
            } else {
                data.len()
            };
            let adjacent = end.saturating_sub(abs_off);
            // R8 (#50): clamp the served length to the TYPE MATH when the
            // dtype is known — the adjacent-offset form carries the NEXT
            // tensor's inter-tensor alignment padding inside this tensor's
            // slice (the exporter aligns to 32; the Q8_0 rows the R7b
            // surface ran were 32-divisible so the overhang never appeared,
            // but the Q6K rows are 4620 B — mod 32 = 4 — and the engine's
            // dimension checks see the +N mismatch). Unknown layouts keep
            // the adjacent-offset robustness; a SHORT file keeps adjacent
            // (the bounds check catches it).
            let num_elements: u64 = tensor_infos[idx].dims.iter().product();
            let type_len = tensor_data_size(
                tensor_infos[idx].dtype,
                num_elements,
                &tensor_infos[idx].dims,
            ) as usize;
            tensor_byte_sizes_nonq[idx] = if type_len > 0 && adjacent > type_len {
                type_len
            } else {
                adjacent
            };
        }

        let mut tensors = HashMap::new();
        let mut raw_tensors = HashMap::new();
        let mut raw_tensor_dims: HashMap<String, Vec<u64>> = HashMap::new();
        let mut tensor_dtypes = HashMap::new();
        let mut f16_raw_tensors: HashMap<String, Vec<u8>> = HashMap::new();
        let mut mmap_ranges: HashMap<String, (usize, usize, GgmlType)> = HashMap::new();

        // Expand fused attn_qkv tensors (Phi-3/3.5, --fuse-qkv GGUFs) into
        // synthetic attn_q/k/v entries BEFORE processing, so every downstream
        // path (dequant, mmap ranges, repack, indexed layers) sees ordinary
        // per-projection tensors. Layout matches llama.cpp build_qkv: Q rows
        // [0, q_dim), K rows next, V rows last; rows are whole quant blocks,
        // so the byte slices are exact.
        struct TensorView {
            name: String,
            dims: Vec<u64>,
            dtype: GgmlType,
            abs_offset: usize,
            byte_size: usize,
        }
        let mut views: Vec<TensorView> = Vec::with_capacity(tensor_infos.len());
        for (i, info) in tensor_infos.iter().enumerate() {
            let byte_size = tensor_byte_sizes_nonq[i];
            let abs_offset = data_start + info.offset as usize;
            if abs_offset + byte_size > data.len() {
                return Err(LoadError::GgufParse(format!(
                    "tensor '{}' data out of bounds",
                    info.name,
                )));
            }
            if let Some(parts) = split_fused_qkv(&info.name, &info.dims, byte_size, &metadata)
                .or_else(|| split_fused_ffn_up(&info.name, &info.dims, byte_size, &metadata))
                .or_else(|| split_fused_deepseek_exps(&info.name, &info.dims, byte_size))
                .or_else(|| split_fused_gate_up_exps(&info.name, &info.dims, byte_size))
            {
                for (name, dims, off, len) in parts {
                    views.push(TensorView {
                        name,
                        dims,
                        dtype: info.dtype,
                        abs_offset: abs_offset + off,
                        byte_size: len,
                    });
                }
                continue;
            }
            views.push(TensorView {
                name: info.name.clone(),
                dims: info.dims.clone(),
                dtype: info.dtype,
                abs_offset,
                byte_size,
            });
        }

        for tv in &views {
            let num_elements: u64 = tv.dims.iter().product();
            let byte_size = tv.byte_size;
            let abs_offset = tv.abs_offset;

            if abs_offset + byte_size > data.len() {
                return Err(LoadError::GgufParse(format!(
                    "tensor '{}' data out of bounds",
                    tv.name,
                )));
            }

            let tensor_data = &data[abs_offset..abs_offset + byte_size];
            let ne = num_elements as usize;
            check_q2_0_layout(tv.dtype, &tv.name, byte_size, ne).map_err(LoadError::GgufParse)?;
            let mapped_name = map_gguf_name(&tv.name, arch).unwrap_or_else(|| tv.name.clone());

            let is_quantized = !matches!(tv.dtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16);
            // Types WITHOUT a typed consume path (Q4K/Q6K/TQ1_0/TQ2_0/Q2_0
            // have one; everything else -- Q5K, Q5_0/Q5_1, Q4_0/Q4_1, Q8_0,
            // Q2K/Q3K, IQ*) must dequantize to f32. The catch-all in
            // QuantizedWeights::new_typed previously misfiled ALL of these
            // as raw Q4K bytes -- silent garbage (Phi-3.5-mini's Q5K
            // attention, found via ppl 9057759x, 2026-11-09).
            let has_typed_path = matches!(
                tv.dtype,
                GgmlType::Q4K
                    | GgmlType::Q6K
                    | GgmlType::TQ1_0
                    | GgmlType::TQ2_0
                    | GgmlType::Q2_0
                    | GgmlType::F32
                    | GgmlType::F16
                    | GgmlType::BF16
                    // qwen4 (unsloth UD quants mix these with Q4K/Q6K):
                    // the ggml vec_dot registry covers them, so they can
                    // stay mmap-typed instead of ballooning to f32 in RAM.
                    // MXFP4 joins here (nemochonk's 45.5 GB of routed
                    // experts — the registry's mxfp4 vec_dot + the #47
                    // NEON arm; missing this OOM'd the GB10 at load: the
                    // experts force-dequanted to ~113 GB of f32).
                    | GgmlType::Q8_0
                    | GgmlType::Mxfp4
                    | GgmlType::Q5K
                    | GgmlType::Q2K
                    | GgmlType::Q3K
                    | GgmlType::IQ4NL
                    | GgmlType::IQ3S
                    | GgmlType::IQ2S
                    | GgmlType::IQ4XS
                    | GgmlType::IQ1S
                    | GgmlType::IQ1M
                    // the grid-majority formats (the 2026-12-23b grid-mix
                    // A/B finding: these were LEFT OFF the typed path, so
                    // a converted iq2_xs model force-dequantized all 188
                    // IQ2XS tensors to f32 in RAM and BOTH A/B arms ran
                    // identical f32 GEMMs -- the tiled seam never engaged;
                    // the registry + the tiled driver cover all five)
                    | GgmlType::IQ2XXS
                    | GgmlType::IQ2XS
                    | GgmlType::IQ3XXS
                    // the format-coverage audit (2026-12-23c): the
                    // legacy-quant pair with WIRED AVX2 bodies joins the
                    // typed path (the registry covers both; Q4_1/Q5_1
                    // stay dequant -- their registry arms are scalar-only
                    // and the f32-gemm dequant path beats them at prefill;
                    // Q1_0 stays dequant -- rare, unused by Bonsai 2)
                    | GgmlType::Q4_0
                    | GgmlType::Q5_0
            );
            // I2S/TL1 keep their special dequant routes below.
            let force_dequant =
                !has_typed_path && !matches!(tv.dtype, GgmlType::I2S | GgmlType::TL1);
            let is_ple_table = mapped_name == "model.per_layer_token_embd.weight";
            if is_ple_table && has_mmap {
                // Qwen4's n-gram table is tens of GB (160M rows x 128): keep
                // it mmap-only, no RAM copy, any dtype -- rows are gathered
                // and dequantized at lookup time (the gemma-4 PLE pattern).
                mmap_ranges.insert(mapped_name.clone(), (abs_offset, byte_size, tv.dtype));
                tensor_dtypes.insert(mapped_name.clone(), tv.dtype);
                continue;
            }
            let keep_raw = if is_ple_table {
                // Gemma-4 PLE table: keep the quantized bytes raw -- the
                // per-token row dequant happens at lookup time (the f32
                // expansion would be vocab * ple_dim * n_layers * 4 bytes).
                true
            } else if std::env::var("TEMPURA_F32_ALL").is_ok() {
                false
            } else {
                is_quantized
                    && !force_dequant
                    && !mapped_name.contains("embed_tokens")
                    && !mapped_name.contains("norm.weight")
            };

            if tv.dtype == GgmlType::F16 {
                mmap_ranges.insert(mapped_name.clone(), (abs_offset, byte_size, GgmlType::F16));
            }
            // BF16 projection weights: register for zero-copy MXFP4 conversion.
            // All BF16 tensors still dequantize to f32 (skip_f32 stays false for BF16)
            // so that embed_tokens / norm weights remain accessible via get_f32().
            let bf16_is_proj = tv.dtype == GgmlType::BF16
                && (mapped_name.contains("_proj.weight")
                    || mapped_name.ends_with(".weight")
                        && (mapped_name.contains("self_attn") || mapped_name.contains("mlp")));
            if bf16_is_proj {
                mmap_ranges.insert(mapped_name.clone(), (abs_offset, byte_size, GgmlType::BF16));
            }

            let skip_f32 = tv.dtype == GgmlType::F16;

            let use_mmap = keep_raw
                && matches!(
                    tv.dtype,
                    // TQ1_0/TQ2_0 (real ggml ternary): served through the
                    // typed registry (mul_mat_q) via register_mmap_typed --
                    // the corrected decode, NOT the bitnet I2S route
                    GgmlType::TQ1_0
                        | GgmlType::TQ2_0
                        | GgmlType::TL1
                        | GgmlType::Q4K
                        | GgmlType::Q6K
                        | GgmlType::Q2_0
                        | GgmlType::Q8_0
                        | GgmlType::Mxfp4
                        | GgmlType::Q5K
                        | GgmlType::Q2K
                        | GgmlType::Q3K
                        | GgmlType::IQ4NL
                        | GgmlType::IQ3S
                        | GgmlType::IQ2S
                        | GgmlType::IQ4XS
                        | GgmlType::IQ1S
                        | GgmlType::IQ1M
                );
            if use_mmap {
                mmap_ranges.insert(mapped_name.clone(), (abs_offset, byte_size, tv.dtype));
            }

            if !keep_raw && !skip_f32 {
                let floats = match tv.dtype {
                    GgmlType::F32 => dequant_f32(tensor_data, ne),
                    GgmlType::F16 => dequant_f16(tensor_data, ne),
                    GgmlType::BF16 => dequant_bf16(tensor_data, ne),
                    GgmlType::Q4_0 => dequant_q4_0(tensor_data, ne),
                    GgmlType::Q4_1 => dequant_q4_1(tensor_data, ne),
                    GgmlType::Q5_0 => dequant_q5_0(tensor_data, ne),
                    GgmlType::Q5_1 => dequant_q5_1(tensor_data, ne),
                    GgmlType::Q8_0 => dequant_q8_0(tensor_data, ne),
                    GgmlType::Q2K => dequant_q2k(tensor_data, ne),
                    GgmlType::Q3K => dequant_q3k(tensor_data, ne),
                    GgmlType::Q4K => dequant_q4k(tensor_data, ne),
                    GgmlType::Q5K => dequant_q5k(tensor_data, ne),
                    GgmlType::Q6K => dequant_q6k(tensor_data, ne),
                    GgmlType::TQ2_0 => dequant_tq2(tensor_data, ne),
                    GgmlType::Q2_0 => dequant_q2_0(tensor_data, ne),
                    // TQ1_0 = real ggml base-3; TL1 keeps the bitnet 2-bit decode
                    GgmlType::TQ1_0 => dequant_tq1(tensor_data, ne),
                    GgmlType::TL1 => dequant_tl1(tensor_data, ne),
                    GgmlType::I2S => {
                        // I2S/TL2 embed/norm should not appear -- fall back to zeros
                        vec![0.0f32; ne]
                    }
                    // The ggml IQ family + Prism/NVFP4 (and the
                    // activation-only Q8_1/Q8K, which fail loudly in the
                    // registry): dequant through the kernels ggml rows --
                    // the SAME scalar registry the typed-embedding path
                    // uses (C-vector crossval'd bit-exact). These dtypes
                    // ride the mmap-typed path for projection weights, but
                    // the SAME dtype in embed_tokens/norm tensors lands
                    // HERE (the keep_raw name exclusion) -- the old
                    // silent-zeros fallback zeroed the whole embedding
                    // table and made the model e2e-garbage with EXACTLY
                    // uniform logits: the IQ4_XS-8B finding (nll = scored *
                    // ln(vocab) = 510 * ln(128256) = 5998.5096, ppl
                    // literally 128256, while llama-perplexity PASSED at
                    // ppl 8.19 on the same file; found 2026-12-21).
                    GgmlType::Q8_1
                    | GgmlType::Q8K
                    | GgmlType::Mxfp4
                    | GgmlType::IQ2XXS
                    | GgmlType::IQ2XS
                    | GgmlType::IQ3XXS
                    | GgmlType::IQ1S
                    | GgmlType::IQ4NL
                    | GgmlType::IQ3S
                    | GgmlType::IQ2S
                    | GgmlType::IQ4XS
                    | GgmlType::IQ1M
                    | GgmlType::NVFP4
                    | GgmlType::Q1_0 => {
                        let mut out = vec![0.0f32; ne];
                        tempura_kernels::ggml::dequantize::dequantize_row(
                            tensor_data,
                            &mut out,
                            convert_ggml_type(tv.dtype),
                            ne,
                        );
                        out
                    }
                };
                tensors.insert(mapped_name.clone(), floats);
            } else if !use_mmap && !skip_f32 {
                raw_tensors.insert(mapped_name.clone(), tensor_data.to_vec());
            }
            if keep_raw || use_mmap {
                raw_tensor_dims.insert(mapped_name.clone(), tv.dims.clone());
            }
            // MatMul-free (tempura#62): the ne-dims transposition gate
            // needs dims for EVERY tensor (the f32 flavor records none
            // through keep_raw/use_mmap — F32 tensors dequant straight
            // to the f32 map). Arch-scoped: no other family reads them.
            if arch == "matmulfree" {
                raw_tensor_dims
                    .entry(mapped_name.clone())
                    .or_insert_with(|| tv.dims.clone());
            }
            tensor_dtypes.insert(mapped_name.clone(), tv.dtype);
        }

        let vocab_size_from_embed = tensors
            .get("model.embed_tokens.weight")
            .map(|t| {
                let hidden = get_usize_from_meta(&metadata, "embedding_length").unwrap_or(1);
                t.len().checked_div(hidden).unwrap_or(0)
            })
            .or_else(|| {
                f16_raw_tensors.get("model.embed_tokens.weight").map(|t| {
                    let hidden = get_usize_from_meta(&metadata, "embedding_length").unwrap_or(1);
                    (t.len() / 2).checked_div(hidden).unwrap_or(0)
                })
            })
            .or_else(|| {
                let hidden = get_usize_from_meta(&metadata, "embedding_length").unwrap_or(1);
                mmap_ranges
                    .get("model.embed_tokens.weight")
                    .map(|&(_, len, dtype)| {
                        let row_bytes =
                            tensor_data_size(dtype, hidden as u64, &[hidden as u64]) as usize;
                        len.checked_div(row_bytes).unwrap_or(0)
                    })
            });

        // continuation shards (unsloth-style splits carry metadata ONLY in
        // shard 1): the placeholder config is DISCARDED by the merge loop —
        // from_path_quantized returns shard 1's loader.
        let mut config = if need_config {
            extract_config(&metadata)?
        } else {
            ModelConfig::tiny_test()
        };
        let mut nemo_tp_dims: Option<crate::tp::NemoTpDims> = None;
        if need_config {
            // ROUND 30: a TP-sliced embedding (the composed shard export
            // stamps `tempura.tp.embedding_sliced`) must NOT clobber the
            // verbatim vocab_size metadata — the slice's row count is
            // vocab/world, not vocab.
            let tp_embedding_sliced = metadata.get("tempura.tp.embedding_sliced").is_some();
            if let Some(vs) = vocab_size_from_embed {
                if vs > 0 && !tp_embedding_sliced {
                    config.vocab_size = vs;
                }
            }
            // R7b (#50): a nemochonk TP shard stamps
            // `tempura.tp.{rank,world}`; the loader derives the
            // RANK-LOCAL config through the SAME validate+stamp pair the
            // exporter used (tp.rs — the single source of truth). The
            // shard's tensor shapes are rank-local (GDP group windows,
            // MQA q-head envelopes, the EP expert block); routing and
            // vocab stay GLOBAL (the replicated router + the
            // embedding_sliced stamp above). Unstamped files (the full
            // models) are untouched.
            if arch == "nemochonk" {
                let tp_rank = metadata.get("tempura.tp.rank").and_then(|v| v.as_u32());
                let tp_world = metadata.get("tempura.tp.world").and_then(|v| v.as_u32());
                if let (Some(rank), Some(world)) = (tp_rank, tp_world) {
                    let dims = crate::tp::validate_nemochonk_composed_tp_ep(&config, world)
                        .map_err(|e| LoadError::GgufParse(e.0))?;
                    let shard = crate::tp::TpShard::new(rank, world);
                    let dims = crate::tp::stamp_rank_nemo(dims, &config, shard)
                        .map_err(|e| LoadError::GgufParse(e.0))?;
                    config = crate::tp::local_config_nemo(&config, &dims);
                    nemo_tp_dims = Some(dims);
                }
            }
        }
        if need_config {
            config.use_qk_norm = (0..config.num_layers).any(|l| {
                tensors.contains_key(&format!("model.layers.{l}.self_attn.q_norm.weight"))
            });

            // Gemma-4: the rope_freqs tensor [head_dim_full/2] carries 1.0 for
            // rotating NEOX pairs and 1e30 for frozen ones (llama.cpp's
            // proportional-rope-on-full-layers trick) -- count the live pairs.
            if let Some(g4) = &mut config.gemma4 {
                if let Some(freqs) = tensors.get("model.rope_freqs.weight") {
                    let pairs = freqs.iter().filter(|f| **f < 1e20).count();
                    if pairs > 0 {
                        g4.rot_pairs_full = pairs;
                    }
                }
            }

            // Detect ternary/BitNet attention weights: if Q uses Q2_0/TQ2_0,
            // the converter did NOT permute Q/K -> need NeoX RoPE even for qwen35.
            let has_ternary_attn = tensor_dtypes.iter().any(|(name, dtype)| {
                name.contains("self_attn.q_proj")
                    && matches!(dtype, GgmlType::Q2_0 | GgmlType::TQ2_0)
            }) || mmap_ranges.iter().any(|(name, &(_, _, dtype))| {
                name.contains("self_attn.q_proj")
                    && matches!(dtype, GgmlType::Q2_0 | GgmlType::TQ2_0)
            });
            if has_ternary_attn && config.rope_type == crate::config::RopeType::Norm {
                config.rope_type = crate::config::RopeType::Neox;
            }

            {
                let all_names: Vec<String> = tensors
                    .keys()
                    .chain(raw_tensors.keys())
                    .chain(f16_raw_tensors.keys())
                    .chain(mmap_ranges.keys())
                    .cloned()
                    .collect();
                detect_and_apply_hybrid_layers(
                    &mut config,
                    &all_names.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
                    &metadata,
                );
            }
        }

        if !tensors.contains_key("lm_head.weight")
            && !raw_tensors.contains_key("lm_head.weight")
            && !f16_raw_tensors.contains_key("lm_head.weight")
            && !mmap_ranges.contains_key("lm_head.weight")
        {
            if let Some(&(off, len, dtype)) = mmap_ranges.get("model.embed_tokens.weight") {
                mmap_ranges.insert("lm_head.weight".into(), (off, len, dtype));
                tensor_dtypes.insert("lm_head.weight".into(), dtype);
            } else if let Some(f16_raw) = f16_raw_tensors.get("model.embed_tokens.weight") {
                f16_raw_tensors.insert("lm_head.weight".into(), f16_raw.clone());
                tensor_dtypes.insert("lm_head.weight".into(), GgmlType::F16);
            } else if let Some(embed) = tensors.get("model.embed_tokens.weight") {
                tensors.insert("lm_head.weight".into(), embed.clone());
                tensor_dtypes.insert("lm_head.weight".into(), GgmlType::F32);
            }
        }

        Ok(Self {
            mmap: None,
            tensors,
            raw_tensors,
            raw_tensor_dims,
            tensor_dtypes,
            f16_raw_tensors,
            mmap_ranges,
            config,
            metadata,
            nemo_tp_dims,
        })
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, LoadError> {
        let mut offset = 0usize;

        let magic = read_u32(data, &mut offset)?;
        if magic != GGUF_MAGIC {
            return Err(LoadError::GgufParse(format!(
                "invalid magic: expected 0x{GGUF_MAGIC:08X}, got 0x{magic:08X}"
            )));
        }

        let version = read_u32(data, &mut offset)?;
        if version != GGUF_VERSION {
            return Err(LoadError::GgufParse(format!(
                "unsupported GGUF version: {version} (expected {GGUF_VERSION})"
            )));
        }

        let tensor_count = read_u64(data, &mut offset)? as usize;
        let metadata_kv_count = read_u64(data, &mut offset)? as usize;

        let mut metadata = HashMap::new();
        for _ in 0..metadata_kv_count {
            let key = read_string(data, &mut offset)?;
            let value_type = read_u32(data, &mut offset)?;
            let value = read_metadata_value(data, &mut offset, value_type)?;
            metadata.insert(key, value);
        }
        let arch = metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama");

        let mut tensor_infos = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = read_string(data, &mut offset)?;
            let n_dims = read_u32(data, &mut offset)? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(read_u64(data, &mut offset)?);
            }
            let dtype = GgmlType::from_u32(read_u32(data, &mut offset)?, arch)?;
            let tensor_offset = read_u64(data, &mut offset)?;
            tensor_infos.push(TensorInfo {
                name,
                dims,
                dtype,
                offset: tensor_offset,
            });
        }

        let data_start = offset.div_ceil(ALIGNMENT) * ALIGNMENT;

        // Compute each tensor's byte size from adjacent offsets (handles proprietary formats
        // like I2_S whose block structure is unknown). Sort by file offset, then compute
        // size as next_offset - current_offset; last tensor uses file end.
        let mut sorted_by_offset: Vec<usize> = (0..tensor_infos.len()).collect();
        sorted_by_offset.sort_by_key(|&i| tensor_infos[i].offset);

        let mut tensor_byte_sizes: Vec<usize> = vec![0; tensor_infos.len()];
        for k in 0..sorted_by_offset.len() {
            let idx = sorted_by_offset[k];
            let abs_off = data_start + tensor_infos[idx].offset as usize;
            let end = if k + 1 < sorted_by_offset.len() {
                data_start + tensor_infos[sorted_by_offset[k + 1]].offset as usize
            } else {
                data.len()
            };
            if end > data.len() {
                return Err(LoadError::GgufParse(format!(
                    "tensor '{}' offset points past end of file",
                    tensor_infos[idx].name,
                )));
            }
            tensor_byte_sizes[idx] = end.saturating_sub(abs_off);
        }

        let mut tensors = HashMap::new();
        let mut raw_tensors = HashMap::new();
        let mut tensor_dtypes = HashMap::new();
        for (i, info) in tensor_infos.iter().enumerate() {
            let num_elements: u64 = info.dims.iter().product();
            let byte_size = tensor_byte_sizes[i];
            let abs_offset = data_start + info.offset as usize;

            if abs_offset + byte_size > data.len() {
                return Err(LoadError::GgufParse(format!(
                    "tensor '{}' data out of bounds: offset {} + size {} > file size {}",
                    info.name,
                    abs_offset,
                    byte_size,
                    data.len()
                )));
            }

            let tensor_data = &data[abs_offset..abs_offset + byte_size];
            let ne = num_elements as usize;

            let floats = match info.dtype {
                GgmlType::F32 => dequant_f32(tensor_data, ne),
                GgmlType::F16 => dequant_f16(tensor_data, ne),
                GgmlType::BF16 => dequant_bf16(tensor_data, ne),
                GgmlType::Q4_0 => dequant_q4_0(tensor_data, ne),
                GgmlType::Q4_1 => dequant_q4_1(tensor_data, ne),
                GgmlType::Q5_0 => dequant_q5_0(tensor_data, ne),
                GgmlType::Q5_1 => dequant_q5_1(tensor_data, ne),
                GgmlType::Q8_0 => dequant_q8_0(tensor_data, ne),
                GgmlType::Q2K => dequant_q2k(tensor_data, ne),
                GgmlType::Q3K => dequant_q3k(tensor_data, ne),
                GgmlType::Q4K => dequant_q4k(tensor_data, ne),
                GgmlType::Q5K => dequant_q5k(tensor_data, ne),
                GgmlType::Q6K => dequant_q6k(tensor_data, ne),
                GgmlType::TQ2_0 => dequant_tq2(tensor_data, ne),
                GgmlType::Q2_0 => dequant_q2_0(tensor_data, ne),
                // TQ1_0 = real ggml base-3; TL1 keeps the bitnet 2-bit decode
                GgmlType::TQ1_0 => dequant_tq1(tensor_data, ne),
                GgmlType::TL1 => dequant_tl1(tensor_data, ne),
                GgmlType::I2S => vec![0.0f32; ne],
                // The ggml IQ family + Prism/NVFP4 (and activation-only
                // Q8_1/Q8K, which fail loudly in the registry): the kernels
                // ggml dequant rows, C-vector crossval'd bit-exact -- the
                // from_bytes twin of the mmap loader's arm (the old zeros
                // fallback silently zeroed whole tensors; the IQ4_XS-8B
                // e2e-garbage finding, 2026-12-21).
                GgmlType::Q8_1
                | GgmlType::Q8K
                | GgmlType::Mxfp4
                | GgmlType::IQ2XXS
                | GgmlType::IQ2XS
                | GgmlType::IQ3XXS
                | GgmlType::IQ1S
                | GgmlType::IQ4NL
                | GgmlType::IQ3S
                | GgmlType::IQ2S
                | GgmlType::IQ4XS
                | GgmlType::IQ1M
                | GgmlType::NVFP4
                | GgmlType::Q1_0 => {
                    let mut out = vec![0.0f32; ne];
                    tempura_kernels::ggml::dequantize::dequantize_row(
                        tensor_data,
                        &mut out,
                        convert_ggml_type(info.dtype),
                        ne,
                    );
                    out
                }
            };

            let mapped_name = map_gguf_name(&info.name, arch).unwrap_or_else(|| info.name.clone());
            // deepseek2 fused 3D expert tensors: also register per-expert
            // slices (contiguous in both the raw blob and the dequanted
            // floats -- the dequant kernels are elementwise-sequential).
            if let Some(parts) = split_fused_deepseek_exps(&info.name, &info.dims, byte_size) {
                let part_elems = ne / parts.len();
                for (name, _dims, off, len) in parts {
                    let mapped = map_gguf_name(&name, arch).unwrap_or_else(|| name.clone());
                    raw_tensors.insert(mapped.clone(), tensor_data[off..off + len].to_vec());
                    tensor_dtypes.insert(mapped.clone(), info.dtype);
                    let fo = off * ne / byte_size;
                    tensors.insert(mapped, floats[fo..fo + part_elems].to_vec());
                }
            }
            raw_tensors.insert(mapped_name.clone(), tensor_data.to_vec());
            tensor_dtypes.insert(mapped_name.clone(), info.dtype);
            tensors.insert(mapped_name, floats);
        }

        let vocab_size_from_embed = tensors.get("model.embed_tokens.weight").map(|t| {
            let hidden = get_usize_from_meta(&metadata, "embedding_length").unwrap_or(1);
            t.len().checked_div(hidden).unwrap_or(0)
        });

        let mut config = extract_config(&metadata)?;
        let tp_embedding_sliced = metadata.get("tempura.tp.embedding_sliced").is_some();
        if let Some(vs) = vocab_size_from_embed {
            if vs > 0 && !tp_embedding_sliced {
                config.vocab_size = vs;
            }
        }

        config.use_qk_norm = (0..config.num_layers)
            .any(|l| tensors.contains_key(&format!("model.layers.{l}.self_attn.q_norm.weight")));

        // Ternary attention weights (ternary-converted BitNet/Bonsai class,
        // e.g. Q2_0/TQ2_0-typed q_proj): the converter did NOT permute Q/K
        // and the model needs NEOX rope pairing. The quantized loader
        // (from_bytes_quantized) applies this same content-derived flip --
        // both loader routes must agree on rope_type for the same file
        // (the asymmetry was found by the engine TQ gate: the typed and
        // f32-dequant arms of ONE TQ2_0 GGUF disagreed end-to-end,
        // 2026-12-10).
        if tensor_dtypes.iter().any(|(name, dtype)| {
            name.contains("self_attn.q_proj") && matches!(dtype, GgmlType::Q2_0 | GgmlType::TQ2_0)
        }) && config.rope_type == crate::config::RopeType::Norm
        {
            config.rope_type = crate::config::RopeType::Neox;
        }

        // Gemma-4: the rope_freqs tensor [head_dim_full/2] carries 1.0 for
        // rotating NEOX pairs and 1e30 for frozen ones (llama.cpp's
        // proportional-rope-on-full-layers trick) -- count the live pairs.
        if let Some(g4) = &mut config.gemma4 {
            if let Some(freqs) = tensors.get("model.rope_freqs.weight") {
                let pairs = freqs.iter().filter(|f| **f < 1e20).count();
                if pairs > 0 {
                    g4.rot_pairs_full = pairs;
                }
            }
        }

        detect_and_apply_hybrid_layers(
            &mut config,
            &tensors.keys().map(|s| s.as_str()).collect::<Vec<_>>(),
            &metadata,
        );

        Ok(Self {
            mmap: None,
            tensors,
            raw_tensors,
            raw_tensor_dims: HashMap::new(),
            tensor_dtypes,
            f16_raw_tensors: HashMap::new(),
            mmap_ranges: HashMap::new(),
            config,
            metadata,
            nemo_tp_dims: None,
        })
    }
}

impl GgufLoader {
    pub fn to_quantized_weights(self) -> crate::weights::QuantizedWeights {
        let arch = self
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama");
        let q2_shapes = self.q2_tensor_shapes();
        let q4k_shapes = self.q4k_tensor_shapes();
        let q6k_shapes = self.q6k_tensor_shapes();
        let mut typed_tensors = HashMap::new();
        let mut f32_tensors = HashMap::new();

        for (name, dtype) in &self.tensor_dtypes {
            let key = map_gguf_name(name, arch).unwrap_or_else(|| name.clone());
            if let Some(f32_data) = self.tensors.get(name) {
                f32_tensors.insert(key, f32_data.clone());
            } else if let Some(raw) = self.raw_tensors.get(name) {
                if !self.mmap_ranges.contains_key(name) {
                    let ggml_type = convert_ggml_type(*dtype);
                    typed_tensors.insert(key, (ggml_type, raw.clone()));
                }
            }
        }

        for (name, data) in &self.f16_raw_tensors {
            let key = map_gguf_name(name, arch).unwrap_or_else(|| name.clone());
            f32_tensors.entry(key).or_insert_with(|| {
                let count = data.len() / 2;
                (0..count)
                    .map(|i| {
                        let bits = u16::from_le_bytes([data[i * 2], data[i * 2 + 1]]);
                        {
                            let sign = ((bits >> 15) & 1) as u32;
                            let exp = ((bits >> 10) & 0x1f) as u32;
                            let frac = (bits & 0x3ff) as u32;
                            if exp == 0 {
                                f32::from_bits(sign << 31)
                            } else if exp == 31 {
                                f32::from_bits((sign << 31) | (0xff << 23) | (frac << 13))
                            } else {
                                f32::from_bits((sign << 31) | ((exp + 112) << 23) | (frac << 13))
                            }
                        }
                    })
                    .collect()
            });
        }

        let mut qw = crate::weights::QuantizedWeights::new_typed(typed_tensors, f32_tensors);
        qw.hadamard = build_hadamard_runtime(&self.metadata, &self.config);

        if let Some(mmap) = self.mmap {
            for (name, &(off, len, dtype)) in &self.mmap_ranges {
                let key = map_gguf_name(name, arch).unwrap_or_else(|| name.clone());
                // Diagnostic: mmap tensors whose dtype has no registry
                // accessor are silently unreachable downstream (the 27B
                // lm_head hit the gemm zeros fallback this way).
                // TEMPURA_DEBUG_GGUF=1 lists them at load.
                if !matches!(
                    dtype,
                    GgmlType::TQ1_0
                        | GgmlType::TL1
                        | GgmlType::F16
                        | GgmlType::BF16
                        | GgmlType::Q4K
                        | GgmlType::Q6K
                        | GgmlType::Q2_0
                ) && std::env::var("TEMPURA_DEBUG_GGUF").is_ok()
                {
                    eprintln!("[gguf] {key} (gguf {name}) dtype {dtype:?}: no registry accessor");
                }
                match dtype {
                    // Real ggml TQ1_0/TQ2_0: the typed registry route (the
                    // upstream-Q2_0 pattern) -- mul_mat_q dispatches the
                    // C-vector-gated vec_dot/dequant pair. The pre-alignment
                    // code sent TQ1_0 bytes to the I2S/TL2 2-bit LUT route
                    // and left TQ2_0 mmap ranges unregistered.
                    GgmlType::TQ1_0 | GgmlType::TQ2_0 => {
                        qw.register_mmap_typed(key, off, len, convert_ggml_type(dtype));
                    }
                    GgmlType::TL1 => {
                        qw.register_mmap_i2s(key, off, len);
                    }
                    GgmlType::F16 => {
                        qw.register_mmap_f16(key, off, len);
                    }
                    GgmlType::BF16 => {
                        qw.register_mmap_bf16(key, off, len);
                    }
                    GgmlType::Q4K => {
                        qw.register_mmap_q4k(key, off, len);
                    }
                    GgmlType::Q6K => {
                        qw.register_mmap_q6k(key, off, len);
                    }
                    GgmlType::Q2_0 => {
                        // Upstream Q2_0 (Bonsai 2): serve through the typed
                        // registry path (get_typed -> mul_mat_q) instead of
                        // the legacy gen-1 PrismML LUT kernels (which parse
                        // the OLD QK=128/34 B layout).
                        qw.register_mmap_typed(key, off, len, convert_ggml_type(GgmlType::Q2_0));
                    }
                    // The qwen4 PLE table (any dtype, tens of GB) stays
                    // mmap-only; rows are gathered at lookup time.
                    GgmlType::F32 => {
                        qw.register_mmap_typed(key, off, len, convert_ggml_type(GgmlType::F32));
                    }
                    // The registry-covered quant types (qwen4's mixed
                    // Q8_0/Q5K/IQ* GGUFs; nemochonk's MXFP4_MOE experts —
                    // the #47 NEON vec_dot + the Q8_0 activation-quantized
                    // mul_mat_q path)
                    GgmlType::Q8_0
                    | GgmlType::Mxfp4
                    | GgmlType::Q5K
                    | GgmlType::Q2K
                    | GgmlType::Q3K
                    | GgmlType::IQ4NL
                    | GgmlType::IQ3S
                    | GgmlType::IQ2S
                    | GgmlType::IQ4XS
                    | GgmlType::IQ1S
                    | GgmlType::IQ1M => {
                        qw.register_mmap_typed(key, off, len, convert_ggml_type(dtype));
                    }
                    _ => {}
                }
            }
            qw.set_mmap(mmap);
        } else {
            for (name, data) in &self.f16_raw_tensors {
                let key = map_gguf_name(name, arch).unwrap_or_else(|| name.clone());
                qw.insert_f16(key, data.clone());
            }
        }

        // Build LUT-format (transposed) I2S/TL1 tensors for the shuffle-based
        // kernel. TQ1_0 (id 34) leaves this set: real ggml base-3 blocks are
        // NOT I2S 2-bit data (the pre-alignment code packed them here anyway
        // and shovelled base-3 bytes through the 2-bit LUT decoder).
        let mut i2s_shapes = std::collections::HashMap::new();
        for (name, dtype) in &self.tensor_dtypes {
            if matches!(dtype, GgmlType::I2S | GgmlType::TL1) {
                if let Some(info) = self.raw_tensor_dims.get(name) {
                    if info.len() >= 2 {
                        i2s_shapes.insert(name.clone(), (info[1] as usize, info[0] as usize));
                    }
                }
            }
        }
        if !i2s_shapes.is_empty() && std::env::var("TEMPURA_NO_TL2").is_err() {
            qw.build_tl2_from_i2s(&i2s_shapes);
        }

        if !q2_shapes.is_empty() {
            let t = std::time::Instant::now();
            qw.build_q2_lut_tiled(&q2_shapes);
            eprintln!(
                "[Q2_0] LUT tiled repack: {} tensors in {:.1}s",
                q2_shapes.len(),
                t.elapsed().as_secs_f64()
            );
        }

        if !q4k_shapes.is_empty() {
            qw.build_q4k_repacked(&q4k_shapes);
        }

        if !q6k_shapes.is_empty() {
            qw.build_q6k_repacked(&q6k_shapes);
        }

        qw
    }

    pub fn raw_tensor_dims_count(&self) -> usize {
        self.raw_tensor_dims.len()
    }
    pub fn mmap_ranges_count(&self) -> usize {
        self.mmap_ranges.len()
    }

    pub fn q4k_tensor_shapes(&self) -> HashMap<String, (usize, usize)> {
        let mut shapes = HashMap::new();
        let arch = self.arch_name();
        for (name, &(_, _, dtype)) in &self.mmap_ranges {
            if dtype == GgmlType::Q4K {
                if let Some(dims) = self.raw_tensor_dims.get(name) {
                    if dims.len() >= 2 {
                        let key = map_gguf_name(name, arch).unwrap_or_else(|| name.clone());
                        shapes.insert(key, (dims[1] as usize, dims[0] as usize));
                    }
                }
            }
        }
        for (name, dtype) in &self.tensor_dtypes {
            if *dtype == GgmlType::Q4K && !self.mmap_ranges.contains_key(name.as_str()) {
                if let Some(dims) = self.raw_tensor_dims.get(name) {
                    if dims.len() >= 2 {
                        let key = map_gguf_name(name, arch).unwrap_or_else(|| name.clone());
                        shapes.insert(key, (dims[1] as usize, dims[0] as usize));
                    }
                }
            }
        }
        shapes
    }

    pub fn q6k_tensor_shapes(&self) -> HashMap<String, (usize, usize)> {
        let mut shapes = HashMap::new();
        let arch = self.arch_name();
        for (name, &(_, _, dtype)) in &self.mmap_ranges {
            if dtype == GgmlType::Q6K {
                if let Some(dims) = self.raw_tensor_dims.get(name) {
                    if dims.len() >= 2 {
                        let key = map_gguf_name(name, arch).unwrap_or_else(|| name.clone());
                        shapes.insert(key, (dims[1] as usize, dims[0] as usize));
                    }
                }
            }
        }
        for (name, dtype) in &self.tensor_dtypes {
            if *dtype == GgmlType::Q6K && !self.mmap_ranges.contains_key(name.as_str()) {
                if let Some(dims) = self.raw_tensor_dims.get(name) {
                    if dims.len() >= 2 {
                        let key = map_gguf_name(name, arch).unwrap_or_else(|| name.clone());
                        shapes.insert(key, (dims[1] as usize, dims[0] as usize));
                    }
                }
            }
        }
        shapes
    }

    pub fn q2_tensor_shapes(&self) -> HashMap<String, (usize, usize)> {
        let mut shapes = HashMap::new();
        let arch = self.arch_name();
        let mut q2_count = 0usize;
        for (name, &(_, _, dtype)) in &self.mmap_ranges {
            if dtype == GgmlType::Q2_0 {
                // Type 42 is the UPSTREAM ggml Q2_0 (QK=64, 18 B) since
                // Bonsai 2 -- served through the typed registry path. The
                // legacy gen-1 PrismML layout (QK=128, 34 B) that fed the
                // LUT/tiled kernels is dropped: current llama.cpp cannot
                // load those files either.
                continue;
            }
        }
        shapes
    }

    pub fn tensor_dtype(&self, name: &str) -> Option<GgmlType> {
        self.tensor_dtypes.get(name).copied()
    }

    /// A parsed tensor's GGUF `ne` dims (fastest-varying first: ne[0] is
    /// the row length). The MLGRU loader's transposition gate — element
    /// counts cannot catch a transposed square projection, dims can
    /// (tempura#62: the M2 contract pins ne = [in, out]).
    pub fn tensor_dims(&self, name: &str) -> Option<&[u64]> {
        self.raw_tensor_dims.get(name).map(|v| v.as_slice())
    }
}

impl WeightLoader for GgufLoader {
    fn load_tensor(&self, name: &str) -> Result<Vec<f32>, LoadError> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| LoadError::MissingTensor(name.to_string()))
    }

    fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }
}

#[cfg(kani)]
mod kani_proofs {
    #[kani::proof]
    fn gguf_header_parse_in_bounds() {
        let data_len: usize = kani::any();
        kani::assume(data_len >= 24);
        let mut offset = 0usize;

        assert!(offset + 4 <= data_len);
        offset += 4;
        assert!(offset + 4 <= data_len);
        offset += 4;
        assert!(offset + 8 <= data_len);
        offset += 8;
        assert!(offset + 8 <= data_len);
        offset += 8;
        assert_eq!(offset, 24);
    }

    #[kani::proof]
    #[kani::unwind(9)]
    fn gguf_dequant_q4_0_block_size() {
        let num_elements: usize = kani::any();
        kani::assume(num_elements >= 32 && num_elements <= 256);
        kani::assume(num_elements % 32 == 0);

        let num_blocks = num_elements / 32;
        let block_size = 18;
        let total_bytes = num_blocks * block_size;

        for b in 0..num_blocks {
            let block_start = b * block_size;
            assert!(block_start + 2 <= total_bytes);
            assert!(block_start + 2 + 16 <= total_bytes);
        }
    }

    #[kani::proof]
    #[kani::unwind(9)]
    fn gguf_dequant_q8_0_block_size() {
        let num_elements: usize = kani::any();
        kani::assume(num_elements >= 32 && num_elements <= 256);
        kani::assume(num_elements % 32 == 0);

        let num_blocks = num_elements / 32;
        let block_size = 34;
        let total_bytes = num_blocks * block_size;

        for b in 0..num_blocks {
            let block_start = b * block_size;
            assert!(block_start + 2 <= total_bytes);
            assert!(block_start + 2 + 32 <= total_bytes);
        }
    }

    /// Prove Q6_K interleaved dequant maps all 256 elements without gaps.
    /// Layout: for each half (0..2), for l in 0..32:
    ///   y[y_off+l]    <- ql[ql_off+l] low + qh[qh_off+l] bits 0-1
    ///   y[y_off+l+32] <- ql[ql_off+l+32] low + qh[qh_off+l] bits 2-3
    ///   y[y_off+l+64] <- ql[ql_off+l] high + qh[qh_off+l] bits 4-5
    ///   y[y_off+l+96] <- ql[ql_off+l+32] high + qh[qh_off+l] bits 6-7
    #[kani::proof]
    fn gguf_dequant_q6k_covers_all_256() {
        let half: usize = kani::any();
        let l: usize = kani::any();
        kani::assume(half < 2);
        kani::assume(l < 32);

        let ql_off = half * 64;
        let qh_off = half * 32;
        let y_off = half * 128;

        let e0 = y_off + l;
        let e1 = y_off + l + 32;
        let e2 = y_off + l + 64;
        let e3 = y_off + l + 96;

        assert!(e0 < 256);
        assert!(e1 < 256);
        assert!(e2 < 256);
        assert!(e3 < 256);

        // All four elements are distinct
        assert!(e0 != e1 && e0 != e2 && e0 != e3);
        assert!(e1 != e2 && e1 != e3);
        assert!(e2 != e3);

        // ql access in bounds (128 bytes)
        assert!(ql_off + l < 128);
        assert!(ql_off + l + 32 < 128);

        // qh access in bounds (64 bytes)
        assert!(qh_off + l < 64);

        // scale access (16 bytes, indexed by half*8 + l/16 + {0,2,4,6})
        let is = l / 16;
        assert!(half * 8 + is < 16);
        assert!(half * 8 + is + 2 < 16);
        assert!(half * 8 + is + 4 < 16);
        assert!(half * 8 + is + 6 < 16);
    }

    /// Prove Q6_K 6-bit value reconstruction stays in range [0, 63].
    #[kani::proof]
    fn gguf_dequant_q6k_value_in_range() {
        let ql_byte: u8 = kani::any();
        let qh_byte: u8 = kani::any();
        let shift: u32 = kani::any();
        kani::assume(shift < 4);

        let low = ql_byte & 0x0F;
        let high = (qh_byte >> (shift * 2)) & 0x03;
        let q6 = low | (high << 4);

        assert!(q6 <= 63);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GGUF_ALIGNMENT: usize = 32;

    /// The type-39 collision (the nemochonk landmine): upstream GGUF maps
    /// file id 39 to MXFP4; bitnet.cpp maps it to its x86 I2S/TL2 LUT
    /// format. The loader resolves it PER-ARCH — gated both ways:
    /// a bitnet-arch file still loads 39 as I2S; any other arch (e.g.
    /// nemochonk's MXFP4_MOE experts) maps 39 to Mxfp4.
    #[test]
    fn test_type39_bitnet_vs_upstream() {
        // bitnet.cpp producers declare arch "bitnet"
        assert_eq!(GgmlType::from_u32(39, "bitnet").unwrap(), GgmlType::I2S);
        // the 36 alias stays I2S for bitnet files
        assert_eq!(GgmlType::from_u32(36, "bitnet").unwrap(), GgmlType::I2S);
        // upstream archs: 39 = MXFP4 (nemochonk's experts)
        assert_eq!(
            GgmlType::from_u32(39, "nemochonk").unwrap(),
            GgmlType::Mxfp4
        );
        assert_eq!(GgmlType::from_u32(39, "llama").unwrap(), GgmlType::Mxfp4);
        // MXFP4 size math: 32 elems per 17-byte block
        assert_eq!(tensor_data_size(GgmlType::Mxfp4, 32 * 96, &[]), 17 * 96);
        // the kernels-side mapping round-trips
        assert_eq!(
            convert_ggml_type(GgmlType::Mxfp4),
            tempura_kernels::ggml::GgmlType::MXFP4
        );
    }

    #[test]
    fn test_q2_0_gen1_layout_rejected_cleanly() {
        // 256 elements: upstream Q2_0 = 4 blocks x 18 B = 72 B; the
        // dropped gen-1 PrismML layout = 2 blocks x 34 B = 68 B.
        let gen1 = check_q2_0_layout(GgmlType::Q2_0, "t", 68, 256).unwrap_err();
        assert!(gen1.contains("gen-1 PrismML Q2_0"), "got: {gen1}");
        // Upstream size passes.
        assert!(check_q2_0_layout(GgmlType::Q2_0, "t", 72, 256).is_ok());
        // A larger-than-expected buffer is not this check's problem.
        assert!(check_q2_0_layout(GgmlType::Q2_0, "t", 80, 256).is_ok());
        // A short buffer that is NOT the gen-1 shape: corrupt-layout error.
        let corrupt = check_q2_0_layout(GgmlType::Q2_0, "t", 60, 256).unwrap_err();
        assert!(
            corrupt.contains("corrupt or unknown layout"),
            "got: {corrupt}"
        );
        // Other dtypes pass through untouched.
        assert!(check_q2_0_layout(GgmlType::Q8_0, "t", 60, 256).is_ok());
    }

    /// The loader's private legacy-quant dequants must match the
    /// kernels crate's ggml reference EXACTLY (the split-half nibble
    /// layout: qs[j] low nibble -> element j, high nibble -> j+16; qh
    /// bit i -> element i). The sequential 2j/2j+1 reading silently
    /// permutes weights within every 32-element block (found via
    /// gemma-3-1b's Q5_0 tensors, 2026-11-28).

    #[test]
    fn test_extract_config_gemma4() {
        // The unsloth gemma-4-E2B GGUF metadata shape: per-layer arrays,
        // dual head dims, shared KV layers, PLE, double-wide FFN array.
        let mut md: HashMap<String, GgufValue> = HashMap::new();
        let put = |md: &mut HashMap<String, GgufValue>, k: &str, v: GgufValue| {
            md.insert(k.to_string(), v);
        };
        put(
            &mut md,
            "general.architecture",
            GgufValue::String("gemma4".into()),
        );
        put(&mut md, "gemma4.embedding_length", GgufValue::U32(1536));
        put(
            &mut md,
            "gemma4.feed_forward_length",
            GgufValue::Array(
                [6144, 6144, 6144, 12288, 12288]
                    .iter()
                    .map(|v| GgufValue::U32(*v))
                    .collect(),
            ),
        );
        put(&mut md, "gemma4.attention.head_count", GgufValue::U32(8));
        put(&mut md, "gemma4.attention.head_count_kv", GgufValue::U32(1));
        put(&mut md, "gemma4.block_count", GgufValue::U32(5));
        put(&mut md, "gemma4.vocab_size", GgufValue::U32(1000));
        put(&mut md, "gemma4.context_length", GgufValue::U32(4096));
        put(&mut md, "gemma4.rope.freq_base", GgufValue::F32(1000000.0));
        put(
            &mut md,
            "gemma4.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-6),
        );
        put(&mut md, "gemma4.attention.key_length", GgufValue::U32(512));
        put(
            &mut md,
            "gemma4.attention.value_length",
            GgufValue::U32(512),
        );
        put(
            &mut md,
            "gemma4.attention.key_length_swa",
            GgufValue::U32(256),
        );
        put(
            &mut md,
            "gemma4.attention.value_length_swa",
            GgufValue::U32(256),
        );
        put(
            &mut md,
            "gemma4.attention.sliding_window",
            GgufValue::U32(512),
        );
        put(
            &mut md,
            "gemma4.attention.shared_kv_layers",
            GgufValue::U32(2),
        );
        put(
            &mut md,
            "gemma4.embedding_length_per_layer_input",
            GgufValue::U32(256),
        );
        put(
            &mut md,
            "gemma4.attention.sliding_window_pattern",
            GgufValue::Array(
                [1u32, 1, 1, 1, 0]
                    .iter()
                    .map(|v| GgufValue::U32(*v))
                    .collect(),
            ),
        );
        put(
            &mut md,
            "gemma4.final_logit_softcapping",
            GgufValue::F32(30.0),
        );
        put(
            &mut md,
            "gemma4.rope.freq_base_swa",
            GgufValue::F32(10000.0),
        );

        let c = extract_config(&md).unwrap();
        let g = c.gemma4.as_ref().expect("gemma4 extras");
        assert_eq!(c.architecture, crate::config::Architecture::Gemma);
        assert_eq!(c.hidden_act, crate::config::HiddenAct::GeGLU);
        assert_eq!(c.head_dim, 512);
        assert_eq!(g.head_dim_swa, 256);
        assert_eq!(g.head_dim_full, 512);
        assert_eq!(g.kv_shared_layers, 2);
        assert_eq!(g.ple_dim, 256);
        assert_eq!(g.ffn_sizes, vec![6144, 6144, 6144, 12288, 12288]);
        assert_eq!(g.swa_pattern, vec![true, true, true, true, false]);
        assert_eq!(c.rope_theta_swa, Some(10000.0));
        assert_eq!(c.layer_attn_scale(512), 1.0);
        // 3 own-KV slots; shared swa layer 3 reads slot 1, shared full
        // layer 4 reads slot 2.
        assert_eq!(c.kv_cache_slot_count(), 3);
        assert_eq!(c.layer_kv_slot(3), 1);
        assert_eq!(c.layer_kv_slot(4), 2);
        assert_eq!(c.intermediate_size, 6144);
        assert_eq!(c.final_logit_softcapping, Some(30.0));
        assert_eq!(c.rope_type, crate::config::RopeType::Neox);
    }

    #[test]
    fn test_q5k_dequant_matches_ggml_reference() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(20261129);
        const BLOCKS: usize = 16;
        let mut bytes: Vec<u8> = Vec::new();
        let mut blocks: Vec<tempura_kernels::ggml::blocks::BlockQ5K> = Vec::new();
        for _ in 0..BLOCKS {
            let d = rng.random::<u16>() & 0x3FFF;
            let dmin = rng.random::<u16>() & 0x3FFF;
            let scales: [u8; 12] = rng.random();
            let qh: [u8; 32] = rng.random();
            let qs: [u8; 128] = rng.random();
            bytes.extend_from_slice(&d.to_le_bytes());
            bytes.extend_from_slice(&dmin.to_le_bytes());
            bytes.extend_from_slice(&scales);
            bytes.extend_from_slice(&qh);
            bytes.extend_from_slice(&qs);
            blocks.push(tempura_kernels::ggml::blocks::BlockQ5K {
                d,
                dmin,
                scales,
                qh,
                qs,
            });
        }
        let mut ref_out = vec![0.0f32; BLOCKS * 256];
        tempura_kernels::ggml::dequantize::dequantize_row_q5_k(&blocks, &mut ref_out);
        let ours = dequant_q5k(&bytes, BLOCKS * 256);
        assert_eq!(
            ours, ref_out,
            "gguf_loader Q5_K dequant must be bit-exact vs the ggml reference"
        );
    }
    #[test]
    fn test_legacy_dequants_match_ggml_reference() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        use tempura_kernels::ggml::blocks::{BlockQ4_0, BlockQ4_1, BlockQ5_0, BlockQ5_1};
        let mut rng = StdRng::seed_from_u64(20261128);
        // Finite f16 only: NaN scales would make assert_eq fail on
        // NaN != NaN even when both sides match.
        let mut fin = |rng: &mut StdRng| rng.random::<u16>() & 0x3FFF;
        const BLOCKS: usize = 7;

        let mut blocks4_0: Vec<BlockQ4_0> = Vec::new();
        let mut bytes4_0: Vec<u8> = Vec::new();
        for _ in 0..BLOCKS {
            let d = fin(&mut rng);
            let qs: [u8; 16] = rng.random();
            bytes4_0.extend_from_slice(&d.to_le_bytes());
            bytes4_0.extend_from_slice(&qs);
            blocks4_0.push(BlockQ4_0 { d, qs });
        }
        let mut ref4_0 = vec![0.0f32; BLOCKS * 32];
        tempura_kernels::ggml::dequantize::dequantize_row_q4_0(&blocks4_0, &mut ref4_0);
        assert_eq!(dequant_q4_0(&bytes4_0, BLOCKS * 32), ref4_0);

        let mut blocks4_1: Vec<BlockQ4_1> = Vec::new();
        let mut bytes4_1: Vec<u8> = Vec::new();
        for _ in 0..BLOCKS {
            let d = fin(&mut rng);
            let m = fin(&mut rng);
            let qs: [u8; 16] = rng.random();
            bytes4_1.extend_from_slice(&d.to_le_bytes());
            bytes4_1.extend_from_slice(&m.to_le_bytes());
            bytes4_1.extend_from_slice(&qs);
            blocks4_1.push(BlockQ4_1 { d, m, qs });
        }
        let mut ref4_1 = vec![0.0f32; BLOCKS * 32];
        tempura_kernels::ggml::dequantize::dequantize_row_q4_1(&blocks4_1, &mut ref4_1);
        assert_eq!(dequant_q4_1(&bytes4_1, BLOCKS * 32), ref4_1);

        let mut blocks5_0: Vec<BlockQ5_0> = Vec::new();
        let mut bytes5_0: Vec<u8> = Vec::new();
        for _ in 0..BLOCKS {
            let d = fin(&mut rng);
            let qh: [u8; 4] = rng.random();
            let qs: [u8; 16] = rng.random();
            bytes5_0.extend_from_slice(&d.to_le_bytes());
            bytes5_0.extend_from_slice(&qh);
            bytes5_0.extend_from_slice(&qs);
            blocks5_0.push(BlockQ5_0 { d, qh, qs });
        }
        let mut ref5_0 = vec![0.0f32; BLOCKS * 32];
        tempura_kernels::ggml::dequantize::dequantize_row_q5_0(&blocks5_0, &mut ref5_0);
        assert_eq!(dequant_q5_0(&bytes5_0, BLOCKS * 32), ref5_0);

        let mut blocks5_1: Vec<BlockQ5_1> = Vec::new();
        let mut bytes5_1: Vec<u8> = Vec::new();
        for _ in 0..BLOCKS {
            let d = fin(&mut rng);
            let m = fin(&mut rng);
            let qh: [u8; 4] = rng.random();
            let qs: [u8; 16] = rng.random();
            bytes5_1.extend_from_slice(&d.to_le_bytes());
            bytes5_1.extend_from_slice(&m.to_le_bytes());
            bytes5_1.extend_from_slice(&qh);
            bytes5_1.extend_from_slice(&qs);
            blocks5_1.push(BlockQ5_1 { d, m, qh, qs });
        }
        let mut ref5_1 = vec![0.0f32; BLOCKS * 32];
        tempura_kernels::ggml::dequantize::dequantize_row_q5_1(&blocks5_1, &mut ref5_1);
        assert_eq!(dequant_q5_1(&bytes5_1, BLOCKS * 32), ref5_1);
    }

    #[test]
    fn test_map_gguf_name() {
        assert_eq!(
            map_gguf_name("token_embd.weight", "llama"),
            Some("model.embed_tokens.weight".into())
        );
        assert_eq!(
            map_gguf_name("output_norm.weight", "llama"),
            Some("model.norm.weight".into())
        );
        assert_eq!(
            map_gguf_name("output.weight", "llama"),
            Some("lm_head.weight".into())
        );
        assert_eq!(
            map_gguf_name("blk.0.attn_norm.weight", "llama"),
            Some("model.layers.0.input_layernorm.weight".into())
        );
        assert_eq!(
            map_gguf_name("blk.5.ffn_norm.weight", "llama"),
            Some("model.layers.5.post_attention_layernorm.weight".into())
        );
        assert_eq!(
            map_gguf_name("blk.12.attn_q.weight", "llama"),
            Some("model.layers.12.self_attn.q_proj.weight".into())
        );
        assert_eq!(
            map_gguf_name("blk.3.attn_k.weight", "llama"),
            Some("model.layers.3.self_attn.k_proj.weight".into())
        );
        assert_eq!(
            map_gguf_name("blk.3.attn_v.weight", "llama"),
            Some("model.layers.3.self_attn.v_proj.weight".into())
        );
        assert_eq!(
            map_gguf_name("blk.3.attn_output.weight", "llama"),
            Some("model.layers.3.self_attn.o_proj.weight".into())
        );
        assert_eq!(
            map_gguf_name("blk.7.ffn_gate.weight", "llama"),
            Some("model.layers.7.mlp.gate_proj.weight".into())
        );
        assert_eq!(
            map_gguf_name("blk.7.ffn_up.weight", "llama"),
            Some("model.layers.7.mlp.up_proj.weight".into())
        );
        assert_eq!(
            map_gguf_name("blk.7.ffn_down.weight", "llama"),
            Some("model.layers.7.mlp.down_proj.weight".into())
        );
        assert_eq!(map_gguf_name("blk.0.unknown.weight", "llama"), None);
        assert_eq!(map_gguf_name("some_random_tensor", "llama"), None);
    }

    #[test]
    fn test_map_gguf_name_deepseek2_mla() {
        assert_eq!(
            map_gguf_name("blk.0.attn_q_a.weight", "deepseek2"),
            Some("model.layers.0.self_attn.q_a_proj.weight".into())
        );
        assert_eq!(
            map_gguf_name("blk.0.attn_q_a_norm.weight", "deepseek2"),
            Some("model.layers.0.self_attn.q_a_layernorm.weight".into())
        );
        assert_eq!(
            map_gguf_name("blk.0.attn_kv_a_mqa.weight", "deepseek2"),
            Some("model.layers.0.self_attn.kv_a_proj_with_mqa.weight".into())
        );
        assert_eq!(
            map_gguf_name("blk.0.attn_kv_a_norm.weight", "deepseek2"),
            Some("model.layers.0.self_attn.kv_a_layernorm.weight".into())
        );
        assert_eq!(
            map_gguf_name("blk.3.attn_k_b.weight", "deepseek2"),
            Some("model.layers.3.self_attn.k_b_proj.weight".into())
        );
        assert_eq!(
            map_gguf_name("blk.3.attn_v_b.weight", "deepseek2"),
            Some("model.layers.3.self_attn.v_b_proj.weight".into())
        );
        assert_eq!(
            map_gguf_name("blk.9.ffn_gate_inp.weight", "deepseek2"),
            Some("model.layers.9.mlp.gate.weight".into())
        );
        assert_eq!(
            map_gguf_name("blk.9.ffn_gate_shexp.weight", "deepseek2"),
            Some("model.layers.9.mlp.shared_experts.gate_proj.weight".into())
        );
        // per-expert views (pre-split by split_fused_deepseek_exps)
        assert_eq!(
            map_gguf_name("blk.9.ffn_gate_exps.7.weight", "deepseek2"),
            Some("model.layers.9.mlp.experts.7.gate_proj.weight".into())
        );
        assert_eq!(
            map_gguf_name("blk.9.ffn_down_exps.63.weight", "deepseek2"),
            Some("model.layers.9.mlp.experts.63.down_proj.weight".into())
        );
    }

    #[test]
    fn test_split_fused_deepseek_exps() {
        // ggml ne = [n_embd, n_ff, n_expert]; blob expert-major
        let parts =
            split_fused_deepseek_exps("blk.1.ffn_gate_exps.weight", &[64, 32, 4], 4 * 32 * 64 * 2)
                .expect("split");
        assert_eq!(parts.len(), 4);
        assert_eq!(parts[0].0, "blk.1.ffn_gate_exps.0.weight");
        assert_eq!(parts[3].0, "blk.1.ffn_gate_exps.3.weight");
        assert_eq!(parts[0].1, vec![64, 32]);
        assert_eq!(parts[1].2, 32 * 64 * 2); // byte offset of expert 1
        assert_eq!(parts[0].3, 32 * 64 * 2);
        // 2D tensors and per-expert views are NOT split
        assert!(split_fused_deepseek_exps("blk.1.ffn_gate.weight", &[64, 32], 128).is_none());
        assert!(
            split_fused_deepseek_exps("blk.1.ffn_gate_exps.0.weight", &[64, 32, 4], 128).is_none()
        );
    }

    #[test]
    fn test_dequant_q8_0_identity() {
        let scale_bytes = 0x3C00u16.to_le_bytes();
        let mut block = Vec::new();
        block.extend_from_slice(&scale_bytes);
        for i in 0..32i8 {
            block.push(i as u8);
        }
        assert_eq!(block.len(), 34);

        let mut result = vec![0.0f32; 32];
        tempura_kernels::ggml::dequantize::dequantize_row(
            &block,
            &mut result,
            tempura_kernels::ggml::GgmlType::Q8_0,
            32,
        );
        assert_eq!(result.len(), 32);
        for i in 0..32 {
            assert!(
                (result[i] - i as f32).abs() < 1e-5,
                "index {i}: expected {i}, got {}",
                result[i]
            );
        }
    }

    #[test]
    fn test_dequant_q4_0_basic() {
        let scale_bytes = 0x3C00u16.to_le_bytes();
        let mut block = Vec::new();
        block.extend_from_slice(&scale_bytes);
        block.extend_from_slice(&[0x00; 16]);
        assert_eq!(block.len(), 18);

        let mut result = vec![0.0f32; 32];
        tempura_kernels::ggml::dequantize::dequantize_row(
            &block,
            &mut result,
            tempura_kernels::ggml::GgmlType::Q4_0,
            32,
        );
        assert_eq!(result.len(), 32);
        for i in 0..32 {
            assert!(
                (result[i] - (-8.0)).abs() < 1e-5,
                "index {i}: expected -8.0, got {}",
                result[i]
            );
        }
    }

    #[test]
    fn test_gguf_header_magic() {
        let mut data = Vec::new();
        data.extend_from_slice(b"NOTG");
        data.extend_from_slice(&3u32.to_le_bytes());
        data.extend_from_slice(&0u64.to_le_bytes());
        data.extend_from_slice(&0u64.to_le_bytes());

        let result = GgufLoader::from_bytes(&data);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.to_string().contains("invalid magic"));
    }

    #[test]
    fn test_gguf_header_version() {
        let mut data = Vec::new();
        data.extend_from_slice(b"GGUF");
        data.extend_from_slice(&2u32.to_le_bytes());
        data.extend_from_slice(&0u64.to_le_bytes());
        data.extend_from_slice(&0u64.to_le_bytes());

        let result = GgufLoader::from_bytes(&data);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.to_string().contains("unsupported GGUF version"));
    }

    fn build_minimal_gguf(
        metadata: &[(&str, u32, &[u8])],
        tensor_infos: &[(&str, &[u64], u32, u64)],
        tensor_data: &[u8],
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        buf.extend_from_slice(&(tensor_infos.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(metadata.len() as u64).to_le_bytes());

        for (key, vtype, vdata) in metadata {
            let key_bytes = key.as_bytes();
            buf.extend_from_slice(&(key_bytes.len() as u64).to_le_bytes());
            buf.extend_from_slice(key_bytes);
            buf.extend_from_slice(&vtype.to_le_bytes());
            buf.extend_from_slice(vdata);
        }

        for (name, dims, dtype, offset) in tensor_infos {
            let name_bytes = name.as_bytes();
            buf.extend_from_slice(&(name_bytes.len() as u64).to_le_bytes());
            buf.extend_from_slice(name_bytes);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in *dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&dtype.to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
        }

        let pad = (GGUF_ALIGNMENT - (buf.len() % GGUF_ALIGNMENT)) % GGUF_ALIGNMENT;
        buf.extend(std::iter::repeat_n(0u8, pad));

        buf.extend_from_slice(tensor_data);
        buf
    }

    fn u32_metadata_bytes(v: u32) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }

    /// THE IQ4_XS-8B e2e-garbage regression pin (2026-12-21): a GGUF whose
    /// token_embd.weight is IQ4_XS must dequant through the kernels ggml
    /// registry at load. The old zeros fallback silently zeroed every
    /// embedding row, so every logits row came out EXACTLY uniform (nll =
    /// scored * ln(vocab): the 8B measured 5998.5096 over 510 scored
    /// positions = 510 * ln(128256), ppl literally 128256) while
    /// llama-perplexity passed at 8.19 on the same file.
    #[test]
    fn test_iq4xs_embed_tokens_dequants_not_zeros() {
        let hidden: u64 = 512;
        let vocab: u64 = 2;
        let ne = (hidden * vocab) as usize;
        let n_blocks = ne / 256;
        // BlockIQ4XS: f16 d + scales_h + scales_l[4] + qs[128] = 136 B
        let mut tbytes = Vec::with_capacity(n_blocks * 136);
        for b in 0..n_blocks {
            tbytes.extend_from_slice(&0x3C00u16.to_le_bytes()); // f16 d = 0.5
            tbytes.extend_from_slice(&(((b as u16) + 1) << 8).to_le_bytes()); // scales_h
            tbytes.extend_from_slice(&[1u8, 3, 3, 7]); // scales_l[4]
            for i in 0..128 {
                tbytes.push(((b * 13 + i * 5) % 256) as u8); // qs nibbles
            }
        }
        let hs = u32_metadata_bytes(hidden as u32);
        let is = u32_metadata_bytes(128);
        let hc = u32_metadata_bytes(4);
        let hckv = u32_metadata_bytes(4);
        let bc = u32_metadata_bytes(2);
        let metadata: Vec<(&str, u32, &[u8])> = vec![
            ("llama.embedding_length", 4, &hs),
            ("llama.feed_forward_length", 4, &is),
            ("llama.attention.head_count", 4, &hc),
            ("llama.attention.head_count_kv", 4, &hckv),
            ("llama.block_count", 4, &bc),
        ];
        // GGUF dtype 23 = IQ4_XS
        let shape = [vocab, hidden];
        let tensor_infos = vec![("token_embd.weight", shape.as_slice(), 23u32, 0u64)];
        let data = build_minimal_gguf(&metadata, &tensor_infos, &tbytes);
        let loader = GgufLoader::from_bytes(&data).unwrap();

        let loaded = loader.load_tensor("model.embed_tokens.weight").unwrap();
        assert_eq!(loaded.len(), ne);
        // bit-exact vs the kernels registry rows (the same crossval'd
        // scalar dequant the typed-embedding path dispatches)
        let mut expect = vec![0.0f32; ne];
        tempura_kernels::ggml::dequantize::dequantize_row(
            &tbytes,
            &mut expect,
            tempura_kernels::ggml::GgmlType::IQ4XS,
            ne,
        );
        assert!(
            expect.iter().any(|v| *v != 0.0),
            "fixture must dequant to non-zero rows"
        );
        assert_eq!(loaded, expect, "IQ4_XS embed_tokens must dequant, not zero");
    }

    #[test]
    fn test_gguf_roundtrip_f32_tensor() {
        let values: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let tensor_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

        let hs = u32_metadata_bytes(64);
        let is = u32_metadata_bytes(128);
        let hc = u32_metadata_bytes(4);
        let hckv = u32_metadata_bytes(4);
        let bc = u32_metadata_bytes(2);

        let metadata: Vec<(&str, u32, &[u8])> = vec![
            ("llama.embedding_length", 4, &hs),
            ("llama.feed_forward_length", 4, &is),
            ("llama.attention.head_count", 4, &hc),
            ("llama.attention.head_count_kv", 4, &hckv),
            ("llama.block_count", 4, &bc),
        ];

        let tensor_infos = vec![("token_embd.weight", [4u64].as_slice(), 0u32, 0u64)];

        let data = build_minimal_gguf(&metadata, &tensor_infos, &tensor_bytes);
        let loader = GgufLoader::from_bytes(&data).unwrap();

        let loaded = loader.load_tensor("model.embed_tokens.weight").unwrap();
        assert_eq!(loaded, values);
    }

    fn f32_to_f16_bytes(v: f32) -> [u8; 2] {
        let bits = v.to_bits();
        let sign = (bits >> 31) & 1;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x7FFFFF;

        if exp == 0 {
            return ((sign << 15) as u16).to_le_bytes();
        }

        let new_exp = exp - 127 + 15;
        if new_exp <= 0 {
            return ((sign << 15) as u16).to_le_bytes();
        }
        if new_exp >= 31 {
            return (((sign << 15) | (0x1F << 10)) as u16).to_le_bytes();
        }
        let new_frac = frac >> 13;
        let h = ((sign << 15) | ((new_exp as u32) << 10) | new_frac) as u16;
        h.to_le_bytes()
    }

    /// EP round 29 loader fix: unsloth-style split GGUFs carry the metadata
    /// ONLY in shard 1 — a metadata-less CONTINUATION shard must merge
    /// (tensors only) instead of failing extract_config.
    #[test]
    fn test_split_gguf_shard2_without_metadata_merges() {
        let hs = u32_metadata_bytes(64);
        let is = u32_metadata_bytes(128);
        let hc = u32_metadata_bytes(4);
        let hckv = u32_metadata_bytes(4);
        let bc = u32_metadata_bytes(2);
        let metadata: Vec<(&str, u32, &[u8])> = vec![
            ("llama.embedding_length", 4, &hs),
            ("llama.feed_forward_length", 4, &is),
            ("llama.attention.head_count", 4, &hc),
            ("llama.attention.head_count_kv", 4, &hckv),
            ("llama.block_count", 4, &bc),
        ];
        let vals: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let tbytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();

        let dir = std::env::temp_dir();
        let p1 = dir.join("tempura-test-split-00001-of-00002.gguf");
        let p2 = dir.join("tempura-test-split-00002-of-00002.gguf");
        // shard 1: full metadata + one tensor
        let s1 = build_minimal_gguf(
            &metadata,
            &[("token_embd.weight", [4u64].as_slice(), 0u32, 0u64)],
            &tbytes,
        );
        std::fs::write(&p1, &s1).unwrap();
        // shard 2: NO metadata, second tensor
        let s2 = build_minimal_gguf(
            &[],
            &[("output.weight", [4u64].as_slice(), 0u32, 0u64)],
            &tbytes,
        );
        std::fs::write(&p2, &s2).unwrap();

        let loader = GgufLoader::from_path_quantized(&p1)
            .expect("split merge must tolerate a metadata-less shard 2");
        let a = loader.load_tensor("model.embed_tokens.weight").unwrap();
        let b = loader.load_tensor("model.output_norm.weight").map(|_| ());
        let _ = b; // name mapping details vary; the tensor EXISTS:
        let qw = loader.to_quantized_weights();
        assert!(
            qw.f32_tensor_names().iter().any(|n| n == "lm_head.weight"),
            "shard-2 tensor must be present (output.weight -> lm_head.weight): {:?}",
            qw.f32_tensor_names()
        );
        assert_eq!(a, vals);
        let _ = std::fs::remove_file(&p1);
        let _ = std::fs::remove_file(&p2);
    }

    #[test]
    fn test_dequant_q2k_zeros() {
        let block = vec![0u8; 84];
        let mut result = vec![0.0f32; 256];
        tempura_kernels::ggml::dequantize::dequantize_row(
            &block,
            &mut result,
            tempura_kernels::ggml::GgmlType::Q2K,
            256,
        );
        assert_eq!(result.len(), 256);
        for v in &result {
            assert_eq!(*v, 0.0);
        }
    }

    #[test]
    fn test_dequant_q2k_nonzero() {
        let mut block = vec![0u8; 84];
        let d_bytes = f32_to_f16_bytes(1.0);
        block[80] = d_bytes[0];
        block[81] = d_bytes[1];
        block[0] = 0x02; // scale=2, min=0 for sub-block 0
        block[16] = 0x01; // qs: first element q=1

        let mut result = vec![0.0f32; 256];
        tempura_kernels::ggml::dequantize::dequantize_row(
            &block,
            &mut result,
            tempura_kernels::ggml::GgmlType::Q2K,
            256,
        );
        assert_eq!(result.len(), 256);
        assert!((result[0] - 2.0).abs() < 1e-3, "got {}", result[0]);
        assert!((result[1] - 0.0).abs() < 1e-3, "got {}", result[1]);
    }

    #[test]
    fn test_dequant_q3k_zeros() {
        let block = vec![0u8; 110];
        let mut result = vec![0.0f32; 256];
        tempura_kernels::ggml::dequantize::dequantize_row(
            &block,
            &mut result,
            tempura_kernels::ggml::GgmlType::Q3K,
            256,
        );
        assert_eq!(result.len(), 256);
        for v in &result {
            assert_eq!(*v, 0.0);
        }
    }

    // Q3K nonzero test removed -- byte offsets are layout-dependent,
    // covered by ggml cross-validation tests in kernels/src/ggml/dequantize.rs

    #[test]
    fn test_dequant_q4k_zeros() {
        let block = vec![0u8; 144];
        let mut result = vec![0.0f32; 256];
        tempura_kernels::ggml::dequantize::dequantize_row(
            &block,
            &mut result,
            tempura_kernels::ggml::GgmlType::Q4K,
            256,
        );
        assert_eq!(result.len(), 256);
        for v in &result {
            assert_eq!(*v, 0.0);
        }
    }

    #[test]
    fn test_dequant_q4k_nonzero() {
        let mut block = vec![0u8; 144];
        let d_bytes = f32_to_f16_bytes(1.0);
        block[0] = d_bytes[0];
        block[1] = d_bytes[1];
        block[4] = 0x03; // scale for group 0 = 3
        block[16] = 0x52; // qs[0]: low nibble=2, high nibble=5

        let mut result = vec![0.0f32; 256];
        tempura_kernels::ggml::dequantize::dequantize_row(
            &block,
            &mut result,
            tempura_kernels::ggml::GgmlType::Q4K,
            256,
        );
        assert_eq!(result.len(), 256);
        // ggml Q4_K layout: low nibbles -> elements 0..31, high nibbles -> elements 32..63
        // result[0] = d * sc[0] * (qs[0] & 0xF) = 1.0 * 3 * 2 = 6.0
        assert!((result[0] - 6.0).abs() < 1e-3, "got {}", result[0]);
        // result[32] = d * sc[1] * (qs[0] >> 4) -- sc[1]=0 so result[32]=0
        // To test high nibble, set sc[1] too:
        // (not tested here, covered by cross-validation test below)
    }

    // Q5K zeros/nonzero tests removed -- the old raw-byte layout doesn't match
    // BlockQ5K #[repr(C)] field ordering. Covered by ggml cross-validation.

    #[test]
    fn test_dequant_q5_1_zeros() {
        let block = vec![0u8; 24];
        let mut result = vec![0.0f32; 32];
        tempura_kernels::ggml::dequantize::dequantize_row(
            &block,
            &mut result,
            tempura_kernels::ggml::GgmlType::Q5_1,
            32,
        );
        assert_eq!(result.len(), 32);
        for v in &result {
            assert_eq!(*v, 0.0);
        }
    }

    #[test]
    fn test_dequant_q5_1_nonzero() {
        let mut block = vec![0u8; 24];
        let s_bytes = f32_to_f16_bytes(1.0);
        block[0] = s_bytes[0];
        block[1] = s_bytes[1];
        let m_bytes = f32_to_f16_bytes(0.5);
        block[2] = m_bytes[0];
        block[3] = m_bytes[1];
        block[8] = 0x07; // low nibble = 7, high bit = 0 -> q = 7

        let mut result = vec![0.0f32; 32];
        tempura_kernels::ggml::dequantize::dequantize_row(
            &block,
            &mut result,
            tempura_kernels::ggml::GgmlType::Q5_1,
            32,
        );
        assert_eq!(result.len(), 32);
        assert!((result[0] - 7.5).abs() < 1e-3, "got {}", result[0]);
    }

    fn string_metadata_bytes(s: &str) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
        buf
    }

    #[test]
    fn test_gguf_architecture_detection_gpt2() {
        let values: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let tensor_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

        let arch_bytes = string_metadata_bytes("gpt2");
        let hs = u32_metadata_bytes(64);
        let is = u32_metadata_bytes(128);
        let hc = u32_metadata_bytes(4);
        let hckv = u32_metadata_bytes(4);
        let bc = u32_metadata_bytes(2);

        let metadata: Vec<(&str, u32, &[u8])> = vec![
            ("general.architecture", 8, &arch_bytes),
            ("gpt2.embedding_length", 4, &hs),
            ("gpt2.feed_forward_length", 4, &is),
            ("gpt2.attention.head_count", 4, &hc),
            ("gpt2.attention.head_count_kv", 4, &hckv),
            ("gpt2.block_count", 4, &bc),
        ];

        let tensor_infos = vec![("token_embd.weight", [4u64].as_slice(), 0u32, 0u64)];

        let data = build_minimal_gguf(&metadata, &tensor_infos, &tensor_bytes);
        let loader = GgufLoader::from_bytes(&data).unwrap();

        assert_eq!(
            loader.config.architecture,
            crate::config::Architecture::Gpt2
        );
        assert_eq!(loader.config.hidden_act, crate::config::HiddenAct::Gelu);
    }

    #[test]
    fn test_gguf_architecture_detection_gemma() {
        let values: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let tensor_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

        let arch_bytes = string_metadata_bytes("gemma");
        let hs = u32_metadata_bytes(64);
        let is = u32_metadata_bytes(128);
        let hc = u32_metadata_bytes(4);
        let hckv = u32_metadata_bytes(4);
        let bc = u32_metadata_bytes(2);

        let metadata: Vec<(&str, u32, &[u8])> = vec![
            ("general.architecture", 8, &arch_bytes),
            ("gemma.embedding_length", 4, &hs),
            ("gemma.feed_forward_length", 4, &is),
            ("gemma.attention.head_count", 4, &hc),
            ("gemma.attention.head_count_kv", 4, &hckv),
            ("gemma.block_count", 4, &bc),
        ];

        let tensor_infos = vec![("token_embd.weight", [4u64].as_slice(), 0u32, 0u64)];

        let data = build_minimal_gguf(&metadata, &tensor_infos, &tensor_bytes);
        let loader = GgufLoader::from_bytes(&data).unwrap();

        assert_eq!(
            loader.config.architecture,
            crate::config::Architecture::Gemma
        );
        assert_eq!(loader.config.hidden_act, crate::config::HiddenAct::GeGLU);
    }

    #[test]
    fn test_gguf_architecture_detection_phi() {
        let values: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let tensor_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

        let arch_bytes = string_metadata_bytes("phi3");
        let hs = u32_metadata_bytes(64);
        let is = u32_metadata_bytes(128);
        let hc = u32_metadata_bytes(4);
        let hckv = u32_metadata_bytes(4);
        let bc = u32_metadata_bytes(2);
        let sw = u32_metadata_bytes(262144);

        let metadata: Vec<(&str, u32, &[u8])> = vec![
            ("general.architecture", 8, &arch_bytes),
            ("phi3.embedding_length", 4, &hs),
            ("phi3.feed_forward_length", 4, &is),
            ("phi3.attention.head_count", 4, &hc),
            ("phi3.attention.head_count_kv", 4, &hckv),
            ("phi3.block_count", 4, &bc),
            // The Phi-3.5 GGUF carries the HF config's sliding_window
            // (262144 on the real model); llama.cpp reads it then zeroes
            // it (PR #13676) -- tempura keeps and applies it (#27).
            ("phi3.attention.sliding_window", 4, &sw),
        ];

        let tensor_infos = vec![("token_embd.weight", [4u64].as_slice(), 0u32, 0u64)];

        let data = build_minimal_gguf(&metadata, &tensor_infos, &tensor_bytes);
        let loader = GgufLoader::from_bytes(&data).unwrap();

        assert_eq!(loader.config.architecture, crate::config::Architecture::Phi);
        // phi3 is silu-gated in llama.cpp master (LLM_FFN_SWIGLU; Phi-3.5
        // config.json: hidden_act=silu) and SEQUENTIAL attn/FFN (phi2 was
        // parallel; phi3 switched -- llama.cpp models/phi3.cpp).
        assert_eq!(loader.config.hidden_act, crate::config::HiddenAct::SiluGate);
        assert!(!loader.config.parallel_attn_ffn);
        assert!(loader.config.use_layernorm);
        // The Phi class: a plain window with NO pattern is a window on
        // EVERY layer (HF builds one mask for all 32 layers; there is no
        // sliding_window_pattern in the Phi config).
        assert_eq!(loader.config.sliding_window, Some(262144));
        assert!(loader.config.sliding_window_pattern.is_none());
        for layer in 0..loader.config.num_layers {
            assert!(loader.config.layer_is_sliding(layer), "layer {layer}");
            assert_eq!(loader.config.layer_sliding_window(layer), Some(262144));
        }
    }

    #[test]
    fn test_gguf_sliding_window_zero_means_disabled() {
        // The llama.cpp n_swa>0 guard class (#27): a GGUF carrying
        // sliding_window=0 means "no window" -- Some(0) would reach the
        // kernels as a window masking the query's own position
        // (kv_start = kv_len - 0) and NaN the softmax.
        let values: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let tensor_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let arch_bytes = string_metadata_bytes("phi3");
        let hs = u32_metadata_bytes(64);
        let is = u32_metadata_bytes(128);
        let hc = u32_metadata_bytes(4);
        let hckv = u32_metadata_bytes(4);
        let bc = u32_metadata_bytes(2);
        let sw0 = u32_metadata_bytes(0);
        let metadata: Vec<(&str, u32, &[u8])> = vec![
            ("general.architecture", 8, &arch_bytes),
            ("phi3.embedding_length", 4, &hs),
            ("phi3.feed_forward_length", 4, &is),
            ("phi3.attention.head_count", 4, &hc),
            ("phi3.attention.head_count_kv", 4, &hckv),
            ("phi3.block_count", 4, &bc),
            ("phi3.attention.sliding_window", 4, &sw0),
        ];
        let tensor_infos = vec![("token_embd.weight", [4u64].as_slice(), 0u32, 0u64)];
        let data = build_minimal_gguf(&metadata, &tensor_infos, &tensor_bytes);
        let loader = GgufLoader::from_bytes(&data).unwrap();
        assert_eq!(loader.config.sliding_window, None);
        assert!(!loader.config.layer_is_sliding(0));
    }

    #[test]
    fn test_gguf_gemma_rmsnorm_offset_baked_by_converter() {
        let values: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let tensor_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

        let arch_bytes = string_metadata_bytes("gemma2");
        let hs = u32_metadata_bytes(64);
        let is = u32_metadata_bytes(128);
        let hc = u32_metadata_bytes(4);
        let hckv = u32_metadata_bytes(4);
        let bc = u32_metadata_bytes(2);

        let metadata: Vec<(&str, u32, &[u8])> = vec![
            ("general.architecture", 8, &arch_bytes),
            ("gemma2.embedding_length", 4, &hs),
            ("gemma2.feed_forward_length", 4, &is),
            ("gemma2.attention.head_count", 4, &hc),
            ("gemma2.attention.head_count_kv", 4, &hckv),
            ("gemma2.block_count", 4, &bc),
        ];

        let tensor_infos = vec![("token_embd.weight", [4u64].as_slice(), 0u32, 0u64)];

        let data = build_minimal_gguf(&metadata, &tensor_infos, &tensor_bytes);
        let loader = GgufLoader::from_bytes(&data).unwrap();

        assert_eq!(
            loader.config.architecture,
            crate::config::Architecture::Gemma
        );
        // The GGUF converter bakes the +1 into norm weights, so the runtime
        // offset must stay OFF (see the rmsnorm_offset field assignment).
        assert!(!loader.config.rmsnorm_offset);
        assert!(loader.config.embedding_scale);
        assert!(!loader.config.parallel_attn_ffn);
    }

    #[test]
    fn test_gguf_architecture_default_llama() {
        let values: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let tensor_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

        let hs = u32_metadata_bytes(64);
        let is = u32_metadata_bytes(128);
        let hc = u32_metadata_bytes(4);
        let hckv = u32_metadata_bytes(4);
        let bc = u32_metadata_bytes(2);

        let metadata: Vec<(&str, u32, &[u8])> = vec![
            ("llama.embedding_length", 4, &hs),
            ("llama.feed_forward_length", 4, &is),
            ("llama.attention.head_count", 4, &hc),
            ("llama.attention.head_count_kv", 4, &hckv),
            ("llama.block_count", 4, &bc),
        ];

        let tensor_infos = vec![("token_embd.weight", [4u64].as_slice(), 0u32, 0u64)];

        let data = build_minimal_gguf(&metadata, &tensor_infos, &tensor_bytes);
        let loader = GgufLoader::from_bytes(&data).unwrap();

        assert_eq!(
            loader.config.architecture,
            crate::config::Architecture::Llama
        );
        assert_eq!(loader.config.hidden_act, crate::config::HiddenAct::SiluGate);
    }

    #[test]
    fn test_extract_config_deepseek2() {
        let mut meta: HashMap<String, GgufValue> = HashMap::new();
        let mut kv = |k: &str, v: GgufValue| meta.insert(k.into(), v);
        kv(
            "general.architecture",
            GgufValue::String("deepseek2".into()),
        );
        kv("deepseek2.embedding_length", GgufValue::U32(2048));
        kv("deepseek2.feed_forward_length", GgufValue::U32(2048));
        kv("deepseek2.attention.head_count", GgufValue::U32(16));
        kv("deepseek2.attention.head_count_kv", GgufValue::U32(16));
        kv("deepseek2.block_count", GgufValue::U32(27));
        kv("deepseek2.vocab_size", GgufValue::U32(102400));
        kv("deepseek2.context_length", GgufValue::U32(163840));
        kv("deepseek2.attention.key_length", GgufValue::U32(576));
        kv("deepseek2.attention.value_length", GgufValue::U32(512));
        kv("deepseek2.attention.kv_lora_rank", GgufValue::U32(512));
        kv("deepseek2.attention.key_length_mla", GgufValue::U32(192));
        kv("deepseek2.attention.value_length_mla", GgufValue::U32(128));
        kv("deepseek2.rope.dimension_count", GgufValue::U32(64));
        kv("deepseek2.expert_count", GgufValue::U32(64));
        kv("deepseek2.expert_used_count", GgufValue::U32(6));
        kv("deepseek2.expert_shared_count", GgufValue::U32(2));
        kv("deepseek2.leading_dense_block_count", GgufValue::U32(1));
        kv("deepseek2.expert_feed_forward_length", GgufValue::U32(1536));
        kv(
            "deepseek2.rope.scaling.yarn_log_multiplier",
            GgufValue::F32(0.1),
        );

        let cfg = extract_config(&meta).unwrap();
        assert_eq!(cfg.architecture, crate::config::Architecture::DeepSeek);
        assert_eq!(cfg.num_kv_heads, 1, "MLA forces the MQA-shaped cache");
        assert_eq!(cfg.head_dim, 576, "cache row = kv_lora + qk_rope");
        let mla = cfg.mla.expect("mla config");
        assert_eq!(mla.kv_lora_rank, 512);
        assert_eq!(mla.qk_rope_head_dim, 64);
        assert_eq!(mla.qk_nope_head_dim, 128);
        assert_eq!(mla.v_head_dim, 128);
        assert_eq!(mla.q_head_dim, 192);
        assert_eq!(mla.q_lora_rank, 0, "lite: no q_lora key");
        assert!(
            (mla.yarn_log_mul - 1.0).abs() < 1e-6,
            "0.1 GGUF / 0.1 cancel"
        );
        let moe = cfg.deepseek_moe.expect("moe config");
        assert_eq!(moe.expert_intermediate_size, 1536);
        assert_eq!(moe.n_shared_experts, 2);
        assert_eq!(moe.leading_dense_layers, 1);
        assert!(!moe.sigmoid_gating, "V2: softmax gating");
        assert_eq!(cfg.n_experts, 64);
        assert_eq!(cfg.n_experts_used, 6);
        assert_eq!(cfg.rope_dim, Some(64));
    }
}

/// The ENGINE-LEVEL TQ GATE (2026-12-10, the engine TQ alignment round).
///
/// End-to-end wiring proof for REAL ggml TQ1_0 (id 34) / TQ2_0 (id 35):
/// a tiny llama-architecture GGUF carrying genuine TQ-typed projection
/// weights (built with a line-faithful port of llama.cpp's
/// quantize_row_tq{1,2}_0_ref encoders -- pinned BIT-EXACT against the
/// committed tests-ggml C vectors, see `tq_gate_encoder_matches_c_vectors`)
/// is loaded through BOTH production routes and forwarded:
///   - the mmap-quantized route (from_path_quantized ->
///     register_mmap_typed -> get_typed -> mul_mat_q, the corrected
///     C-vector-gated ggml registry kernels), and
///   - the f32 route (from_path -> dequant_tq{1,2} -> exact f32 matmul).
/// The two arms must agree within the Q8K-activation band and produce no
/// NaN; the typed arm must be bit-deterministic across sessions. The
/// pre-alignment behavior (id-34 bytes decoded as bitnet 2-bit I2S,
/// TQ2_0 decoded with the old wrong geometry) fails this gate outright.
#[cfg(test)]
mod tq_gate_tests {
    use super::*;
    use crate::pipeline::KernelPipeline;
    use crate::session::InferenceSession;
    use crate::trace::TraceLevel;

    // ---- llama.cpp reference encoders (pinned checkout 279ba5e9,
    // ggml/src/ggml-quants.c:2332 quantize_row_tq1_0_ref and
    // :2398 quantize_row_tq2_0_ref). f32->f16 is the kernels' RNE
    // helper == GGML_FP32_TO_FP16; lroundf == round half away from zero
    // == f32::round. ----

    /// C: q = ((uint16_t)q * 256 + 243 - 1) / 243 (ceiling division).
    fn ceil_div_243(q: u16) -> u8 {
        ((q as u32 * 256 + 242) / 243) as u8
    }

    fn fp32_to_fp16(v: f32) -> u16 {
        tempura_kernels::ggml::helpers::f32_to_f16(v)
    }

    /// Block: { qs[48], qh[4], f16 d } = 54 B per 256 elements. Element
    /// groups: qs bytes 0..32 cover elements m + n*32 (m<32, n<5), qs
    /// bytes 32..48 cover 160 + m + n*16 (m<16, n<5), qh bytes cover
    /// 240 + j + m*4 (j<4, m<4, first trit in the MOST significant
    /// position -- the q *= 3 shift).
    fn quantize_row_tq1_0_ref(x: &[f32]) -> Vec<u8> {
        assert_eq!(x.len() % 256, 0);
        let nb = x.len() / 256;
        let mut y = vec![0u8; nb * 54];
        for i in 0..nb {
            let xb = &x[i * 256..(i + 1) * 256];
            let mut amax = 0.0f32;
            for &v in xb {
                amax = amax.max(v.abs());
            }
            let d = amax;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let b = &mut y[i * 54..(i + 1) * 54];
            let d_bits = fp32_to_fp16(d);
            b[52] = d_bits as u8;
            b[53] = (d_bits >> 8) as u8;
            for m in 0..32 {
                let mut q: u16 = 0;
                for n in 0..5 {
                    let xi = (xb[m + n * 32] * id).round() as i32 + 1;
                    q = q * 3 + xi as u16;
                }
                b[m] = ceil_div_243(q);
            }
            for m in 0..16 {
                let mut q: u16 = 0;
                for n in 0..5 {
                    let xi = (xb[160 + m + n * 16] * id).round() as i32 + 1;
                    q = q * 3 + xi as u16;
                }
                b[32 + m] = ceil_div_243(q);
            }
            for j in 0..4 {
                let mut q: u16 = 0;
                for m in 0..4 {
                    let xi = (xb[240 + j + m * 4] * id).round() as i32 + 1;
                    q = q * 3 + xi as u16;
                }
                q *= 3; // shift the first value to the most significant trit
                b[48 + j] = ceil_div_243(q);
            }
        }
        y
    }

    /// Block: { qs[64], f16 d } = 66 B per 256 elements; byte m of each
    /// 32-byte group holds elements m + n*32 at bit-pair n (the ggml
    /// STRIDE geometry).
    fn quantize_row_tq2_0_ref(x: &[f32]) -> Vec<u8> {
        assert_eq!(x.len() % 256, 0);
        let nb = x.len() / 256;
        let mut y = vec![0u8; nb * 66];
        for i in 0..nb {
            let xb = &x[i * 256..(i + 1) * 256];
            let mut amax = 0.0f32;
            for &v in xb {
                amax = amax.max(v.abs());
            }
            let d = amax;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let b = &mut y[i * 66..(i + 1) * 66];
            let d_bits = fp32_to_fp16(d);
            b[64] = d_bits as u8;
            b[65] = (d_bits >> 8) as u8;
            for j in 0..2 {
                for m in 0..32 {
                    let mut q: u8 = 0;
                    for n in 0..4 {
                        let xi = (xb[j * 128 + m + n * 32] * id).round() as i32 + 1;
                        q += ((xi as u8) & 3) << (2 * n);
                    }
                    b[j * 32 + m] = q;
                }
            }
        }
        y
    }

    fn quant_row(src: &[f32], tq: GgmlType) -> Vec<u8> {
        match tq {
            GgmlType::TQ1_0 => quantize_row_tq1_0_ref(src),
            GgmlType::TQ2_0 => quantize_row_tq2_0_ref(src),
            _ => unreachable!(),
        }
    }

    // ---- minimal GGUF v3 writer -------------------------------------------

    fn push_u32(v: &mut Vec<u8>, x: u32) {
        v.extend_from_slice(&x.to_le_bytes());
    }
    fn push_u64(v: &mut Vec<u8>, x: u64) {
        v.extend_from_slice(&x.to_le_bytes());
    }
    fn push_str(v: &mut Vec<u8>, s: &str) {
        push_u64(v, s.len() as u64);
        v.extend_from_slice(s.as_bytes());
    }

    /// (name, dtype, ne = [k, n_rows], raw ggml-layout bytes)
    struct TestTensor {
        name: String,
        dtype: GgmlType,
        ne: [u64; 2],
        data: Vec<u8>,
    }

    fn write_gguf(path: &std::path::Path, tensors: &[TestTensor]) {
        let mut bin = Vec::new();
        push_u32(&mut bin, GGUF_MAGIC);
        push_u32(&mut bin, GGUF_VERSION);
        push_u64(&mut bin, tensors.len() as u64);
        push_u64(&mut bin, 11); // metadata kv count

        let mut meta_str = |bin: &mut Vec<u8>, key: &str, val: &str| {
            push_str(bin, key);
            push_u32(bin, 8); // string
            push_str(bin, val);
        };
        let mut meta_u32 = |bin: &mut Vec<u8>, key: &str, val: u32| {
            push_str(bin, key);
            push_u32(bin, 4); // u32
            push_u32(bin, val);
        };
        meta_str(&mut bin, "general.architecture", "llama");
        meta_str(&mut bin, "general.name", "tempura-tq-gate");
        meta_u32(&mut bin, "llama.context_length", 64);
        meta_u32(&mut bin, "llama.embedding_length", 256);
        meta_u32(&mut bin, "llama.block_count", 2);
        meta_u32(&mut bin, "llama.feed_forward_length", 512);
        meta_u32(&mut bin, "llama.attention.head_count", 4);
        meta_u32(&mut bin, "llama.attention.head_count_kv", 2);
        meta_u32(&mut bin, "llama.rope.dimension_count", 64);
        // f32 metadata value (type 6): rms epsilon
        push_str(&mut bin, "llama.attention.layer_norm_rms_epsilon");
        push_u32(&mut bin, 6);
        bin.extend_from_slice(&1e-5f32.to_le_bytes());
        meta_u32(&mut bin, "llama.vocab_size", 512);

        let mut offset_fixups: Vec<(usize, u64)> = Vec::new();
        for t in tensors {
            push_str(&mut bin, &t.name);
            push_u32(&mut bin, 2); // n_dims
            push_u64(&mut bin, t.ne[0]);
            push_u64(&mut bin, t.ne[1]);
            push_u32(&mut bin, t.dtype as u32);
            offset_fixups.push((bin.len(), t.data.len() as u64)); // patch slot
            push_u64(&mut bin, 0);
        }
        let data_start = bin.len().div_ceil(ALIGNMENT) * ALIGNMENT;
        bin.resize(data_start, 0);
        let mut rel: u64 = 0;
        for (i, t) in tensors.iter().enumerate() {
            let (slot, _) = offset_fixups[i];
            // GGUF tensor `offset` is RELATIVE to the aligned data start
            // (the loader re-adds data_start when it slices)
            bin[slot..slot + 8].copy_from_slice(&rel.to_le_bytes());
            bin.extend_from_slice(&t.data);
            rel += t.data.len() as u64;
        }
        std::fs::write(path, &bin).unwrap();
    }

    // ---- tiny model + f32 source rows --------------------------------------

    const H: usize = 256;
    const INTER: usize = 512;
    const Q_DIM: usize = 256; // 4 heads x 64
    const KV_DIM: usize = 128; // 2 kv heads x 64
    const VOCAB: usize = 512;
    const LAYERS: usize = 2;

    /// Deterministic small f32 row (the C generator's sine shape, so the
    /// encoder pin uses the exact committed src bytes).
    fn gen_activations(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let phase = (i as f32 + seed as f32) * 0.1;
                (phase.sin() * 0.5 + 0.1) as f32
            })
            .collect()
    }

    /// Build the tiny llama GGUF with every projection (and lm_head)
    /// quantized to `tq` (TQ1_0 or TQ2_0), norms/embeddings f32.
    fn build_tq_gguf(path: &std::path::Path, tq: GgmlType, row_seed: u32) {
        let mut row_seed = row_seed;
        let mut tensors: Vec<TestTensor> = Vec::new();
        // f32-source rows for a [n_rows, k] projection, quantized row-wise
        let mut quant_matrix = |tensors: &mut Vec<TestTensor>,
                                name: String,
                                n_rows: usize,
                                k: usize,
                                f32_seed: &mut u32| {
            let mut blob = Vec::new();
            for r in 0..n_rows {
                let row: Vec<f32> = (0..k)
                    .map(|i| {
                        let phase = ((r * k + i) as f32 + *f32_seed as f32) * 0.07;
                        (phase.sin() * 0.45).clamp(-0.9, 0.9)
                    })
                    .collect();
                blob.extend_from_slice(&quant_row(&row, tq));
            }
            *f32_seed = f32_seed.wrapping_add(39);
            tensors.push(TestTensor {
                name,
                dtype: tq,
                ne: [k as u64, n_rows as u64],
                data: blob,
            });
        };

        let embed: Vec<f32> = gen_activations(VOCAB * H, row_seed)
            .into_iter()
            .map(|v| v * 0.4)
            .collect();
        tensors.push(TestTensor {
            name: "model.embed_tokens.weight".into(),
            dtype: GgmlType::F32,
            ne: [H as u64, VOCAB as u64],
            data: embed.iter().flat_map(|v| v.to_le_bytes()).collect(),
        });
        let norm: Vec<f32> = vec![1.0; H];
        for l in 0..LAYERS {
            let p = format!("model.layers.{l}");
            tensors.push(TestTensor {
                name: format!("{p}.input_layernorm.weight"),
                dtype: GgmlType::F32,
                ne: [H as u64, 1],
                data: norm.iter().flat_map(|v| v.to_le_bytes()).collect(),
            });
            tensors.push(TestTensor {
                name: format!("{p}.post_attention_layernorm.weight"),
                dtype: GgmlType::F32,
                ne: [H as u64, 1],
                data: norm.iter().flat_map(|v| v.to_le_bytes()).collect(),
            });
            quant_matrix(
                &mut tensors,
                format!("{p}.self_attn.q_proj.weight"),
                Q_DIM,
                H,
                &mut row_seed,
            );
            quant_matrix(
                &mut tensors,
                format!("{p}.self_attn.k_proj.weight"),
                KV_DIM,
                H,
                &mut row_seed,
            );
            quant_matrix(
                &mut tensors,
                format!("{p}.self_attn.v_proj.weight"),
                KV_DIM,
                H,
                &mut row_seed,
            );
            quant_matrix(
                &mut tensors,
                format!("{p}.self_attn.o_proj.weight"),
                H,
                Q_DIM,
                &mut row_seed,
            );
            quant_matrix(
                &mut tensors,
                format!("{p}.mlp.gate_proj.weight"),
                INTER,
                H,
                &mut row_seed,
            );
            quant_matrix(
                &mut tensors,
                format!("{p}.mlp.up_proj.weight"),
                INTER,
                H,
                &mut row_seed,
            );
            quant_matrix(
                &mut tensors,
                format!("{p}.mlp.down_proj.weight"),
                H,
                INTER,
                &mut row_seed,
            );
        }
        tensors.push(TestTensor {
            name: "model.norm.weight".into(),
            dtype: GgmlType::F32,
            ne: [H as u64, 1],
            data: norm.iter().flat_map(|v| v.to_le_bytes()).collect(),
        });
        quant_matrix(
            &mut tensors,
            "lm_head.weight".into(),
            VOCAB,
            H,
            &mut row_seed,
        );
        assert_eq!(
            tensors.len(),
            3 + (LAYERS as usize) * 9,
            "unexpected tensor set for the fixed metadata count"
        );
        write_gguf(path, &tensors);
    }

    fn gate_dir() -> std::path::PathBuf {
        let d = std::path::Path::new("/tmp/opencode").join("tempura-tq-gate");
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn forward_quantized_route(loader: &mut Option<GgufLoader>, tokens: &[u32]) -> Vec<f32> {
        let cfg = loader.as_ref().unwrap().config.clone();
        let qw = loader.take().unwrap().to_quantized_weights();
        // PROJECTION-LEVEL BAND (immune to layer amplification): the
        // mmap-registered TQ bytes through mul_mat_q vs the same bytes
        // f32-dequanted and dotted exactly. Measured 1.7e-3 (the Q8K
        // activation class); gate 1e-2. A wrong-geometry decode (the
        // pre-alignment bug class) lands >= 10x above this seam's band
        // and cannot pass.
        {
            use tempura_kernels::ggml::{dequantize::dequantize_to_f32, mul_mat::mul_mat_q};
            let (dtype, w) = qw
                .get_typed("model.layers.1.mlp.gate_proj.weight")
                .expect("gate_proj must be typed");
            let act: Vec<f32> = (0..H as usize)
                .map(|i| ((i as f32) * 0.11).sin() * 0.5)
                .collect();
            let mut out_q = vec![0.0f32; INTER];
            let mut out_f = vec![0.0f32; INTER];
            mul_mat_q(dtype, w, &act, &mut out_q, 1, INTER, H as usize);
            let deq = dequantize_to_f32(dtype, w, INTER * H as usize);
            for j in 0..INTER {
                let mut acc = 0.0f32;
                for i in 0..H as usize {
                    acc += act[i] * deq[j * H as usize + i];
                }
                out_f[j] = acc;
            }
            let (mad_p, band_p) = class_band(&out_q, &out_f);
            eprintln!("[tq-gate] {dtype:?} projection band = {band_p:.6}");
            assert!(
                band_p < 1e-2,
                "{dtype:?}: projection-level band {band_p:.6} (MAD {mad_p:.6}) blows the Q8K class gate 1e-2"
            );
        }

        // ROUTE WIRING PROOFS: the TQ tensors must resolve through the
        // ggml typed registry, NOT the bitnet I2S buckets
        for name in [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.1.mlp.down_proj.weight",
            "lm_head.weight",
        ] {
            let (dtype, w) = qw
                .get_typed(name)
                .unwrap_or_else(|| panic!("{name} not typed"));
            assert!(
                dtype == tempura_kernels::ggml::GgmlType::TQ1_0
                    || dtype == tempura_kernels::ggml::GgmlType::TQ2_0,
                "{name}: expected a real ggml TQ dtype, got {dtype:?}"
            );
            assert!(w.len() > 0);
            assert!(
                qw.get_i2s(name).is_none(),
                "{name} must NOT resolve through the bitnet I2S route"
            );
            assert!(
                qw.get_tl2(name).is_none(),
                "{name} must NOT resolve through the TL2 LUT route"
            );
        }
        let mut model =
            crate::model::TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        model.quantized_weights = Some(qw);
        let mut session = InferenceSession::new(&cfg, TraceLevel::Off, 4);
        model.forward(&mut session, tokens)
    }

    fn forward_f32_route(loader: &mut Option<GgufLoader>, tokens: &[u32]) -> Vec<f32> {
        let cfg = loader.as_ref().unwrap().config.clone();
        let qw = loader.take().unwrap().to_quantized_weights();
        let mut model =
            crate::model::TransformerModel::new(cfg.clone(), KernelPipeline::cpu_verified());
        model.quantized_weights = Some(qw);
        let mut session = InferenceSession::new(&cfg, TraceLevel::Off, 4);
        model.forward(&mut session, tokens)
    }

    /// The repo's class-band metric (kernel-verify's compare_*_single):
    /// max-abs-diff / max-ref over the whole result vector -- robust on
    /// cancelling small values where per-element rel explodes.
    fn class_band(a: &[f32], b: &[f32]) -> (f32, f32) {
        let max_ref = a.iter().chain(b).map(|x| x.abs()).fold(0.0f32, f32::max);
        let mad = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        (mad, mad / max_ref)
    }

    /// The encoder port pinned BIT-EXACT against the committed llama.cpp
    /// C vectors (the crossval oracle data): encoding the REAL src f32
    /// rows must reproduce ggml's own encoder bytes exactly.
    #[test]
    fn tq_gate_encoder_matches_c_vectors() {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
        let ws = std::path::Path::new(&manifest)
            .parent()
            .unwrap_or(std::path::Path::new("."));
        let src = |name: &str| -> Vec<f32> {
            let raw = std::fs::read(ws.join("tests-ggml").join(name))
                .unwrap_or_else(|e| panic!("missing {name}: {e}"));
            raw.chunks(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let bytes =
            |name: &str| -> Vec<u8> { std::fs::read(ws.join("tests-ggml").join(name)).unwrap() };

        let tq2_src = src("tq2_0_src.bin");
        let tq2_enc = quantize_row_tq2_0_ref(&tq2_src);
        assert_eq!(tq2_enc.len(), 66);
        assert_eq!(
            tq2_enc,
            bytes("tq2_0_quantized.bin"),
            "TQ2_0 encoder port drifted from the llama.cpp C vector"
        );
        let tq1_src = src("tq1_0_src.bin");
        let tq1_enc = quantize_row_tq1_0_ref(&tq1_src);
        assert_eq!(tq1_enc.len(), 54);
        assert_eq!(
            tq1_enc,
            bytes("tq1_0_quantized.bin"),
            "TQ1_0 encoder port drifted from the llama.cpp C vector"
        );
    }

    fn run_tq_gate(tq: GgmlType) {
        let dir = gate_dir();
        let file = dir.join(match tq {
            GgmlType::TQ1_0 => "tiny-llama-tq1_0.gguf",
            GgmlType::TQ2_0 => "tiny-llama-tq2_0.gguf",
            _ => unreachable!(),
        });
        build_tq_gguf(&file, tq, 3);

        // Route 1: the production mmap-quantized loader (typed registry)
        let qloader = GgufLoader::from_path_quantized(&file)
            .expect("quantized loader must accept the TQ GGUF");
        // Route 2: the f32 loader (dequant_tq{1,2} -> exact f32)
        let floader = GgufLoader::from_path(&file).expect("f32 loader must accept the TQ GGUF");
        assert_eq!(qloader.config.vocab_size, VOCAB);
        assert_eq!(qloader.config.hidden_size, H);
        assert_eq!(qloader.config.num_layers as usize, LAYERS);

        let tokens: Vec<u32> = vec![7, 3, 91, 42, 17, 64, 128, 255];
        let mut q_opt = Some(qloader);
        let logits_q = forward_quantized_route(&mut q_opt, &tokens);
        assert_eq!(logits_q.len(), VOCAB);
        assert!(
            logits_q.iter().all(|v| v.is_finite()),
            "NaN/Inf logits on the typed TQ route"
        );
        // bit-determinism of the typed route (fresh loader + session)
        let qloader2 =
            GgufLoader::from_path_quantized(&file).expect("reload for determinism check");
        let mut q_opt2 = Some(qloader2);
        let logits_q2 = forward_quantized_route(&mut q_opt2, &tokens);
        assert_eq!(
            logits_q, logits_q2,
            "typed TQ route must be bit-deterministic"
        );

        let mut f_opt = Some(floader);
        let logits_f = forward_f32_route(&mut f_opt, &tokens);
        assert_eq!(logits_f.len(), VOCAB);
        assert!(
            logits_f.iter().all(|v| v.is_finite()),
            "NaN/Inf logits on the f32-dequant TQ route"
        );

        let (mad, band) = class_band(&logits_q, &logits_f);
        eprintln!(
            "[tq-gate] {tq:?}: MAD(typed vs f32-dequant)={mad:.6}, class band={band:.6} (gate 5e-2)"
        );
        // End-to-end band: the Q8K activation class amplified through 2
        // transformer layers + lm_head (measured 0.0144 / 0.0361 for
        // TQ1_0 / TQ2_0); the mapping class is pinned separately at the
        // projection seam above.
        assert!(
            band < 5e-2,
            "{tq:?}: typed-vs-f32 logits class band {band:.6} exceeds the depth-amplified Q8K gate 5e-2"
        );

        // Greedy-token agreement: both routes must pick the same argmax,
        // or the decision must be a near-tie (top-2 gap inside the band)
        let argmax2 = |l: &[f32]| {
            let mut first = (0usize, f32::MIN);
            let mut second = f32::MIN;
            for (i, &v) in l.iter().enumerate() {
                if v > first.1 {
                    second = first.1;
                    first = (i, v);
                } else if v > second {
                    second = v;
                }
            }
            (first, second)
        };
        let ((bi_q, _), _) = argmax2(&logits_q);
        let ((bi_f, bv_f), second_f) = argmax2(&logits_f);
        if bi_f != bi_q {
            let gap = bv_f - second_f;
            assert!(
                gap < 10.0 * mad,
                "{tq:?}: greedy tokens diverged (typed {bi_q} vs f32 {bi_f}) with top-2 gap {gap:.6} >> band {mad:.6}"
            );
        }
        let _ = std::fs::remove_file(&file);
    }

    #[test]
    fn tq_gate_tq2_0_end_to_end() {
        run_tq_gate(GgmlType::TQ2_0);
    }

    #[test]
    fn tq_gate_tq1_0_end_to_end() {
        run_tq_gate(GgmlType::TQ1_0);
    }
}
