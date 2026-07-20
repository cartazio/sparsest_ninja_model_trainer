//! Minimal hand-rolled binary (de)serialization for checkpoint/resume.
//! No serde/bytemuck (fast compile). Format per array: [u64 count][count × little-endian].
//!
//! G1: adds MAGIC + SCHEMA + KIND header. v5 checkpoints (headerless) fail loudly.
use std::io::{Read, Write};

pub const MAGIC:  [u8; 8] = *b"SPCMLCKP";
pub const SCHEMA: u32 = 9; // v8=complete mini shape; v9=Gemma-4 hybrid projection/norm state
pub const KIND_TRANSFORMER: u32 = 0x54524146;       // 'TRAF'
pub const KIND_MLP:         u32 = 0x4D4C5042;       // 'MLPB'

pub fn write_header(w: &mut impl Write, kind: u32) {
    w.write_all(&MAGIC).unwrap();
    w.write_all(&SCHEMA.to_le_bytes()).unwrap();
    w.write_all(&kind.to_le_bytes()).unwrap();
}
pub fn read_header(r: &mut impl Read, expected_kind: u32) -> Result<u32, String> {
    let mut m = [0u8; 8]; r.read_exact(&mut m).map_err(|e| e.to_string())?;
    if m != MAGIC { return Err(format!("bad magic {m:?} (headerless v5 ckpt or foreign file)")); }
    let mut b4 = [0u8; 4]; r.read_exact(&mut b4).map_err(|e| e.to_string())?;
    let ver = u32::from_le_bytes(b4);
    if !(6..=SCHEMA).contains(&ver) {
        return Err(format!("checkpoint schema v{ver}, build accepts v6..v{SCHEMA}"));
    }
    r.read_exact(&mut b4).map_err(|e| e.to_string())?;
    let k = u32::from_le_bytes(b4);
    if k != expected_kind { return Err(format!("checkpoint kind {k:#x}, expected {expected_kind:#x}")); }
    Ok(ver)
}

pub fn wsc(w: &mut impl Write, x: u64) { w.write_all(&x.to_le_bytes()).unwrap(); }
pub fn rsc(r: &mut impl Read) -> u64 { let mut b = [0u8; 8]; r.read_exact(&mut b).unwrap(); u64::from_le_bytes(b) }

pub fn wf32(w: &mut impl Write, x: &[f32]) {
    wsc(w, x.len() as u64);
    for &v in x { w.write_all(&v.to_le_bytes()).unwrap(); }
}
pub fn rf32(r: &mut impl Read) -> Vec<f32> {
    let n = rsc(r) as usize;
    let mut v = Vec::with_capacity(n);
    let mut b = [0u8; 4];
    for _ in 0..n { r.read_exact(&mut b).unwrap(); v.push(f32::from_le_bytes(b)); }
    v
}
pub fn wu32(w: &mut impl Write, x: &[u32]) {
    wsc(w, x.len() as u64);
    for &v in x { w.write_all(&v.to_le_bytes()).unwrap(); }
}
pub fn ru32(r: &mut impl Read) -> Vec<u32> {
    let n = rsc(r) as usize;
    let mut v = Vec::with_capacity(n);
    let mut b = [0u8; 4];
    for _ in 0..n { r.read_exact(&mut b).unwrap(); v.push(u32::from_le_bytes(b)); }
    v
}
