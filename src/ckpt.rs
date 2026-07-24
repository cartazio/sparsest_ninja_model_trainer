//! Minimal hand-rolled binary (de)serialization for checkpoint/resume.
//! No serde/bytemuck (fast compile). Format per array: [u64 count][count × little-endian].
use std::io::{Read, Write};

/// Repeated outside every CBOR record so a recovery scan can regain alignment after
/// arbitrary damaged bytes. This is deliberately not the whole-file checkpoint magic.
pub const CBOR_FRAME_MAGIC: [u8; 16] = *b"SPCMLCBORFRAME1!";
const CBOR_FRAME_HEADER_BYTES: usize = CBOR_FRAME_MAGIC.len() + 4 + 8 + 8 + 8 + 32;
pub const DEFAULT_MAX_CBOR_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// TODO(naming): these are provisional recovery-boundary names. The wire mechanism and
/// invariants are intentional; public nomenclature can change with the model migration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecoveredCborFrame<'a> {
    pub offset: usize,
    pub record_kind: u32,
    pub sequence: u64,
    pub payload: &'a [u8],
}

/// TODO(naming): provisional inventory returned by an unsafe recovery scan.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CborRecoveryInventory<'a> {
    pub recovered: Vec<RecoveredCborFrame<'a>>,
    pub rejected: Vec<CborRecoveryRejection>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CborRecoveryRejection {
    pub offset: usize,
    pub reason: String,
}

fn validate_single_cbor_item(payload: &[u8]) -> Result<(), String> {
    let mut decoder = minicbor::Decoder::new(payload);
    decoder
        .skip()
        .map_err(|error| format!("invalid CBOR payload: {error}"))?;
    if decoder.position() != payload.len() {
        return Err(format!(
            "CBOR payload has {} trailing bytes",
            payload.len() - decoder.position(),
        ));
    }
    Ok(())
}

/// Write one independently recoverable CBOR record.
///
/// Length and its bitwise complement cheaply reject most false resynchronization markers;
/// SHA3-256 authenticates the complete payload. CBOR validity is checked before any bytes
/// are emitted so a writer cannot create a structurally valid frame containing junk.
pub fn write_cbor_frame(
    writer: &mut impl Write,
    record_kind: u32,
    sequence: u64,
    payload: &[u8],
) -> Result<(), String> {
    if payload.len() > DEFAULT_MAX_CBOR_FRAME_BYTES {
        return Err(format!(
            "CBOR frame payload {} exceeds limit {}",
            payload.len(),
            DEFAULT_MAX_CBOR_FRAME_BYTES,
        ));
    }
    validate_single_cbor_item(payload)?;
    let length = u64::try_from(payload.len())
        .map_err(|_| "CBOR frame payload length does not fit u64".to_owned())?;
    let digest = crate::keccak::sha3_256(payload);
    writer
        .write_all(&CBOR_FRAME_MAGIC)
        .map_err(|error| error.to_string())?;
    writer
        .write_all(&record_kind.to_le_bytes())
        .map_err(|error| error.to_string())?;
    writer
        .write_all(&sequence.to_le_bytes())
        .map_err(|error| error.to_string())?;
    writer
        .write_all(&length.to_le_bytes())
        .map_err(|error| error.to_string())?;
    writer
        .write_all(&(!length).to_le_bytes())
        .map_err(|error| error.to_string())?;
    writer
        .write_all(&digest)
        .map_err(|error| error.to_string())?;
    writer
        .write_all(payload)
        .map_err(|error| error.to_string())?;
    Ok(())
}

fn read_u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("checked frame header"),
    )
}

fn read_u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        bytes[offset..offset + 8]
            .try_into()
            .expect("checked frame header"),
    )
}

/// Scan untrusted bytes for independently valid frames. "Unsafe" recovery is semantic:
/// this function may skip corrupt records and return an incomplete inventory, but it never
/// relaxes allocation bounds, length consistency, SHA3, or CBOR structural validation.
pub fn scan_cbor_frames(bytes: &[u8], maximum_payload_bytes: usize) -> CborRecoveryInventory<'_> {
    let mut inventory = CborRecoveryInventory::default();
    let mut cursor = 0usize;
    while let Some(relative) = bytes[cursor..]
        .windows(CBOR_FRAME_MAGIC.len())
        .position(|candidate| candidate == CBOR_FRAME_MAGIC)
    {
        let offset = cursor + relative;
        let reject = |inventory: &mut CborRecoveryInventory<'_>, reason: String| {
            inventory
                .rejected
                .push(CborRecoveryRejection { offset, reason });
        };
        let Some(header_end) = offset.checked_add(CBOR_FRAME_HEADER_BYTES) else {
            reject(&mut inventory, "frame header offset overflow".to_owned());
            break;
        };
        if header_end > bytes.len() {
            reject(&mut inventory, "truncated frame header".to_owned());
            break;
        }

        let fields = offset + CBOR_FRAME_MAGIC.len();
        let record_kind = read_u32_at(bytes, fields);
        let sequence = read_u64_at(bytes, fields + 4);
        let length = read_u64_at(bytes, fields + 12);
        let complement = read_u64_at(bytes, fields + 20);
        if complement != !length {
            reject(
                &mut inventory,
                "frame length complement mismatch".to_owned(),
            );
            cursor = offset + 1;
            continue;
        }
        let Ok(length) = usize::try_from(length) else {
            reject(&mut inventory, "frame length does not fit usize".to_owned());
            cursor = offset + 1;
            continue;
        };
        if length > maximum_payload_bytes {
            reject(
                &mut inventory,
                format!("frame payload {length} exceeds recovery limit {maximum_payload_bytes}"),
            );
            cursor = offset + 1;
            continue;
        }
        let Some(frame_end) = header_end.checked_add(length) else {
            reject(&mut inventory, "frame end offset overflow".to_owned());
            cursor = offset + 1;
            continue;
        };
        if frame_end > bytes.len() {
            reject(&mut inventory, "truncated frame payload".to_owned());
            cursor = offset + 1;
            continue;
        }

        let digest_offset = fields + 28;
        let payload = &bytes[header_end..frame_end];
        if bytes[digest_offset..digest_offset + 32] != crate::keccak::sha3_256(payload) {
            reject(&mut inventory, "frame SHA3-256 mismatch".to_owned());
            cursor = offset + 1;
            continue;
        }
        if let Err(reason) = validate_single_cbor_item(payload) {
            reject(&mut inventory, reason);
            cursor = offset + 1;
            continue;
        }
        inventory.recovered.push(RecoveredCborFrame {
            offset,
            record_kind,
            sequence,
            payload,
        });
        cursor = frame_end;
    }
    inventory
}

pub const MAGIC: [u8; 8] = *b"SPCMLCKP";
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatVersion {
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub d: u32,
}

impl std::fmt::Display for FormatVersion {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}.{}.{}.{}", self.a, self.b, self.c, self.d)
    }
}

/// PVP semantics: A.B is the major format; C is a compatible extension; D is an
/// encoding-preserving bug-fix release.
pub const FORMAT_VERSION: FormatVersion = FormatVersion {
    a: 1,
    b: 1,
    c: 0,
    d: 0,
};
pub const KIND_TRANSFORMER: u32 = 0x54524146; // 'TRAF'
pub const KIND_MLP: u32 = 0x4D4C5042; // 'MLPB'
pub const LOOP_STATE_MAGIC: u64 = 0xC0DE_5200_C0DE_5200;

pub fn write_header<W: Write + ?Sized>(w: &mut W, kind: u32) {
    write_header_version(w, kind, FORMAT_VERSION);
}

fn write_header_version<W: Write + ?Sized>(w: &mut W, kind: u32, version: FormatVersion) {
    w.write_all(&MAGIC).unwrap();
    for component in [version.a, version.b, version.c, version.d] {
        w.write_all(&component.to_le_bytes()).unwrap();
    }
    w.write_all(&kind.to_le_bytes()).unwrap();
}

pub fn read_header<R: Read + ?Sized>(r: &mut R, expected_kind: u32) -> Result<FormatVersion, String> {
    let mut m = [0u8; 8];
    r.read_exact(&mut m).map_err(|e| e.to_string())?;
    if m != MAGIC {
        return Err(format!("bad checkpoint magic {m:?}"));
    }
    let mut components = [0u32; 4];
    for component in &mut components {
        let mut bytes = [0u8; 4];
        r.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        *component = u32::from_le_bytes(bytes);
    }
    let version = FormatVersion {
        a: components[0],
        b: components[1],
        c: components[2],
        d: components[3],
    };
    if (version.a, version.b) != (FORMAT_VERSION.a, FORMAT_VERSION.b) {
        return Err(format!(
            "checkpoint format {version}; build requires major {}.{}",
            FORMAT_VERSION.a, FORMAT_VERSION.b,
        ));
    }
    if version.c > FORMAT_VERSION.c {
        return Err(format!(
            "checkpoint format {version}; build understands compatible minor versions through {}",
            FORMAT_VERSION.c,
        ));
    }
    let mut b4 = [0u8; 4];
    r.read_exact(&mut b4).map_err(|e| e.to_string())?;
    let k = u32::from_le_bytes(b4);
    if k != expected_kind {
        return Err(format!(
            "checkpoint kind {k:#x}, expected {expected_kind:#x}"
        ));
    }
    Ok(version)
}

pub fn write_string<W: Write + ?Sized>(w: &mut W, value: &str) {
    wsc(w, value.len() as u64);
    w.write_all(value.as_bytes()).unwrap();
}

pub fn read_string<R: Read + ?Sized>(r: &mut R, maximum_bytes: usize, label: &str) -> Result<String, String> {
    let mut length = [0u8; 8];
    r.read_exact(&mut length)
        .map_err(|error| format!("{label} length: {error}"))?;
    let length = usize::try_from(u64::from_le_bytes(length))
        .map_err(|_| format!("{label} length does not fit usize"))?;
    if length > maximum_bytes {
        return Err(format!(
            "{label} length {length} exceeds limit {maximum_bytes}"
        ));
    }
    let mut bytes = vec![0u8; length];
    r.read_exact(&mut bytes)
        .map_err(|error| format!("{label}: {error}"))?;
    String::from_utf8(bytes).map_err(|error| format!("{label} is not UTF-8: {error}"))
}

pub fn wsc<W: Write + ?Sized>(w: &mut W, x: u64) {
    w.write_all(&x.to_le_bytes()).unwrap();
}
pub fn rsc<R: Read + ?Sized>(r: &mut R) -> u64 {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).unwrap();
    u64::from_le_bytes(b)
}

pub fn wf32<W: Write + ?Sized>(w: &mut W, x: &[f32]) {
    wsc(w, x.len() as u64);
    for &v in x {
        w.write_all(&v.to_le_bytes()).unwrap();
    }
}
pub fn rf32<R: Read + ?Sized>(r: &mut R) -> Vec<f32> {
    let n = rsc(r) as usize;
    let mut v = Vec::with_capacity(n);
    let mut b = [0u8; 4];
    for _ in 0..n {
        r.read_exact(&mut b).unwrap();
        v.push(f32::from_le_bytes(b));
    }
    v
}
pub fn wu32<W: Write + ?Sized>(w: &mut W, x: &[u32]) {
    wsc(w, x.len() as u64);
    for &v in x {
        w.write_all(&v.to_le_bytes()).unwrap();
    }
}
pub fn ru32<R: Read + ?Sized>(r: &mut R) -> Vec<u32> {
    let n = rsc(r) as usize;
    let mut v = Vec::with_capacity(n);
    let mut b = [0u8; 4];
    for _ in 0..n {
        r.read_exact(&mut b).unwrap();
        v.push(u32::from_le_bytes(b));
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pvp_header_round_trips_and_patch_does_not_change_encoding_compatibility() {
        let mut bytes = Vec::new();
        write_header_version(
            &mut bytes,
            KIND_TRANSFORMER,
            FormatVersion {
                d: 37,
                ..FORMAT_VERSION
            },
        );
        let found = read_header(&mut bytes.as_slice(), KIND_TRANSFORMER).unwrap();
        assert_eq!(
            found,
            FormatVersion {
                d: 37,
                ..FORMAT_VERSION
            }
        );
    }

    #[test]
    fn pvp_header_rejects_a_different_major_pair() {
        let mut bytes = Vec::new();
        write_header_version(
            &mut bytes,
            KIND_TRANSFORMER,
            FormatVersion {
                b: FORMAT_VERSION.b + 1,
                ..FORMAT_VERSION
            },
        );
        let error = read_header(&mut bytes.as_slice(), KIND_TRANSFORMER).unwrap_err();
        assert!(error.contains("requires major"));
    }

    #[test]
    fn bounded_strings_reject_oversized_fields_before_allocation() {
        let mut bytes = Vec::new();
        wsc(&mut bytes, 1024);
        let error = read_string(&mut bytes.as_slice(), 64, "source digest").unwrap_err();
        assert!(error.contains("exceeds limit"));
    }

    fn cbor_map(label: &str, value: u64) -> Vec<u8> {
        let mut payload = Vec::new();
        minicbor::Encoder::new(&mut payload)
            .map(1)
            .unwrap()
            .str(label)
            .unwrap()
            .u64(value)
            .unwrap();
        payload
    }

    #[test]
    fn framed_cbor_round_trips_with_kind_sequence_and_sha3() {
        let payload = cbor_map("step", 37);
        let mut bytes = Vec::new();
        write_cbor_frame(&mut bytes, 9, 41, &payload).unwrap();
        let inventory = scan_cbor_frames(&bytes, DEFAULT_MAX_CBOR_FRAME_BYTES);
        assert!(inventory.rejected.is_empty());
        assert_eq!(
            inventory.recovered,
            vec![RecoveredCborFrame {
                offset: 0,
                record_kind: 9,
                sequence: 41,
                payload: &payload,
            }]
        );
    }

    #[test]
    fn recovery_resynchronizes_after_corruption_and_salvages_later_record() {
        let first = cbor_map("tensor", 1);
        let second = cbor_map("tensor", 2);
        let mut bytes = Vec::new();
        write_cbor_frame(&mut bytes, 7, 0, &first).unwrap();
        let corrupt_payload_byte = CBOR_FRAME_HEADER_BYTES + first.len() - 1;
        bytes[corrupt_payload_byte] ^= 0x40;
        bytes.extend_from_slice(b"damaged bytes between records");
        write_cbor_frame(&mut bytes, 7, 1, &second).unwrap();

        let inventory = scan_cbor_frames(&bytes, DEFAULT_MAX_CBOR_FRAME_BYTES);
        assert_eq!(inventory.rejected.len(), 1);
        assert!(inventory.rejected[0].reason.contains("SHA3-256"));
        assert_eq!(inventory.recovered.len(), 1);
        assert_eq!(inventory.recovered[0].sequence, 1);
        assert_eq!(inventory.recovered[0].payload, second);
    }

    #[test]
    fn recovery_rejects_absurd_length_before_slicing_or_allocating() {
        let payload = cbor_map("bounded", 1);
        let mut bytes = Vec::new();
        write_cbor_frame(&mut bytes, 3, 0, &payload).unwrap();
        let fields = CBOR_FRAME_MAGIC.len();
        let absurd = u64::MAX - 7;
        bytes[fields + 12..fields + 20].copy_from_slice(&absurd.to_le_bytes());
        bytes[fields + 20..fields + 28].copy_from_slice(&(!absurd).to_le_bytes());

        let inventory = scan_cbor_frames(&bytes, 1024);
        assert!(inventory.recovered.is_empty());
        assert_eq!(inventory.rejected.len(), 1);
        assert!(inventory.rejected[0]
            .reason
            .contains("exceeds recovery limit"));
    }

    #[test]
    fn writer_rejects_trailing_non_cbor_bytes() {
        let mut payload = cbor_map("one", 1);
        payload.extend_from_slice(&[0, 1]);
        let error = write_cbor_frame(&mut Vec::new(), 1, 0, &payload).unwrap_err();
        assert!(error.contains("trailing bytes"));
    }
}
