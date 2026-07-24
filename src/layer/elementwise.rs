//! Elementwise operators sitting outside the linear branch algebra: `relu` and
//! `embed_gather`. Their reverses (relu-mask, scatter-into-embedding) are named
//! primal/adjoint pairs to keep the discipline uniform.

/// Elementwise ReLU as a primal op with its dual (mask). Kept explicit so the
/// forward/adjoint pair sits next to each other.
pub fn relu(pre: &[f32]) -> Vec<f32> {
    pre.iter().map(|&v| if v > 0.0 { v } else { 0.0 }).collect()
}

pub fn relu_bwd(dy: &mut [f32], pre: &[f32]) {
    for (d, &p) in dy.iter_mut().zip(pre) {
        if p <= 0.0 {
            *d = 0.0;
        }
    }
}

/// Embed gather is a DUP/select (row `v` copied into `x`); its dual is a
/// scatter-MERGE (accumulate dx back into the touched rows). Adam is handled
/// by the caller on the touched rows.
pub fn embed_gather(emb: &[f32], ctx: &[u8], de: usize) -> Vec<f32> {
    let mut x = vec![0f32; ctx.len() * de];
    for (t, &b) in ctx.iter().enumerate() {
        let e = b as usize * de;
        x[t * de..t * de + de].copy_from_slice(&emb[e..e + de]);
    }
    x
}
