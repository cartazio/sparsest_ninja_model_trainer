/// Minimal SplitMix64 — only what tiled.rs tests need.
pub struct Rng { s: u64 }

impl Rng {
    pub fn new(seed: u64) -> Self { Rng { s: seed ^ 0x9E3779B97F4A7C15 } }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.s = self.s.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    #[inline]
    pub fn next_normal(&mut self) -> f32 {
        let u1 = ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32).max(1e-9);
        let u2 = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        let r = (-2.0 * u1.ln()).sqrt();
        r * (2.0 * std::f32::consts::PI * u2).cos()
    }
    #[inline]
    pub fn uniform_below(&mut self, bound: u64) -> u64 {
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let v = self.next_u64();
            if v >= threshold { return v % bound; }
        }
    }
}
