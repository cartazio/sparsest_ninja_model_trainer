//! Tiny deterministic RNG (splitmix64) + standard normal via Box–Muller.
//! No external crates → fast compile, reproducible.
pub struct Rng {
    s: u64,
    spare: Option<f32>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng { s: seed ^ 0x9E3779B97F4A7C15, spare: None }
    }
    pub fn state(&self) -> u64 { self.s }
    pub fn from_state(st: u64) -> Self { Rng { s: st, spare: None } }
    pub fn set_state(&mut self, s: u64) { self.s = s; self.spare = None; }
    /// Box–Muller pending-spare persistence — required for bit-exact resume.
    pub fn spare_state(&self) -> (u64, u32) {
        match self.spare { Some(f) => (1, f.to_bits()), None => (0, 0) }
    }
    pub fn restore_spare(&mut self, st: (u64, u32)) {
        self.spare = if st.0 == 1 { Some(f32::from_bits(st.1)) } else { None };
    }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.s = self.s.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // uniform in [0,1)
        ((self.next_u64() >> 40) as f32) / (1u64 << 24) as f32
    }
    #[inline]
    pub fn next_normal(&mut self) -> f32 {
        if let Some(x) = self.spare.take() {
            return x;
        }
        let u1 = self.next_f32().max(1e-9);
        let u2 = self.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        let a = 2.0 * std::f32::consts::PI * u2;
        self.spare = Some(r * a.sin());
        r * a.cos()
    }
}
