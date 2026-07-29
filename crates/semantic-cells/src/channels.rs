//! Typed product of legible property spaces — the representation
//! substrate is NOT one coordinate system.
//!
//! Directive (Carter): do not force holomorphicity globally. Holomorphic
//! maps are a beautiful restricted operator class — derivatives and
//! composition are unusually clean — but they exclude magnitude
//! extraction, conjugation, f(z, z̄) dependence, phase-only gates,
//! clipping/normalization/quantization/branch-reduction, real losses,
//! and most Cartesian nonlinearities. The state and operator language
//! must be richer than any one analytic fragment.
//!
//! Tasteful rule: **preserve the richest semantic representation
//! available.** Holomorphic operators where they naturally fit, polar
//! operators where phase/magnitude structure matters, Cartesian
//! operators where superposition is natural, bare coordinates where no
//! justified structure exists.
//!
//! ## Two independent axes (do not conflate)
//!
//! **Representation** says WHERE an operator acts — which coordinate
//! system its inputs/outputs live in. **Analytic class** says HOW it
//! differentiates. `MatVec` being cartesian-represented says nothing
//! about holomorphy: a complex-linear matrix map is
//! cartesian-represented AND holomorphic; an unconstrained real block
//! matrix on the same coordinates is cartesian-represented and NOT.
//!
//! One deliberate divergence from the review that prompted this split:
//! "polar-native" is a REPRESENTATION fact, not an analytic one — phase
//! coupling `sin(p_j − p_k)` is analytically a smooth real function of
//! real coordinates ([`AnalyticClass::RealSmooth`]) that happens to act
//! on the polar rep. Holomorphic/Wirtinger only mean anything when the
//! coordinates carry complex structure.
//!
//! Advertisements are CHECKABLE, not decorative: [`crate::wirtinger`]
//! provides two tiers — numerical z̄-residual property tests for
//! arbitrary ops, and the exact J-commutator structural certificate
//! (`MJ = JM` ⟺ complex-linear) for linear maps, closed under
//! composition. `UnitaryLinear`'s Holomorphic claim is certified there
//! against its actual Householder chain, not asserted.

use crate::phase_state::PolarState;

/// A single-coordinate-system value, for channels that live in exactly
/// one rep. (The product record [`ChannelState`] is the general case.)
#[derive(Clone, Debug)]
pub enum Rep {
    /// Ordinary real tensor.
    Real(Vec<f32>),
    /// Complex in cartesian coordinates, separate planes.
    CartesianComplex { re: Vec<f32>, im: Vec<f32> },
    /// Complex in polar coordinates: log-magnitude + branch-reduced
    /// phase + winding (see [`PolarState`]).
    Polar(PolarState),
    /// Uninterpreted / raw coordinates — no claimed structure.
    Bare(Vec<f32>),
}

/// REPRESENTATION axis: which coordinate system an operator's inputs or
/// outputs live in. Says nothing about differentiability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelRep {
    Bare,
    Real,
    CartesianComplex,
    Polar,
    Discrete,
}

/// ANALYTIC axis: what fragment the operator's derivative story lives
/// in. Says nothing about coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnalyticClass {
    /// Complex-differentiable: f(z) only, Cauchy–Riemann holds,
    /// ∂f/∂z̄ = 0. Complex affine maps, exp, analytic functions.
    /// Unusually clean composition/derivatives — an optimization and
    /// reasoning property, NOT a prerequisite for reverse mode.
    /// For linear maps this is certifiable exactly: MJ = JM
    /// ([`crate::wirtinger::complex_linearity_defect`]).
    Holomorphic,
    /// f(z, z̄): magnitude-aware gates, conjugation, real-valued losses
    /// of complex arguments. Differentiated with real/Wirtinger
    /// derivatives.
    Wirtinger,
    /// Smooth (a.e.) real function of real coordinates — the analytic
    /// class of phase coupling, log-magnitude modulation, and the bare
    /// scalar alphabet. Complex structure not involved.
    RealSmooth,
    /// Integer/discrete state updates, quantization decisions, branch
    /// carries: no derivative story (gradient-transparent or detached).
    NonDifferentiable,
}

/// Which channels of a [`ChannelState`] an operator touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelKind {
    Polar,
    Cartesian,
    Real,
    Discrete,
}

/// Integer / non-differentiable channels: counters, token ids, layout
/// metadata. Windings are NOT here — they live inside [`PolarState`],
/// cohesive with the `phase_add` carry logic that maintains them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DiscreteState {
    pub ints: Vec<i64>,
}

/// The mixed record, first-class: a typed product of legible property
/// spaces with explicit interactions. Operators touch only the fields
/// whose semantics they understand; untouched fields must pass through
/// bit-for-bit (the same discipline `KuramotoPhaseGate` proves for
/// `log_mag`).
#[derive(Clone, Debug)]
pub struct ChannelState {
    pub polar: PolarState,
    /// Interleaved (re, im) pairs when a cartesian channel is present.
    pub cartesian: Option<Vec<f32>>,
    pub real: Vec<f32>,
    pub discrete: DiscreteState,
}

impl ChannelState {
    pub fn polar_only(polar: PolarState) -> Self {
        Self {
            polar,
            cartesian: None,
            real: Vec::new(),
            discrete: DiscreteState::default(),
        }
    }
}

/// Operator class advertisement — both axes, plus the channel footprint.
/// Implemented by cells so passes, schedulers, and verifiers can reason
/// about what an operator claims, and check it (see [`crate::wirtinger`]).
pub trait Classified {
    /// Representation of the operator's primary input.
    fn input_rep(&self) -> ChannelRep;
    /// Representation of the operator's primary output.
    fn output_rep(&self) -> ChannelRep;
    /// The analytic fragment of the STATE map (parameter derivatives may
    /// live in a different class — e.g. a Householder chain is
    /// holomorphic in the state but involves conj(v) in the params).
    fn analytic_class(&self) -> AnalyticClass;
    /// The channels of a [`ChannelState`] this operator reads or writes.
    /// Everything not listed must pass through bit-for-bit.
    fn channels(&self) -> &'static [ChannelKind];
}

// -- Advertisements for the existing cells --------------------------------

impl Classified for crate::unitary::UnitaryLinear {
    fn input_rep(&self) -> ChannelRep {
        ChannelRep::CartesianComplex
    }
    fn output_rep(&self) -> ChannelRep {
        ChannelRep::CartesianComplex
    }
    fn analytic_class(&self) -> AnalyticClass {
        // Complex-linear in the state: s ↦ H(v_1)…H(v_k) s with genuine
        // complex reflector arithmetic (v†s, complex scaling). CERTIFIED
        // by the J-commutator test in wirtinger::tests against the
        // materialized real matrix — not asserted. (Non-holomorphic in
        // the parameters v; see trait doc.)
        AnalyticClass::Holomorphic
    }
    fn channels(&self) -> &'static [ChannelKind] {
        &[ChannelKind::Cartesian]
    }
}

impl Classified for crate::radial_gate::RadialGate {
    fn input_rep(&self) -> ChannelRep {
        ChannelRep::CartesianComplex
    }
    fn output_rep(&self) -> ChannelRep {
        ChannelRep::CartesianComplex
    }
    fn analytic_class(&self) -> AnalyticClass {
        // Reads |z| — depends on z̄. Statically non-holomorphic.
        AnalyticClass::Wirtinger
    }
    fn channels(&self) -> &'static [ChannelKind] {
        &[ChannelKind::Cartesian]
    }
}

impl Classified for crate::kuramoto_gate::KuramotoGate {
    fn input_rep(&self) -> ChannelRep {
        ChannelRep::CartesianComplex
    }
    fn output_rep(&self) -> ChannelRep {
        ChannelRep::CartesianComplex
    }
    fn analytic_class(&self) -> AnalyticClass {
        // sin(p_j − p_k) computed from cartesian coordinates divides by
        // magnitudes: f(z, z̄).
        AnalyticClass::Wirtinger
    }
    fn channels(&self) -> &'static [ChannelKind] {
        &[ChannelKind::Cartesian]
    }
}

impl Classified for crate::kuramoto_phase::KuramotoPhaseGate {
    fn input_rep(&self) -> ChannelRep {
        ChannelRep::Polar
    }
    fn output_rep(&self) -> ChannelRep {
        ChannelRep::Polar
    }
    fn analytic_class(&self) -> AnalyticClass {
        // Trig polynomial in real phase coordinates. The winding carry
        // is NonDifferentiable but gradient-transparent (shift by 2πk);
        // the differentiable content is RealSmooth.
        AnalyticClass::RealSmooth
    }
    fn channels(&self) -> &'static [ChannelKind] {
        // Phase channel only — log_mag untouched (bit-for-bit, tested),
        // winding maintained by phase_add's carry.
        &[ChannelKind::Polar]
    }
}

impl Classified for crate::phase_attention::PhaseAttention {
    fn input_rep(&self) -> ChannelRep {
        ChannelRep::CartesianComplex
    }
    fn output_rep(&self) -> ChannelRep {
        ChannelRep::CartesianComplex
    }
    fn analytic_class(&self) -> AnalyticClass {
        AnalyticClass::Wirtinger
    }
    fn channels(&self) -> &'static [ChannelKind] {
        &[ChannelKind::Cartesian]
    }
}

// ANF primitive classification: the scalar alphabet computes on
// uninterpreted reals — Bare representation, RealSmooth analytics
// (meaning is assigned by the channel it is applied to).
impl crate::anf::PrimOp {
    pub fn input_rep(&self) -> ChannelRep {
        ChannelRep::Bare
    }
    pub fn analytic_class(&self) -> AnalyticClass {
        AnalyticClass::RealSmooth
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polar_native_op_leaves_other_channels_bit_identical() {
        use crate::kuramoto_phase::KuramotoPhaseGate;
        let d = 3;
        let gate = KuramotoPhaseGate {
            d,
            n_actions: 1,
            omega: vec![0.5, -0.2, 0.9],
            w: vec![0.1; d * d],
            log_eta: vec![0.0],
        };
        let mut st = ChannelState {
            polar: PolarState {
                log_mag: vec![0.3, -1.0, 2.0],
                phase: vec![0.1, 0.2, 0.3],
                winding: vec![0; d],
            },
            cartesian: Some(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            real: vec![7.0, 8.0],
            discrete: DiscreteState { ints: vec![42] },
        };
        let cart_before = st.cartesian.clone();
        let real_before = st.real.clone();
        let disc_before = st.discrete.clone();
        let mag_before = st.polar.log_mag.clone();

        gate.forward(&mut st.polar, 0);

        // Advertised: touches Polar only — and within polar, phase only.
        assert_eq!(st.cartesian, cart_before);
        assert_eq!(st.real, real_before);
        assert_eq!(st.discrete, disc_before);
        assert_eq!(st.polar.log_mag, mag_before);
        // Phase actually moved (the op did something).
        assert!(st.polar.phase != vec![0.1, 0.2, 0.3]);
    }

    #[test]
    fn axes_are_independent_in_the_advertisements() {
        use crate::kuramoto_gate::KuramotoGate;
        use crate::kuramoto_phase::KuramotoPhaseGate;
        use crate::radial_gate::RadialGate;
        use crate::unitary::UnitaryLinear;

        // Same representation, different analytic classes: UnitaryLinear
        // and RadialGate are both cartesian-represented; one is
        // Holomorphic (certified), the other Wirtinger. This is the
        // conflation the split exists to prevent.
        let ul = UnitaryLinear {
            d: 2,
            n_actions: 1,
            k: 1,
            v: vec![0.0; 4],
            eps: 1e-9,
        };
        let rg = RadialGate {
            d: 2,
            n_actions: 1,
            b: vec![0.0; 2],
            eps: 1e-6,
            kind: crate::radial_gate::RadialFn::Softplus,
        };
        assert_eq!(ul.input_rep(), rg.input_rep());
        assert_ne!(ul.analytic_class(), rg.analytic_class());
        assert_eq!(ul.analytic_class(), AnalyticClass::Holomorphic);
        assert_eq!(rg.analytic_class(), AnalyticClass::Wirtinger);

        // Same dynamics, different representations, different analytic
        // classes: cartesian Kuramoto is Wirtinger (divides by |z|);
        // phase-native Kuramoto is RealSmooth (trig on real coords).
        let kg = KuramotoGate::zero(2, 1);
        let kp = KuramotoPhaseGate::zero(2, 1);
        assert_eq!(kg.input_rep(), ChannelRep::CartesianComplex);
        assert_eq!(kp.input_rep(), ChannelRep::Polar);
        assert_eq!(kg.analytic_class(), AnalyticClass::Wirtinger);
        assert_eq!(kp.analytic_class(), AnalyticClass::RealSmooth);
    }
}
