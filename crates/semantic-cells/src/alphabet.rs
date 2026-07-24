//! Paired-slot machine: `Byte(0..255) | More | Done` alphabet, trace generation,
//! and the local-supervision hook interface.
//!
//! Femto machine shape (from the report):
//!     Byte(x), More^k1, Byte(y), More^k2, Done
//! with target `(x + k1 + y + k2) mod 8` (or generally mod K).
//!
//! This module gives you:
//!   - `Action` enum + `ActionId` mapping (byte(v) = 0..255, More = 256, Done = 257)
//!   - `Trace` for a single input-target pair
//!   - `femto_trace` to build a trace with configurable K1, K2, K
//!   - `LocalSupervisor` interface: given a state at slot t, produce a target and loss.
//!
//! Wiring to a byte-vocab transformer (kit's `--vocab=256`) means extending vocab to
//! 258 to include `More` and `Done`. That's a small change to the transformer's embed
//! table dims; the semantic-cell path runs alongside the byte stream.

use crate::cell::ActionId;

/// The paired-slot alphabet. `Byte(v)` for v in 0..255 uses ActionId(v as u32).
/// `More` is `ActionId(256)`, `Done` is `ActionId(257)`. Vocab size is 258.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Byte(u8),
    More,
    Done,
}

pub const N_BYTES: u32 = 256;
pub const MORE_ID: u32 = 256;
pub const DONE_ID: u32 = 257;
pub const N_ACTIONS: usize = 258;

impl Action {
    pub fn id(self) -> ActionId {
        match self {
            Action::Byte(v) => ActionId(v as u32),
            Action::More => ActionId(MORE_ID),
            Action::Done => ActionId(DONE_ID),
        }
    }

    pub fn from_id(id: ActionId) -> Self {
        match id.0 {
            v if v < N_BYTES => Action::Byte(v as u8),
            MORE_ID => Action::More,
            DONE_ID => Action::Done,
            other => panic!("action id out of range: {}", other),
        }
    }
}

/// One paired-slot trace: input actions and the terminal target (label).
/// The terminal target is the value at the `Done` slot; for femto mod-K this is
/// `(x + k1 + y + k2) mod K`.
#[derive(Clone, Debug)]
pub struct Trace {
    pub actions: Vec<ActionId>,
    pub terminal_target: u32,
    pub k_mod: u32,
}

/// Build a femto-style mod-K trace: `Byte(x), More^k1, Byte(y), More^k2, Done`.
pub fn femto_trace(x: u8, k1: usize, y: u8, k2: usize, k_mod: u32) -> Trace {
    let mut actions = Vec::with_capacity(2 + k1 + k2 + 1);
    actions.push(Action::Byte(x).id());
    for _ in 0..k1 {
        actions.push(Action::More.id());
    }
    actions.push(Action::Byte(y).id());
    for _ in 0..k2 {
        actions.push(Action::More.id());
    }
    actions.push(Action::Done.id());
    let sum = x as u32 + k1 as u32 + y as u32 + k2 as u32;
    Trace {
        actions,
        terminal_target: sum % k_mod,
        k_mod,
    }
}

/// A local supervision hook: called per slot, returns an optional loss adjoint
/// (in state space) for that slot's state. `None` means no supervision at that slot.
///
/// Used to implement:
///  - terminal-only (all None except last slot)
///  - dense per-slot (each `More` slot gets its own target, e.g. running sum mod K)
///  - future-byte horizons (adjacent slots supervise on shifted target bytes)
///
/// Reads the state and action-index history through the `SlotContext` accessor;
/// impls close over whatever they need.
pub trait LocalSupervisor {
    /// Return the loss adjoint on the state at slot `t`, or None if no local loss.
    /// `state` is the actual state at slot t (Real or Complex slice).
    /// `t` is the slot index (0 = initial).
    /// `trace` is the full trace being processed (for target lookup).
    fn slot_grad(&self, t: usize, state: &[f32], trace: &Trace) -> Option<Vec<f32>>;
}

/// Terminal-only supervisor: no gradient except at the last slot, where a caller-supplied
/// probe is applied. This is the femto "Done loss" regime that failed for the phase cell
/// in Exp 2.
pub struct TerminalOnly {
    pub terminal_probe: Vec<f32>,
}

impl LocalSupervisor for TerminalOnly {
    fn slot_grad(&self, t: usize, _state: &[f32], trace: &Trace) -> Option<Vec<f32>> {
        if t == trace.actions.len() {
            Some(self.terminal_probe.clone())
        } else {
            None
        }
    }
}

/// Per-slot dense supervisor: at every slot after the first, provide a caller-supplied
/// probe (typically derived from the running-sum target at that slot). This is the
/// "local loss at every paired position" regime that WORKED in Exp 2.
pub struct PerSlotDense {
    pub probes: Vec<Vec<f32>>,   // probes[t] = adjoint at slot t
}

impl LocalSupervisor for PerSlotDense {
    fn slot_grad(&self, t: usize, _state: &[f32], _trace: &Trace) -> Option<Vec<f32>> {
        Some(self.probes[t].clone())
    }
}

// TODO Stage 2: FutureByteHorizons — supervisor that reads a bank of future-byte
// decoder heads D_h(s_t) → b_{n(t)+h} and produces adjoints from cross-entropy losses.
// This is the language-adjacent supervision proposed in the femto report's
// "What appears useful" section 3.

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_id_roundtrip() {
        assert_eq!(Action::from_id(Action::Byte(42).id()), Action::Byte(42));
        assert_eq!(Action::from_id(Action::More.id()), Action::More);
        assert_eq!(Action::from_id(Action::Done.id()), Action::Done);
    }

    #[test]
    fn femto_trace_shape() {
        let t = femto_trace(3, 2, 5, 1, 8);
        // Expected: Byte(3), More, More, Byte(5), More, Done — 6 actions
        assert_eq!(t.actions.len(), 6);
        assert_eq!(t.actions[0].0, 3);
        assert_eq!(t.actions[1].0, MORE_ID);
        assert_eq!(t.actions[2].0, MORE_ID);
        assert_eq!(t.actions[3].0, 5);
        assert_eq!(t.actions[4].0, MORE_ID);
        assert_eq!(t.actions[5].0, DONE_ID);
        // (3 + 2 + 5 + 1) mod 8 = 11 mod 8 = 3
        assert_eq!(t.terminal_target, 3);
    }
}
