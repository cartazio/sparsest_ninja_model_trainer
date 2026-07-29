//! ANF v2 — 2D locally-nameless with explicit structural rules.
//!
//! Design pulled from Carter's own oeuvre, grounded in code you shipped:
//!
//! - **Hopper-v0's `LocalNamelessVar`**: `(depth, slot)` addressing where
//!   depth counts binder-groups (not individual bindings), and each group
//!   has multiple slots. One `LetNFCC` binds a whole vector at once.
//! - **Resin's compressed paths**: composition and ancestor decisions are
//!   arithmetic on depth counts. Injects (path from context a going
//!   inward to context b) are what a rewrite pass produces when it
//!   flattens a nested sub-calc into an enclosing scope.
//! - **Snake_skin_bytecode's `AD_AS_DUALITY.md` and `JOIN_POINTS.md`**:
//!   `dup_n` (n>=0) as the structural contraction rule made syntactic.
//!   `drop` is `dup_0`. Reverse-mode = dagger of dup_n / drop / join.
//!
//! ## Variable representation
//!
//! Local vars are stored as **de Bruijn levels** in the term
//! (`level_depth` from the root). Levels are stable under substitution
//! and inlining: a term moved outward keeps its `level_depth` for refs
//! into its parent scopes, because those parents didn't move. The
//! interpreter converts to indices on demand: `index = current_depth -
//! level_depth`.
//!
//! Nominal names live only on the *binder* side (`BinderInfo.name`),
//! never on the use side. Uses are anonymous structural references. To
//! print a use's source name, walk to the definition and read it.
//!
//! Global refs (`Variable::Global`) live in a separate channel — not on
//! the local frame stack. Fixed constants, shared weights, external
//! tables. For the AD interpreter, globals do not receive adjoints.
//!
//! ## Bindings introduce binder GROUPS
//!
//! Each `Binding` introduces ONE binder group. The group has N slots,
//! one per output of the RHS. Depth increments by exactly 1 per binding,
//! regardless of N. This is the Hopper `LetNFCC (V.Vector BinderInfo)`
//! shape.
//!
//! ## Explicit structural rules
//!
//! - `Dup { source, arity: n }` — 1 → n. The binding introduces an
//!   n-slot group; every slot is a copy of `source`. `arity: 0` means
//!   weakening: the source is consumed and produces nothing. `arity: 1`
//!   means alpha-renaming: the source flows into one fresh slot.
//! - `Drop { sources: [v_1..v_k] }` — k → 0. Multiple sources
//!   consumed at once; zero output slots. Emits explicit dealloc /
//!   refcount decrements for all k sources in one syntactic node.
//! - `Join { fields }` — a corecord published for the terminator.
//!   Zero output slots.
//!
//! ## Flatten-composability
//!
//! When a nested sub-calc is spliced into an enclosing scope, refs to
//! the sub-calc's lexical parents keep their level_depth (parents
//! didn't move — this is why we store levels). Refs internal to the
//! sub-calc shift by the depth delta. The flatten pass emits new
//! `Dup`s for newly-shared values and new `Drop`s for values dead at
//! the boundary. All bookkeeping stays syntactic; no global sweep.

use std::fmt;

// ---------------------------------------------------------------------------
// Values (unchanged from previous — Tensor with Shape).
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape(pub Vec<usize>);

impl Shape {
    pub fn scalar() -> Self { Shape(vec![]) }
    pub fn vector(n: usize) -> Self { Shape(vec![n]) }
    pub fn matrix(n: usize, m: usize) -> Self { Shape(vec![n, m]) }
    pub fn numel(&self) -> usize {
        if self.0.is_empty() { 1 } else { self.0.iter().product() }
    }
    pub fn rank(&self) -> usize { self.0.len() }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        for (i, d) in self.0.iter().enumerate() {
            if i > 0 { write!(f, ",")?; }
            write!(f, "{}", d)?;
        }
        write!(f, "]")
    }
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Shape,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn scalar(x: f32) -> Self {
        Self { shape: Shape::scalar(), data: vec![x] }
    }
    pub fn zeros(shape: Shape) -> Self {
        let n = shape.numel();
        Self { data: vec![0.0; n], shape }
    }
    pub fn ones(shape: Shape) -> Self {
        let n = shape.numel();
        Self { data: vec![1.0; n], shape }
    }
    pub fn from_slice(shape: Shape, data: &[f32]) -> Self {
        assert_eq!(shape.numel(), data.len(), "shape/data mismatch");
        Self { data: data.to_vec(), shape }
    }
    pub fn as_scalar(&self) -> f32 {
        assert!(self.shape.0.is_empty(), "as_scalar on non-scalar");
        self.data[0]
    }
}

// ---------------------------------------------------------------------------
// 2D locally-nameless variable representation.
// ---------------------------------------------------------------------------

/// Usage weight on a slot. Placeholder for a fuller weight lattice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Usage {
    ExactlyOnce,
    Zero,          // slot is defined but its value is discarded (rare — usually via Drop)
    Unrestricted,  // e.g. Constants that may be referenced any number of times
}

/// Per-slot metadata: nominal name, usage weight, shape hint.
#[derive(Clone, Debug)]
pub struct BinderInfo {
    pub name: Option<String>,
    pub usage: Usage,
    pub shape_hint: Option<Shape>,
}

impl BinderInfo {
    pub fn anon() -> Self {
        Self { name: None, usage: Usage::ExactlyOnce, shape_hint: None }
    }
    pub fn named(name: &str) -> Self {
        Self { name: Some(name.to_string()), usage: Usage::ExactlyOnce, shape_hint: None }
    }
}

/// Global symbol — refs into a separate channel from the local scope stack.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GlobalSymbol(pub String);

impl fmt::Display for GlobalSymbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "@{}", self.0)
    }
}

/// Local variable: (level_depth, slot). Levels are absolute — counted
/// from the root of the term. The interpreter converts to indices at
/// use sites: `index_from_here = current_depth - level_depth`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LocalVar {
    pub level_depth: u32,
    pub slot: u32,
}

impl fmt::Display for LocalVar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "L{}.{}", self.level_depth, self.slot)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Variable {
    Local(LocalVar),
    Global(GlobalSymbol),
}

impl fmt::Display for Variable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Variable::Local(l) => write!(f, "{}", l),
            Variable::Global(g) => write!(f, "{}", g),
        }
    }
}

/// Join-point tag. Bound by a `Rhs::Join`, invoked in `Terminator::Invoke`.
/// Scoped identifier — same locally-nameless treatment as vars, but joins
/// are typically resolved by their enclosing scope only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct JoinRef {
    /// Absolute level_depth of the binding that introduced this join.
    /// A Join Rhs occupies one binding = one depth; that depth IS its name.
    pub level_depth: u32,
}

impl fmt::Display for JoinRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "J{}", self.level_depth)
    }
}

// ---------------------------------------------------------------------------
// Primitive operations. Unchanged from previous rev.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum PrimOp {
    Add, Sub, Mul, Neg, Recip, Sqrt, Sin, Cos, Exp, Ln,
    MulConst(f32),
    MatVec,
    SumAll,
    Broadcast(Shape),
}

impl PrimOp {
    pub fn arity(&self) -> usize {
        match self {
            PrimOp::Add | PrimOp::Sub | PrimOp::Mul | PrimOp::MatVec => 2,
            _ => 1,
        }
    }

    pub fn apply(&self, args: &[&Tensor]) -> Tensor {
        debug_assert_eq!(args.len(), self.arity());
        match self {
            PrimOp::Add => elemwise2(args[0], args[1], |a, b| a + b),
            PrimOp::Sub => elemwise2(args[0], args[1], |a, b| a - b),
            PrimOp::Mul => elemwise2(args[0], args[1], |a, b| a * b),
            PrimOp::Neg => elemwise1(args[0], |a| -a),
            PrimOp::Recip => elemwise1(args[0], |a| 1.0 / a),
            PrimOp::Sqrt => elemwise1(args[0], |a| a.sqrt()),
            PrimOp::Sin => elemwise1(args[0], |a| a.sin()),
            PrimOp::Cos => elemwise1(args[0], |a| a.cos()),
            PrimOp::Exp => elemwise1(args[0], |a| a.exp()),
            PrimOp::Ln => elemwise1(args[0], |a| a.ln()),
            PrimOp::MulConst(c) => { let c = *c; elemwise1(args[0], move |a| a * c) }
            PrimOp::MatVec => matvec(args[0], args[1]),
            PrimOp::SumAll => Tensor::scalar(args[0].data.iter().sum()),
            PrimOp::Broadcast(target) => broadcast_forward(args[0], target),
        }
    }

    pub fn vjp(&self, args: &[&Tensor], d_out: &Tensor) -> Vec<Tensor> {
        debug_assert_eq!(args.len(), self.arity());
        match self {
            PrimOp::Add => vec![d_out.clone(), d_out.clone()],
            PrimOp::Sub => vec![d_out.clone(), elemwise1(d_out, |x| -x)],
            PrimOp::Mul => {
                let a = args[0]; let b = args[1];
                vec![elemwise2(d_out, b, |d, b| d * b),
                     elemwise2(d_out, a, |d, a| d * a)]
            }
            PrimOp::Neg => vec![elemwise1(d_out, |x| -x)],
            PrimOp::Recip => {
                let a = args[0];
                vec![elemwise2(d_out, a, |d, a| -d / (a * a))]
            }
            PrimOp::Sqrt => {
                let a = args[0];
                vec![elemwise2(d_out, a, |d, a| d * 0.5 / a.sqrt())]
            }
            PrimOp::Sin => {
                let a = args[0];
                vec![elemwise2(d_out, a, |d, a| d * a.cos())]
            }
            PrimOp::Cos => {
                let a = args[0];
                vec![elemwise2(d_out, a, |d, a| -d * a.sin())]
            }
            PrimOp::Exp => {
                let a = args[0];
                vec![elemwise2(d_out, a, |d, a| d * a.exp())]
            }
            PrimOp::Ln => {
                let a = args[0];
                vec![elemwise2(d_out, a, |d, a| d / a)]
            }
            PrimOp::MulConst(c) => {
                let c = *c;
                vec![elemwise1(d_out, move |d| d * c)]
            }
            PrimOp::MatVec => matvec_vjp(args[0], args[1], d_out),
            PrimOp::SumAll => {
                let d = d_out.as_scalar();
                let a = args[0];
                vec![Tensor { shape: a.shape.clone(), data: vec![d; a.data.len()] }]
            }
            PrimOp::Broadcast(_) => vec![broadcast_backward(args[0], d_out)],
        }
    }
}

fn elemwise1<F: Fn(f32) -> f32>(a: &Tensor, f: F) -> Tensor {
    Tensor { shape: a.shape.clone(), data: a.data.iter().map(|&x| f(x)).collect() }
}
fn elemwise2<F: Fn(f32, f32) -> f32>(a: &Tensor, b: &Tensor, f: F) -> Tensor {
    assert_eq!(a.shape, b.shape, "elemwise2 shape mismatch");
    Tensor { shape: a.shape.clone(),
             data: a.data.iter().zip(&b.data).map(|(&x, &y)| f(x, y)).collect() }
}
fn matvec(w: &Tensor, x: &Tensor) -> Tensor {
    assert_eq!(w.shape.rank(), 2); assert_eq!(x.shape.rank(), 1);
    let n = w.shape.0[0]; let m = w.shape.0[1];
    assert_eq!(x.shape.0[0], m);
    let mut y = vec![0.0; n];
    for i in 0..n { let mut s=0.0; for j in 0..m { s += w.data[i*m+j]*x.data[j]; } y[i]=s; }
    Tensor { shape: Shape::vector(n), data: y }
}
fn matvec_vjp(w: &Tensor, x: &Tensor, d_y: &Tensor) -> Vec<Tensor> {
    let n = w.shape.0[0]; let m = w.shape.0[1];
    let mut d_w = vec![0.0; n*m];
    for i in 0..n { for j in 0..m { d_w[i*m+j] = d_y.data[i]*x.data[j]; } }
    let mut d_x = vec![0.0; m];
    for j in 0..m { let mut s=0.0; for i in 0..n { s += w.data[i*m+j]*d_y.data[i]; } d_x[j]=s; }
    vec![Tensor { shape: w.shape.clone(), data: d_w },
         Tensor { shape: x.shape.clone(), data: d_x }]
}
fn broadcast_forward(a: &Tensor, target: &Shape) -> Tensor {
    let out_n = target.numel(); let mut out = vec![0.0; out_n];
    if a.shape == Shape::scalar() {
        let v = a.data[0];
        for k in 0..out_n { out[k] = v; }
    } else if a.shape.rank() == 1 && target.rank() == 2 && target.0[1] == a.shape.0[0] {
        let n = target.0[0]; let m = target.0[1];
        for i in 0..n { for j in 0..m { out[i*m+j] = a.data[j]; } }
    } else {
        panic!("Broadcast: unsupported case {} → {}", a.shape, target);
    }
    Tensor { shape: target.clone(), data: out }
}
fn broadcast_backward(a: &Tensor, d_out: &Tensor) -> Tensor {
    if a.shape == Shape::scalar() {
        Tensor::scalar(d_out.data.iter().sum())
    } else if a.shape.rank() == 1 && d_out.shape.rank() == 2
              && d_out.shape.0[1] == a.shape.0[0] {
        let n = d_out.shape.0[0]; let m = d_out.shape.0[1];
        let mut d_a = vec![0.0; m];
        for i in 0..n { for j in 0..m { d_a[j] += d_out.data[i*m+j]; } }
        Tensor { shape: a.shape.clone(), data: d_a }
    } else {
        panic!("Broadcast vjp: unsupported case")
    }
}

// ---------------------------------------------------------------------------
// ANF term shape.
// ---------------------------------------------------------------------------

/// Right-hand side of a binding. Determines the number of output slots.
#[derive(Clone, Debug)]
pub enum Rhs {
    /// 1 slot: a compile-time constant tensor.
    Const(Tensor),
    /// 1 slot: apply `op` to `args`.
    Prim { op: PrimOp, args: Vec<Variable> },
    /// `arity` slots: n copies of `source` (n = 0 permitted; n = 1 = rename).
    Dup { source: Variable, arity: u32 },
    /// 0 slots: consume `sources`, produce nothing. Dealloc / weakening point.
    Drop { sources: Vec<Variable> },
    /// 0 slots: declare a join corecord for the terminator. Fields are
    /// alternate continuation shapes for this scope.
    Join { fields: Vec<JoinField> },
}

/// One binding — introduces ONE binder group with N slots.
///
/// `slots.len()` must equal the arity of the RHS output. Depth
/// increments by exactly 1 per binding, regardless of N.
#[derive(Clone, Debug)]
pub struct Binding {
    pub slots: Vec<BinderInfo>,
    pub rhs: Rhs,
}

/// Left-to-right evaluation semantics: a body is a sequence of
/// bindings (each pushed onto the frame stack in order) followed by a
/// terminator.
#[derive(Clone, Debug)]
pub struct Body {
    pub bindings: Vec<Binding>,
    pub terminator: Terminator,
}

#[derive(Clone, Debug)]
pub enum Terminator {
    /// Return one value from this body.
    Return { val: Variable },
    /// Invoke a specific field of an in-scope join, passing args.
    Invoke { join: JoinRef, field: usize, args: Vec<Variable> },
}

/// One field of a Join corecord: params (a binder group at greater
/// depth than the enclosing scope) + body.
#[derive(Clone, Debug)]
pub struct JoinField {
    pub label: String,
    pub params: Vec<BinderInfo>,
    pub body: Body,
}

// ---------------------------------------------------------------------------
// Runtime environment — stack of frames, one per binder-group depth.
// ---------------------------------------------------------------------------

/// A frame holds the values for one binder-group's slots.
#[derive(Clone, Debug)]
pub struct Frame {
    pub vals: Vec<Tensor>,
}

impl Frame {
    pub fn new(vals: Vec<Tensor>) -> Self { Self { vals } }
    pub fn get(&self, slot: u32) -> &Tensor {
        &self.vals[slot as usize]
    }
}

/// Value environment: a stack of frames. `frames[k]` is the group
/// bound at `level_depth = k`. Lookup: `frames[v.level_depth].get(v.slot)`.
///
/// Global refs are looked up separately.
#[derive(Clone, Debug, Default)]
pub struct ValEnv {
    pub frames: Vec<Frame>,
    pub globals: std::collections::HashMap<GlobalSymbol, Tensor>,
}

impl ValEnv {
    pub fn new() -> Self { Self::default() }
    pub fn set_global(&mut self, name: &str, val: Tensor) {
        self.globals.insert(GlobalSymbol(name.to_string()), val);
    }
    pub fn push_frame(&mut self, vals: Vec<Tensor>) {
        self.frames.push(Frame::new(vals));
    }
    pub fn pop_frame(&mut self) -> Frame {
        self.frames.pop().expect("frame underflow")
    }
    pub fn current_depth(&self) -> u32 { self.frames.len() as u32 }
    pub fn lookup(&self, v: &Variable) -> Tensor {
        match v {
            Variable::Local(l) => {
                self.frames[l.level_depth as usize].get(l.slot).clone()
            }
            Variable::Global(g) => {
                self.globals.get(g).unwrap_or_else(
                    || panic!("unbound global {}", g)).clone()
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Adjoint environment mirrors ValEnv structurally.
// ---------------------------------------------------------------------------

/// A frame of optional adjoints, one per slot. `None` means "not yet
/// set". `set_once` enforces linearity.
#[derive(Clone, Debug)]
pub struct AdjFrame {
    pub adj: Vec<Option<Tensor>>,
}

impl AdjFrame {
    pub fn empty(n: usize) -> Self { Self { adj: vec![None; n] } }
    pub fn set_once(&mut self, slot: u32, t: Tensor) {
        let s = slot as usize;
        assert!(self.adj[s].is_none(), "adj slot {} set twice", slot);
        self.adj[s] = Some(t);
    }
    pub fn get(&self, slot: u32) -> Option<&Tensor> {
        self.adj[slot as usize].as_ref()
    }
}

#[derive(Clone, Debug, Default)]
pub struct AdjEnv {
    pub frames: Vec<AdjFrame>,
}

impl AdjEnv {
    pub fn new() -> Self { Self::default() }
    pub fn push_empty(&mut self, n: usize) {
        self.frames.push(AdjFrame::empty(n));
    }
    pub fn pop(&mut self) -> AdjFrame {
        self.frames.pop().expect("adj frame underflow")
    }
    pub fn set_once(&mut self, v: &LocalVar, t: Tensor) {
        self.frames[v.level_depth as usize].set_once(v.slot, t);
    }
    pub fn get(&self, v: &LocalVar) -> Option<&Tensor> {
        self.frames[v.level_depth as usize].get(v.slot)
    }
}

// ---------------------------------------------------------------------------
// Forward evaluator. Left-to-right binding evaluation.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct JoinTrace {
    /// Which join was invoked. The AST is authoritative for everything
    /// else; the trace records only the DYNAMIC choice: which field ran.
    pub join: JoinRef,
    pub field: usize,
}

/// Forward evaluation, left-to-right. RETAINS all frames it pushes —
/// the residual environment is exactly what `eval_reverse` consumes.
/// Callers doing forward-only work truncate afterwards:
/// `env.frames.truncate(depth_before as usize)`.
pub fn eval_forward(body: &Body, env: &mut ValEnv, traces: &mut Vec<JoinTrace>) -> Tensor {
    let start_depth = env.current_depth();
    for b in &body.bindings {
        let slot_vals: Vec<Tensor> = match &b.rhs {
            Rhs::Const(t) => vec![t.clone()],
            Rhs::Prim { op, args } => {
                let arg_vals: Vec<Tensor> = args.iter().map(|v| env.lookup(v)).collect();
                let arg_refs: Vec<&Tensor> = arg_vals.iter().collect();
                vec![op.apply(&arg_refs)]
            }
            Rhs::Dup { source, arity } => {
                let v = env.lookup(source);
                (0..*arity).map(|_| v.clone()).collect()
            }
            Rhs::Drop { sources } => {
                // 0 slots. Touch each source (consume semantics); the host
                // language handles physical dealloc.
                for s in sources {
                    let _ = env.lookup(s);
                }
                vec![]
            }
            Rhs::Join { fields: _ } => vec![],
        };
        assert_eq!(
            slot_vals.len(),
            b.slots.len(),
            "binding slot count {} != rhs output arity {}",
            b.slots.len(),
            slot_vals.len()
        );
        env.push_frame(slot_vals);
    }

    match &body.terminator {
        Terminator::Return { val } => env.lookup(val),
        Terminator::Invoke { join, field, args } => {
            let arg_vals: Vec<Tensor> = args.iter().map(|v| env.lookup(v)).collect();
            let fields = find_join_fields(body, *join, start_depth);
            let f = &fields[*field];
            assert_eq!(
                args.len(),
                f.params.len(),
                "Invoke arity {} != field params {}",
                args.len(),
                f.params.len()
            );
            traces.push(JoinTrace { join: *join, field: *field });
            env.push_frame(arg_vals);
            eval_forward(&f.body, env, traces)
        }
    }
}

/// Locate the Join binding at absolute depth `join.level_depth` within
/// this body (whose first binding sits at `start_depth`).
fn find_join_fields<'a>(body: &'a Body, join: JoinRef, start_depth: u32) -> &'a [JoinField] {
    let idx = join
        .level_depth
        .checked_sub(start_depth)
        .unwrap_or_else(|| panic!("{} is below this body (start {})", join, start_depth))
        as usize;
    match body.bindings.get(idx).map(|b| &b.rhs) {
        Some(Rhs::Join { fields }) => fields,
        other => panic!(
            "{} does not name a Join binding in this body (found {:?})",
            join,
            other.map(|_| "non-Join rhs")
        ),
    }
}

// ---------------------------------------------------------------------------
// Reverse evaluator.
//
// Contract: `env` holds every frame the forward pass pushed (eval_forward
// retains them). `adj.frames` must be index-aligned with `env.frames` for
// all depths below `start_depth` on entry (the caller pushes empty adj
// frames for the input groups). This function pushes/pops adj frames for
// the body's own bindings so that absolute (level_depth, slot) indexing
// stays aligned throughout.
//
// ZERO CLEVER: a slot whose adjoint is missing when its binding is
// reversed is a malformed program — with explicit Drop, every zero is
// syntactic, so nothing is ever silently synthesized.
// ---------------------------------------------------------------------------

/// Zero tensor shaped like `env`'s value at `v` (used by Drop's dagger).
fn zeros_like(env: &ValEnv, v: &Variable) -> Tensor {
    match v {
        Variable::Local(l) => Tensor::zeros(
            env.frames[l.level_depth as usize].get(l.slot).shape.clone(),
        ),
        Variable::Global(g) => {
            Tensor::zeros(env.globals.get(g).expect("global").shape.clone())
        }
    }
}

/// Route an adjoint to `v`. Globals absorb silently (constants w.r.t.
/// differentiation). Locals go through set_once (linearity).
fn deposit_adjoint(adj: &mut AdjEnv, v: &Variable, t: Tensor) {
    match v {
        Variable::Local(l) => adj.set_once(l, t),
        Variable::Global(_) => {}
    }
}

pub fn eval_reverse(
    body: &Body,
    env: &ValEnv,
    seed: Tensor,
    adj: &mut AdjEnv,
    traces: &[JoinTrace],
    trace_pos: &mut usize,
    start_depth: u32,
) {
    debug_assert_eq!(
        adj.frames.len(),
        start_depth as usize,
        "adj frames must mirror env frames below start_depth"
    );
    for b in &body.bindings {
        adj.push_empty(b.slots.len());
    }

    match &body.terminator {
        Terminator::Return { val } => {
            deposit_adjoint(adj, val, seed);
        }
        Terminator::Invoke { join, field, args } => {
            let idx = trace_pos
                .checked_sub(1)
                .expect("join trace underflow at Invoke");
            *trace_pos = idx;
            let tr = &traces[idx];
            assert_eq!(tr.join, *join, "trace/AST join mismatch");
            assert_eq!(tr.field, *field, "trace/AST field mismatch");
            let fields = find_join_fields(body, *join, start_depth);
            let f = &fields[*field];
            let params_depth = start_depth + body.bindings.len() as u32;
            adj.push_empty(f.params.len());
            eval_reverse(&f.body, env, seed, adj, traces, trace_pos, params_depth + 1);
            let params_frame = adj.pop();
            for (i, arg) in args.iter().enumerate() {
                let a_t = params_frame.adj[i].clone().unwrap_or_else(|| {
                    panic!(
                        "param {} of {} field {} has no adjoint after field \
                         reverse — field body must consume or Drop every param",
                        i, join, field
                    )
                });
                deposit_adjoint(adj, arg, a_t);
            }
        }
    }

    for (i, b) in body.bindings.iter().enumerate().rev() {
        let frame = adj.pop();
        let this_depth = start_depth + i as u32;
        match &b.rhs {
            Rhs::Const(_) => {
                // Constants have no predecessors; their slot adjoint is
                // simply discarded (it exists — set by the consumer — but
                // routes nowhere).
            }
            Rhs::Prim { op, args } => {
                let d_out = frame.adj[0].clone().unwrap_or_else(|| {
                    panic!(
                        "output of Prim at depth {} has no adjoint — every \
                         slot must be consumed or explicitly Dropped",
                        this_depth
                    )
                });
                let arg_vals: Vec<Tensor> = args.iter().map(|v| env.lookup(v)).collect();
                let arg_refs: Vec<&Tensor> = arg_vals.iter().collect();
                let d_args = op.vjp(&arg_refs, &d_out);
                for (a, d_a) in args.iter().zip(d_args) {
                    deposit_adjoint(adj, a, d_a);
                }
            }
            Rhs::Dup { source, arity } => {
                let src_val = env.lookup(source);
                let mut sum = Tensor::zeros(src_val.shape.clone());
                for k in 0..(*arity as usize) {
                    let d = frame.adj[k].as_ref().unwrap_or_else(|| {
                        panic!(
                            "dup output slot {} at depth {} has no adjoint — \
                             consume it or Drop it",
                            k, this_depth
                        )
                    });
                    for (s, x) in sum.data.iter_mut().zip(&d.data) {
                        *s += *x;
                    }
                }
                deposit_adjoint(adj, source, sum);
            }
            Rhs::Drop { sources } => {
                // Dagger of weakening: each dropped source's adjoint is an
                // explicit syntactic zero.
                for src in sources {
                    let z = zeros_like(env, src);
                    deposit_adjoint(adj, src, z);
                }
            }
            Rhs::Join { .. } => {
                // Declarative; the Invoke terminator handled dispatch.
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Flatten: splice a nested body into an enclosing scope.
//
// When we have a sub-calc bound at some depth D_inner and want to
// inline it into a parent at depth D_outer < D_inner, we:
//
//   1. Rebase free-var refs. A ref inside the sub-calc to a slot at
//      level_depth L falls into two cases:
//        - L >= D_inner  → internal ref (to slot bound inside the
//          sub-calc). Its level_depth needs adjustment by the depth
//          delta between where it USED to sit and where it now sits.
//        - L < D_inner   → free ref (to sub-calc's lexical parent).
//          Because we store LEVELS (absolute), this stays PUT if the
//          parent scope's structure is unchanged. If flattening
//          removes intervening binder-groups, subtract the number
//          removed.
//   2. Emit explicit Dups at the splice point for any sub-calc-external
//      value now referenced multiple times.
//   3. Emit explicit Drops at the splice point for any sub-calc-external
//      value now dead.
//   4. Splice the sub-calc's bindings into the parent's binding sequence.
//
// This is the primitive Resin-style Inject/Extract composition made
// operational for our ANF. For clarity, we only implement the
// straightforward case: splicing a body B_inner (with its own inputs
// captured as a JoinField's params, say) into a parent at a specific
// position. Full inlining passes build on this primitive.
// ---------------------------------------------------------------------------

/// Shift all `level_depth` values in a Variable by `delta`, respecting
/// a threshold: only refs with `level_depth >= threshold` shift.
fn shift_var(v: Variable, threshold: u32, delta: i32) -> Variable {
    match v {
        Variable::Local(l) if l.level_depth >= threshold => Variable::Local(LocalVar {
            level_depth: ((l.level_depth as i32) + delta) as u32,
            slot: l.slot,
        }),
        other => other,
    }
}

fn shift_join_ref(j: JoinRef, threshold: u32, delta: i32) -> JoinRef {
    if j.level_depth >= threshold {
        JoinRef {
            level_depth: ((j.level_depth as i32) + delta) as u32,
        }
    } else {
        j
    }
}

/// Recursively shift level_depths in a Rhs.
fn shift_rhs(rhs: Rhs, threshold: u32, delta: i32) -> Rhs {
    match rhs {
        Rhs::Const(t) => Rhs::Const(t),
        Rhs::Prim { op, args } => Rhs::Prim {
            op,
            args: args.into_iter().map(|v| shift_var(v, threshold, delta)).collect(),
        },
        Rhs::Dup { source, arity } => Rhs::Dup {
            source: shift_var(source, threshold, delta),
            arity,
        },
        Rhs::Drop { sources } => Rhs::Drop {
            sources: sources.into_iter().map(|v| shift_var(v, threshold, delta)).collect(),
        },
        Rhs::Join { fields } => Rhs::Join {
            fields: fields.into_iter().map(|f| JoinField {
                label: f.label,
                params: f.params,
                body: shift_body(f.body, threshold + 1, delta),
            }).collect(),
        },
    }
}

fn shift_terminator(t: Terminator, threshold: u32, delta: i32) -> Terminator {
    match t {
        Terminator::Return { val } => Terminator::Return {
            val: shift_var(val, threshold, delta),
        },
        Terminator::Invoke { join, field, args } => Terminator::Invoke {
            join: shift_join_ref(join, threshold, delta),
            field,
            args: args.into_iter().map(|v| shift_var(v, threshold, delta)).collect(),
        },
    }
}

/// Shift a whole body's refs. `threshold` is the level_depth at or
/// above which refs get shifted; below stays put.
pub fn shift_body(mut body: Body, threshold: u32, delta: i32) -> Body {
    body.bindings = body.bindings.into_iter().enumerate().map(|(i, b)| {
        // Refs inside binding i see threshold as fixed (the sub-calc's
        // internal binders push their own depths above).
        Binding {
            slots: b.slots,
            rhs: shift_rhs(b.rhs, threshold, delta),
        }
    }).collect();
    body.terminator = shift_terminator(body.terminator, threshold, delta);
    body
}


// ---------------------------------------------------------------------------
// Liveness — read directly off the syntax. Drops tell us liveness: every
// slot has exactly one consumer (a Prim arg, a Dup source, a Drop source,
// or the terminator), so a slot's live interval is [its binding depth,
// its consumer's depth]. No fixpoint, no dataflow lattice — the explicit
// structural rules already wrote the answer down.
// ---------------------------------------------------------------------------

/// Where a slot dies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeathSite {
    /// Consumed by the binding at this absolute depth.
    Binding { depth: u32 },
    /// Consumed by the body's terminator.
    Terminator,
    /// Never consumed inside this body — escapes into a join field or is
    /// a free var of a nested scope (or the program is malformed; the
    /// strict reverse pass will say which).
    NotConsumedHere,
}

/// For a single body (whose first binding sits at `start_depth`), map
/// every locally-bound slot (depth, slot) to its death site. Looks only
/// at this body's own bindings and terminator; nested join-field bodies
/// are separate scopes with their own liveness.
pub fn liveness(body: &Body, start_depth: u32) -> std::collections::HashMap<(u32, u32), DeathSite> {
    use std::collections::HashMap;
    let mut death: HashMap<(u32, u32), DeathSite> = HashMap::new();
    // Every locally-bound slot starts as not-consumed.
    for (i, b) in body.bindings.iter().enumerate() {
        let d = start_depth + i as u32;
        for s in 0..b.slots.len() {
            death.insert((d, s as u32), DeathSite::NotConsumedHere);
        }
    }
    let mut consume = |v: &Variable, site: DeathSite, death: &mut HashMap<(u32, u32), DeathSite>| {
        if let Variable::Local(l) = v {
            if let Some(slot) = death.get_mut(&(l.level_depth, l.slot)) {
                *slot = site;
            }
            // Refs to depths below start_depth are free vars of this body —
            // their liveness belongs to the enclosing scope.
        }
    };
    for (i, b) in body.bindings.iter().enumerate() {
        let here = DeathSite::Binding { depth: start_depth + i as u32 };
        match &b.rhs {
            Rhs::Const(_) => {}
            Rhs::Prim { args, .. } => {
                for a in args {
                    consume(a, here.clone(), &mut death);
                }
            }
            Rhs::Dup { source, .. } => consume(source, here.clone(), &mut death),
            Rhs::Drop { sources } => {
                for s in sources {
                    consume(s, here.clone(), &mut death);
                }
            }
            Rhs::Join { .. } => {}
        }
    }
    match &body.terminator {
        Terminator::Return { val } => consume(val, DeathSite::Terminator, &mut death),
        Terminator::Invoke { args, .. } => {
            for a in args {
                consume(a, DeathSite::Terminator, &mut death);
            }
        }
    }
    death
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn lv(d: u32, s: u32) -> Variable {
        Variable::Local(LocalVar { level_depth: d, slot: s })
    }

    fn run_body(body: &Body, inputs: Vec<Tensor>) -> Tensor {
        let mut env = ValEnv::new();
        // Inputs go at depth 0 as a single group.
        env.push_frame(inputs);
        let mut traces = Vec::new();
        eval_forward(body, &mut env, &mut traces)
    }

    #[test]
    fn const_binding_returns_the_constant() {
        let body = Body {
            bindings: vec![Binding {
                slots: vec![BinderInfo::anon()],
                rhs: Rhs::Const(Tensor::scalar(3.0)),
            }],
            terminator: Terminator::Return { val: lv(1, 0) },
        };
        // Inputs frame at depth 0, const bound at depth 1, slot 0.
        let y = run_body(&body, vec![]);
        assert_eq!(y.as_scalar(), 3.0);
    }

    #[test]
    fn add_reads_inputs_from_depth_0_frame() {
        // Inputs = [a, b] at depth 0.
        // let c = a + b in c
        let body = Body {
            bindings: vec![Binding {
                slots: vec![BinderInfo::named("c")],
                rhs: Rhs::Prim {
                    op: PrimOp::Add,
                    args: vec![lv(0, 0), lv(0, 1)],
                },
            }],
            terminator: Terminator::Return { val: lv(1, 0) },
        };
        let y = run_body(&body, vec![Tensor::scalar(3.0), Tensor::scalar(4.0)]);
        assert_eq!(y.as_scalar(), 7.0);
    }

    #[test]
    fn dup_n_produces_n_slots_in_one_group() {
        // Input = [x] at depth 0.
        // let [a, b, c] = dup_3 x in a + b + c   (i.e. 3x)
        let body = Body {
            bindings: vec![
                Binding {
                    slots: vec![
                        BinderInfo::named("a"),
                        BinderInfo::named("b"),
                        BinderInfo::named("c"),
                    ],
                    rhs: Rhs::Dup { source: lv(0, 0), arity: 3 },
                },
                Binding {
                    slots: vec![BinderInfo::anon()],
                    rhs: Rhs::Prim {
                        op: PrimOp::Add,
                        args: vec![lv(1, 0), lv(1, 1)],  // a + b at depth 1
                    },
                },
                Binding {
                    slots: vec![BinderInfo::anon()],
                    rhs: Rhs::Prim {
                        op: PrimOp::Add,
                        args: vec![lv(2, 0), lv(1, 2)],  // (a+b) + c
                    },
                },
            ],
            terminator: Terminator::Return { val: lv(3, 0) },
        };
        let y = run_body(&body, vec![Tensor::scalar(5.0)]);
        assert_eq!(y.as_scalar(), 15.0);
    }

    #[test]
    fn drop_k_consumes_multiple_sources() {
        // Inputs = [a, b, c] at depth 0.
        // drop [b, c]   -- multi-source drop in one node
        // return a
        let body = Body {
            bindings: vec![Binding {
                slots: vec![],  // 0 slots — drops produce no output
                rhs: Rhs::Drop { sources: vec![lv(0, 1), lv(0, 2)] },
            }],
            terminator: Terminator::Return { val: lv(0, 0) },
        };
        let y = run_body(&body,
            vec![Tensor::scalar(7.0), Tensor::scalar(99.0), Tensor::scalar(-42.0)]);
        assert_eq!(y.as_scalar(), 7.0);
    }

    #[test]
    fn dup_arity_zero_is_weakening() {
        // Inputs = [x] at depth 0.
        // let [] = dup_0 x   -- consume x, produce nothing.
        // return const 1.5
        let body = Body {
            bindings: vec![
                Binding {
                    slots: vec![],
                    rhs: Rhs::Dup { source: lv(0, 0), arity: 0 },
                },
                Binding {
                    slots: vec![BinderInfo::anon()],
                    rhs: Rhs::Const(Tensor::scalar(1.5)),
                },
            ],
            terminator: Terminator::Return { val: lv(2, 0) },
        };
        let y = run_body(&body, vec![Tensor::scalar(999.0)]);
        assert_eq!(y.as_scalar(), 1.5);
    }

    #[test]
    fn global_refs_resolve_from_globals_channel() {
        // return @pi
        let body = Body {
            bindings: vec![],
            terminator: Terminator::Return {
                val: Variable::Global(GlobalSymbol("pi".to_string())),
            },
        };
        let mut env = ValEnv::new();
        env.set_global("pi", Tensor::scalar(std::f32::consts::PI));
        let mut traces = Vec::new();
        let y = eval_forward(&body, &mut env, &mut traces);
        assert!((y.as_scalar() - std::f32::consts::PI).abs() < 1e-6);
    }

    #[test]
    fn matvec_via_2d_debruijn() {
        // Inputs = [W, x] at depth 0.
        // let y = MatVec(W, x) in y
        let body = Body {
            bindings: vec![Binding {
                slots: vec![BinderInfo::named("y")],
                rhs: Rhs::Prim {
                    op: PrimOp::MatVec,
                    args: vec![lv(0, 0), lv(0, 1)],
                },
            }],
            terminator: Terminator::Return { val: lv(1, 0) },
        };
        let w = Tensor::from_slice(Shape::matrix(2, 3),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let x = Tensor::from_slice(Shape::vector(3), &[0.5, 0.25, 0.125]);
        let y = run_body(&body, vec![w, x]);
        assert!((y.data[0] - 1.375).abs() < 1e-5);
        assert!((y.data[1] - 4.0).abs() < 1e-5);
    }

    // ---- Reverse-pass tests ----

    fn eval_both_scalar(
        body: &Body,
        inputs: Vec<f32>,
        seed: f32,
    ) -> (f32, AdjEnv) {
        let mut env = ValEnv::new();
        env.push_frame(inputs.into_iter().map(Tensor::scalar).collect());
        let mut traces = Vec::new();
        let start_depth = env.current_depth();
        let result = eval_forward(body, &mut env, &mut traces).as_scalar();
        let mut adj = AdjEnv::new();
        adj.push_empty(env.frames[0].vals.len());
        let mut pos = traces.len();
        eval_reverse(body, &env, Tensor::scalar(seed), &mut adj, &traces, &mut pos, start_depth);
        (result, adj)
    }

    fn adj_at(adj: &AdjEnv, depth: u32, slot: u32) -> f32 {
        adj.get(&LocalVar { level_depth: depth, slot })
            .map(|t| t.as_scalar())
            .unwrap_or(0.0)
    }

    #[test]
    fn reverse_add_gets_ones() {
        // Inputs = [a, b] at depth 0.  y = a + b.  d/da = 1, d/db = 1.
        let body = Body {
            bindings: vec![Binding {
                slots: vec![BinderInfo::anon()],
                rhs: Rhs::Prim {
                    op: PrimOp::Add,
                    args: vec![lv(0, 0), lv(0, 1)],
                },
            }],
            terminator: Terminator::Return { val: lv(1, 0) },
        };
        let (y, adj) = eval_both_scalar(&body, vec![3.0, 4.0], 1.0);
        assert!((y - 7.0).abs() < 1e-6);
        assert!((adj_at(&adj, 0, 0) - 1.0).abs() < 1e-6);
        assert!((adj_at(&adj, 0, 1) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn reverse_dup2_sums_adjoints() {
        // Inputs = [x]. let [a, b] = dup_2 x in let c = a*b in c.  d/dx = 2x.
        let body = Body {
            bindings: vec![
                Binding {
                    slots: vec![BinderInfo::anon(), BinderInfo::anon()],
                    rhs: Rhs::Dup { source: lv(0, 0), arity: 2 },
                },
                Binding {
                    slots: vec![BinderInfo::anon()],
                    rhs: Rhs::Prim {
                        op: PrimOp::Mul,
                        args: vec![lv(1, 0), lv(1, 1)],
                    },
                },
            ],
            terminator: Terminator::Return { val: lv(2, 0) },
        };
        let (y, adj) = eval_both_scalar(&body, vec![5.0], 1.0);
        assert!((y - 25.0).abs() < 1e-6);
        assert!((adj_at(&adj, 0, 0) - 10.0).abs() < 1e-6);
    }

    #[test]
    fn reverse_dup3_sums_three_adjoints() {
        // Inputs = [x]. let [a, b, c] = dup_3 x in ((a+b)+c). d/dx = 3.
        let body = Body {
            bindings: vec![
                Binding {
                    slots: vec![BinderInfo::anon(), BinderInfo::anon(), BinderInfo::anon()],
                    rhs: Rhs::Dup { source: lv(0, 0), arity: 3 },
                },
                Binding {
                    slots: vec![BinderInfo::anon()],
                    rhs: Rhs::Prim {
                        op: PrimOp::Add,
                        args: vec![lv(1, 0), lv(1, 1)],
                    },
                },
                Binding {
                    slots: vec![BinderInfo::anon()],
                    rhs: Rhs::Prim {
                        op: PrimOp::Add,
                        args: vec![lv(2, 0), lv(1, 2)],
                    },
                },
            ],
            terminator: Terminator::Return { val: lv(3, 0) },
        };
        let (y, adj) = eval_both_scalar(&body, vec![7.0], 1.0);
        assert!((y - 21.0).abs() < 1e-6);
        assert!((adj_at(&adj, 0, 0) - 3.0).abs() < 1e-6);
    }

    #[test]
    fn reverse_drop_zeroes_dropped_slot() {
        // Inputs = [a, b]. drop [b]. return a.  d/da = 1, d/db = 0.
        let body = Body {
            bindings: vec![Binding {
                slots: vec![],
                rhs: Rhs::Drop { sources: vec![lv(0, 1)] },
            }],
            terminator: Terminator::Return { val: lv(0, 0) },
        };
        let (y, adj) = eval_both_scalar(&body, vec![5.0, 999.0], 1.0);
        assert!((y - 5.0).abs() < 1e-6);
        assert!((adj_at(&adj, 0, 0) - 1.0).abs() < 1e-6);
        assert_eq!(adj_at(&adj, 0, 1), 0.0);
    }

    #[test]
    fn reverse_multi_source_drop() {
        // Inputs = [a, b, c]. drop [b, c]. return a.
        let body = Body {
            bindings: vec![Binding {
                slots: vec![],
                rhs: Rhs::Drop { sources: vec![lv(0, 1), lv(0, 2)] },
            }],
            terminator: Terminator::Return { val: lv(0, 0) },
        };
        let (y, adj) = eval_both_scalar(&body, vec![5.0, 999.0, -42.0], 1.0);
        assert!((y - 5.0).abs() < 1e-6);
        assert!((adj_at(&adj, 0, 0) - 1.0).abs() < 1e-6);
        assert_eq!(adj_at(&adj, 0, 1), 0.0);
        assert_eq!(adj_at(&adj, 0, 2), 0.0);
    }

    #[test]
    fn reverse_diff_of_squares() {
        // Inputs = [x, y].
        // let [x1, x2] = dup_2 x
        // let [y1, y2] = dup_2 y
        // let s = x1 + y1
        // let d = x2 - y2
        // let p = s * d       -- = x^2 - y^2
        // return p
        // dp/dx = 2x = 6, dp/dy = -2y = -4
        let body = Body {
            bindings: vec![
                Binding {
                    slots: vec![BinderInfo::anon(), BinderInfo::anon()],
                    rhs: Rhs::Dup { source: lv(0, 0), arity: 2 },
                },
                Binding {
                    slots: vec![BinderInfo::anon(), BinderInfo::anon()],
                    rhs: Rhs::Dup { source: lv(0, 1), arity: 2 },
                },
                Binding {
                    slots: vec![BinderInfo::anon()],
                    rhs: Rhs::Prim {
                        op: PrimOp::Add,
                        args: vec![lv(1, 0), lv(2, 0)],
                    },
                },
                Binding {
                    slots: vec![BinderInfo::anon()],
                    rhs: Rhs::Prim {
                        op: PrimOp::Sub,
                        args: vec![lv(1, 1), lv(2, 1)],
                    },
                },
                Binding {
                    slots: vec![BinderInfo::anon()],
                    rhs: Rhs::Prim {
                        op: PrimOp::Mul,
                        args: vec![lv(3, 0), lv(4, 0)],
                    },
                },
            ],
            terminator: Terminator::Return { val: lv(5, 0) },
        };
        let (y, adj) = eval_both_scalar(&body, vec![3.0, 2.0], 1.0);
        assert!((y - 5.0).abs() < 1e-6);
        assert!((adj_at(&adj, 0, 0) - 6.0).abs() < 1e-6);
        assert!((adj_at(&adj, 0, 1) - (-4.0)).abs() < 1e-6);
    }

    #[test]
    fn reverse_matvec_vjp() {
        // Inputs = [W, x] at depth 0.
        // y = MatVec(W, x).  seed = ones.
        // dW[i,j] = x[j] (rows-times-x^T),  dx[j] = sum_i W[i,j].
        let body = Body {
            bindings: vec![Binding {
                slots: vec![BinderInfo::named("y")],
                rhs: Rhs::Prim {
                    op: PrimOp::MatVec,
                    args: vec![lv(0, 0), lv(0, 1)],
                },
            }],
            terminator: Terminator::Return { val: lv(1, 0) },
        };
        let w = Tensor::from_slice(
            Shape::matrix(2, 3), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let x = Tensor::from_slice(
            Shape::vector(3), &[0.5, 0.25, 0.125]);
        let mut env = ValEnv::new();
        env.push_frame(vec![w.clone(), x.clone()]);
        let mut traces: Vec<JoinTrace> = Vec::new();
        let start = env.current_depth();
        let _y = eval_forward(&body, &mut env, &mut traces);
        let mut adj = AdjEnv::new();
        adj.push_empty(env.frames[0].vals.len());
        let mut pos = traces.len();
        let seed = Tensor::ones(Shape::vector(2));
        eval_reverse(&body, &env, seed, &mut adj, &traces, &mut pos, start);
        let d_w = adj.get(&LocalVar { level_depth: 0, slot: 0 }).unwrap();
        let d_x = adj.get(&LocalVar { level_depth: 0, slot: 1 }).unwrap();
        // dW[i,j] = 1 * x[j]
        for i in 0..2 {
            for j in 0..3 {
                let exp = [0.5, 0.25, 0.125][j];
                assert!((d_w.data[i * 3 + j] - exp).abs() < 1e-5);
            }
        }
        // dx[j] = sum_i W[i,j] = [5, 7, 9]
        assert!((d_x.data[0] - 5.0).abs() < 1e-5);
        assert!((d_x.data[1] - 7.0).abs() < 1e-5);
        assert!((d_x.data[2] - 9.0).abs() < 1e-5);
        drop(traces);
    }

    #[test]
    fn shift_body_rebases_free_refs_only() {
        // Body:  let z = a + b in z    where a,b are at depth 0.
        // If we shift-body with threshold=0, delta=+2, both a,b become
        // level_depth=2 (rebased). The internal `z` at (1,0) stays as
        // (3,0) because threshold=0 applies to all levels >=0.
        //
        // If threshold=1, the free-var refs to depth-0 stay put and
        // only refs at depth >= 1 shift. Our body's internal `z` ref
        // (return at depth 1) becomes depth 3, but a,b at depth 0 stay.
        let body = Body {
            bindings: vec![Binding {
                slots: vec![BinderInfo::named("z")],
                rhs: Rhs::Prim {
                    op: PrimOp::Add,
                    args: vec![lv(0, 0), lv(0, 1)],
                },
            }],
            terminator: Terminator::Return { val: lv(1, 0) },
        };

        let shifted = shift_body(body.clone(), 1, 2);
        // a,b refs stay (level_depth < 1)
        match &shifted.bindings[0].rhs {
            Rhs::Prim { args, .. } => {
                assert_eq!(args[0], lv(0, 0));
                assert_eq!(args[1], lv(0, 1));
            }
            _ => panic!(),
        }
        // return ref shifts 1 → 3
        match &shifted.terminator {
            Terminator::Return { val } => assert_eq!(*val, lv(3, 0)),
            _ => panic!(),
        }

        // With threshold=0, ALL refs shift.
        let shifted_all = shift_body(body, 0, 2);
        match &shifted_all.bindings[0].rhs {
            Rhs::Prim { args, .. } => {
                assert_eq!(args[0], lv(2, 0));
                assert_eq!(args[1], lv(2, 1));
            }
            _ => panic!(),
        }
        match &shifted_all.terminator {
            Terminator::Return { val } => assert_eq!(*val, lv(3, 0)),
            _ => panic!(),
        }
    }

    #[test]
    fn primop_vjp_fd_check_scalar_unaries() {
        let cases: &[(PrimOp, f32)] = &[
            (PrimOp::Neg, 0.7),
            (PrimOp::Recip, 0.7),
            (PrimOp::Sqrt, 0.7),
            (PrimOp::Sin, 0.7),
            (PrimOp::Cos, 0.7),
            (PrimOp::Exp, 0.7),
            (PrimOp::Ln, 0.7),
            (PrimOp::MulConst(2.5), 0.7),
        ];
        for (op, x) in cases {
            let xt = Tensor::scalar(*x);
            let d = Tensor::scalar(1.0);
            let vjp = op.vjp(&[&xt], &d)[0].as_scalar();
            let h = 1e-4;
            let fp = op.apply(&[&Tensor::scalar(x + h)]).as_scalar();
            let fm = op.apply(&[&Tensor::scalar(x - h)]).as_scalar();
            let fd = (fp - fm) / (2.0 * h);
            let scale = vjp.abs().max(fd.abs()).max(1e-4);
            assert!((vjp - fd).abs() / scale < 1e-2,
                "op {:?}: vjp {} fd {}", op, vjp, fd);
        }
    }

    // ---- Join point tests ----

    #[test]
    fn join_dispatch_forward_and_reverse() {
        // Input x at (0,0). Join at depth 1 with two fields:
        //   field 0: p²  (dup p, mul)  — params at depth 2, its bindings at 3+
        //   field 1: 3p
        // Invoke field 0 with x. Expect y = x², d/dx = 2x.
        let field0 = JoinField {
            label: "square".to_string(),
            params: vec![BinderInfo::named("p")],
            body: Body {
                bindings: vec![
                    Binding {
                        slots: vec![BinderInfo::anon(), BinderInfo::anon()],
                        rhs: Rhs::Dup { source: lv(2, 0), arity: 2 },
                    },
                    Binding {
                        slots: vec![BinderInfo::anon()],
                        rhs: Rhs::Prim {
                            op: PrimOp::Mul,
                            args: vec![lv(3, 0), lv(3, 1)],
                        },
                    },
                ],
                terminator: Terminator::Return { val: lv(4, 0) },
            },
        };
        let field1 = JoinField {
            label: "triple".to_string(),
            params: vec![BinderInfo::named("p")],
            body: Body {
                bindings: vec![Binding {
                    slots: vec![BinderInfo::anon()],
                    rhs: Rhs::Prim {
                        op: PrimOp::MulConst(3.0),
                        args: vec![lv(2, 0)],
                    },
                }],
                terminator: Terminator::Return { val: lv(3, 0) },
            },
        };
        let body = Body {
            bindings: vec![Binding {
                slots: vec![],
                rhs: Rhs::Join { fields: vec![field0, field1] },
            }],
            terminator: Terminator::Invoke {
                join: JoinRef { level_depth: 1 },
                field: 0,
                args: vec![lv(0, 0)],
            },
        };
        let (y, adj) = eval_both_scalar(&body, vec![3.0], 1.0);
        assert!((y - 9.0).abs() < 1e-6);
        assert!((adj_at(&adj, 0, 0) - 6.0).abs() < 1e-6);
    }

    #[test]
    fn join_field_that_drops_its_param() {
        // Field ignores its param via explicit Drop and returns a const.
        // Reverse must give the arg a zero adjoint via the Drop dagger —
        // strictly, not silently.
        let field0 = JoinField {
            label: "ignore".to_string(),
            params: vec![BinderInfo::named("p")],
            body: Body {
                bindings: vec![
                    Binding {
                        slots: vec![],
                        rhs: Rhs::Drop { sources: vec![lv(2, 0)] },
                    },
                    Binding {
                        slots: vec![BinderInfo::anon()],
                        rhs: Rhs::Const(Tensor::scalar(42.0)),
                    },
                ],
                terminator: Terminator::Return { val: lv(4, 0) },
            },
        };
        let body = Body {
            bindings: vec![Binding {
                slots: vec![],
                rhs: Rhs::Join { fields: vec![field0] },
            }],
            terminator: Terminator::Invoke {
                join: JoinRef { level_depth: 1 },
                field: 0,
                args: vec![lv(0, 0)],
            },
        };
        let (y, adj) = eval_both_scalar(&body, vec![7.0], 1.0);
        assert!((y - 42.0).abs() < 1e-6);
        assert_eq!(adj_at(&adj, 0, 0), 0.0);
    }

    // ---- Liveness ----

    #[test]
    fn liveness_reads_death_sites_off_syntax() {
        // let [a,b] = dup_2 x        -- binding 0, depth 1
        // let c = a * b              -- binding 1, depth 2: consumes (1,0),(1,1)
        // drop []                    -- (none)
        // return c                   -- terminator consumes (2,0)
        let body = Body {
            bindings: vec![
                Binding {
                    slots: vec![BinderInfo::anon(), BinderInfo::anon()],
                    rhs: Rhs::Dup { source: lv(0, 0), arity: 2 },
                },
                Binding {
                    slots: vec![BinderInfo::anon()],
                    rhs: Rhs::Prim {
                        op: PrimOp::Mul,
                        args: vec![lv(1, 0), lv(1, 1)],
                    },
                },
            ],
            terminator: Terminator::Return { val: lv(2, 0) },
        };
        let death = liveness(&body, 1);
        assert_eq!(death[&(1, 0)], DeathSite::Binding { depth: 2 });
        assert_eq!(death[&(1, 1)], DeathSite::Binding { depth: 2 });
        assert_eq!(death[&(2, 0)], DeathSite::Terminator);
    }

    #[test]
    fn liveness_marks_dropped_slots() {
        // Inputs [a,b] at 0. drop [b's dup] pattern:
        // let [b1] = dup_1 b   -- rename, binding 0 depth 1
        // drop [b1]            -- binding 1 depth 2 consumes (1,0)
        // return a
        let body = Body {
            bindings: vec![
                Binding {
                    slots: vec![BinderInfo::anon()],
                    rhs: Rhs::Dup { source: lv(0, 1), arity: 1 },
                },
                Binding {
                    slots: vec![],
                    rhs: Rhs::Drop { sources: vec![lv(1, 0)] },
                },
            ],
            terminator: Terminator::Return { val: lv(0, 0) },
        };
        let death = liveness(&body, 1);
        assert_eq!(death[&(1, 0)], DeathSite::Binding { depth: 2 });
    }

    // ---- Micro attention: seq=2, d=2, one query row, end-to-end FD ----
    //
    // Real transformer attention shape at micro scale:
    //   s_j   = q · k_j            (dot products, j = 1, 2)
    //   a_j   = softmax(s_1, s_2)_j
    //   out   = a_1 v_1 + a_2 v_2
    //   loss  = SumAll(out)
    // Every reuse is an explicit Dup; every value consumed exactly once.

    fn dot_product(bindings: &mut Vec<Binding>, next: &mut u32, a: Variable, b: Variable) -> Variable {
        // hadamard then sum
        bindings.push(Binding {
            slots: vec![BinderInfo::anon()],
            rhs: Rhs::Prim { op: PrimOp::Mul, args: vec![a, b] },
        });
        let had = Variable::Local(LocalVar { level_depth: *next, slot: 0 });
        *next += 1;
        bindings.push(Binding {
            slots: vec![BinderInfo::anon()],
            rhs: Rhs::Prim { op: PrimOp::SumAll, args: vec![had] },
        });
        let s = Variable::Local(LocalVar { level_depth: *next, slot: 0 });
        *next += 1;
        s
    }

    #[test]
    fn micro_attention_forward_and_fd_gradients() {
        // Inputs at depth 0: q(0), k1(1), k2(2), v1(3), v2(4) — all vectors of d=2.
        let d = 2usize;
        let build = || -> Body {
            let mut bs: Vec<Binding> = Vec::new();
            let mut next: u32 = 1; // depth of the next binding

            let inp = |slot: u32| Variable::Local(LocalVar { level_depth: 0, slot });

            // q used twice (two dots) → dup_2
            bs.push(Binding {
                slots: vec![BinderInfo::named("q_a"), BinderInfo::named("q_b")],
                rhs: Rhs::Dup { source: inp(0), arity: 2 },
            });
            let q_a = Variable::Local(LocalVar { level_depth: next, slot: 0 });
            let q_b = Variable::Local(LocalVar { level_depth: next, slot: 1 });
            next += 1;

            let s1 = dot_product(&mut bs, &mut next, q_a, inp(1));
            let s2 = dot_product(&mut bs, &mut next, q_b, inp(2));

            // softmax over two scalars
            bs.push(Binding {
                slots: vec![BinderInfo::anon()],
                rhs: Rhs::Prim { op: PrimOp::Exp, args: vec![s1] },
            });
            let e1 = Variable::Local(LocalVar { level_depth: next, slot: 0 });
            next += 1;
            bs.push(Binding {
                slots: vec![BinderInfo::anon()],
                rhs: Rhs::Prim { op: PrimOp::Exp, args: vec![s2] },
            });
            let e2 = Variable::Local(LocalVar { level_depth: next, slot: 0 });
            next += 1;

            // e1, e2 each used twice (numerator + Z) → dup_2 each
            bs.push(Binding {
                slots: vec![BinderInfo::anon(), BinderInfo::anon()],
                rhs: Rhs::Dup { source: e1, arity: 2 },
            });
            let (e1n, e1z) = (
                Variable::Local(LocalVar { level_depth: next, slot: 0 }),
                Variable::Local(LocalVar { level_depth: next, slot: 1 }),
            );
            next += 1;
            bs.push(Binding {
                slots: vec![BinderInfo::anon(), BinderInfo::anon()],
                rhs: Rhs::Dup { source: e2, arity: 2 },
            });
            let (e2n, e2z) = (
                Variable::Local(LocalVar { level_depth: next, slot: 0 }),
                Variable::Local(LocalVar { level_depth: next, slot: 1 }),
            );
            next += 1;

            bs.push(Binding {
                slots: vec![BinderInfo::named("Z")],
                rhs: Rhs::Prim { op: PrimOp::Add, args: vec![e1z, e2z] },
            });
            let z = Variable::Local(LocalVar { level_depth: next, slot: 0 });
            next += 1;
            bs.push(Binding {
                slots: vec![BinderInfo::anon()],
                rhs: Rhs::Prim { op: PrimOp::Recip, args: vec![z] },
            });
            let zinv = Variable::Local(LocalVar { level_depth: next, slot: 0 });
            next += 1;
            bs.push(Binding {
                slots: vec![BinderInfo::anon(), BinderInfo::anon()],
                rhs: Rhs::Dup { source: zinv, arity: 2 },
            });
            let (zinv1, zinv2) = (
                Variable::Local(LocalVar { level_depth: next, slot: 0 }),
                Variable::Local(LocalVar { level_depth: next, slot: 1 }),
            );
            next += 1;

            bs.push(Binding {
                slots: vec![BinderInfo::named("a1")],
                rhs: Rhs::Prim { op: PrimOp::Mul, args: vec![e1n, zinv1] },
            });
            let a1 = Variable::Local(LocalVar { level_depth: next, slot: 0 });
            next += 1;
            bs.push(Binding {
                slots: vec![BinderInfo::named("a2")],
                rhs: Rhs::Prim { op: PrimOp::Mul, args: vec![e2n, zinv2] },
            });
            let a2 = Variable::Local(LocalVar { level_depth: next, slot: 0 });
            next += 1;

            // Broadcast attention weights to d, weight the values, add.
            bs.push(Binding {
                slots: vec![BinderInfo::anon()],
                rhs: Rhs::Prim { op: PrimOp::Broadcast(Shape::vector(d)), args: vec![a1] },
            });
            let a1v = Variable::Local(LocalVar { level_depth: next, slot: 0 });
            next += 1;
            bs.push(Binding {
                slots: vec![BinderInfo::anon()],
                rhs: Rhs::Prim { op: PrimOp::Broadcast(Shape::vector(d)), args: vec![a2] },
            });
            let a2v = Variable::Local(LocalVar { level_depth: next, slot: 0 });
            next += 1;

            bs.push(Binding {
                slots: vec![BinderInfo::anon()],
                rhs: Rhs::Prim { op: PrimOp::Mul, args: vec![a1v, inp(3)] },
            });
            let w1 = Variable::Local(LocalVar { level_depth: next, slot: 0 });
            next += 1;
            bs.push(Binding {
                slots: vec![BinderInfo::anon()],
                rhs: Rhs::Prim { op: PrimOp::Mul, args: vec![a2v, inp(4)] },
            });
            let w2 = Variable::Local(LocalVar { level_depth: next, slot: 0 });
            next += 1;

            bs.push(Binding {
                slots: vec![BinderInfo::named("out")],
                rhs: Rhs::Prim { op: PrimOp::Add, args: vec![w1, w2] },
            });
            let out = Variable::Local(LocalVar { level_depth: next, slot: 0 });
            next += 1;

            bs.push(Binding {
                slots: vec![BinderInfo::named("loss")],
                rhs: Rhs::Prim { op: PrimOp::SumAll, args: vec![out] },
            });
            let loss = Variable::Local(LocalVar { level_depth: next, slot: 0 });

            Body {
                bindings: bs,
                terminator: Terminator::Return { val: loss },
            }
        };

        let run = |q: &[f32], k1: &[f32], k2: &[f32], v1: &[f32], v2: &[f32]| -> (f32, AdjEnv, ValEnv) {
            let body = build();
            let mut env = ValEnv::new();
            env.push_frame(vec![
                Tensor::from_slice(Shape::vector(d), q),
                Tensor::from_slice(Shape::vector(d), k1),
                Tensor::from_slice(Shape::vector(d), k2),
                Tensor::from_slice(Shape::vector(d), v1),
                Tensor::from_slice(Shape::vector(d), v2),
            ]);
            let mut traces = Vec::new();
            let start = env.current_depth();
            let y = eval_forward(&body, &mut env, &mut traces).as_scalar();
            let mut adj = AdjEnv::new();
            adj.push_empty(5);
            let mut pos = traces.len();
            eval_reverse(&body, &env, Tensor::scalar(1.0), &mut adj, &traces, &mut pos, start);
            (y, adj, env)
        };

        let q = [0.3f32, -0.5];
        let k1 = [0.8f32, 0.1];
        let k2 = [-0.2f32, 0.6];
        let v1 = [1.0f32, 2.0];
        let v2 = [-1.5f32, 0.5];

        let (y0, adj, _env) = run(&q, &k1, &k2, &v1, &v2);

        // Analytic check of forward: softmax(q·k1, q·k2) weighted v-sum, summed.
        let s1 = q[0] * k1[0] + q[1] * k1[1];
        let s2 = q[0] * k2[0] + q[1] * k2[1];
        let (m1, m2) = (s1.exp(), s2.exp());
        let zz = m1 + m2;
        let (a1, a2) = (m1 / zz, m2 / zz);
        let expected: f32 = (0..d).map(|i| a1 * v1[i] + a2 * v2[i]).sum();
        assert!((y0 - expected).abs() < 1e-5, "forward {} vs {}", y0, expected);

        // FD check every input coordinate against reverse-mode adjoints.
        let h = 1e-3f32;
        let inputs: [&[f32]; 5] = [&q, &k1, &k2, &v1, &v2];
        for (slot, base) in inputs.iter().enumerate() {
            let adj_t = adj
                .get(&LocalVar { level_depth: 0, slot: slot as u32 })
                .expect("input adjoint present");
            for i in 0..d {
                let mut plus: Vec<Vec<f32>> = inputs.iter().map(|s| s.to_vec()).collect();
                plus[slot][i] += h;
                let mut minus: Vec<Vec<f32>> = inputs.iter().map(|s| s.to_vec()).collect();
                minus[slot][i] -= h;
                let (yp, _, _) = run(&plus[0], &plus[1], &plus[2], &plus[3], &plus[4]);
                let (ym, _, _) = run(&minus[0], &minus[1], &minus[2], &minus[3], &minus[4]);
                let fd = (yp - ym) / (2.0 * h);
                let an = adj_t.data[i];
                assert!(
                    (an - fd).abs() < 5e-3,
                    "input {} coord {}: analytic {} vs FD {}",
                    slot, i, an, fd
                );
            }
        }
    }
}