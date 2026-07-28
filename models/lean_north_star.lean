import Std

/-!
Semantic north star for the layout rewrite.

Ranks are static. Extents are runtime values.
Types describe representation and decomposition structure; they do not pretend
that a Morton/Hilbert carrier has a statically known true extent.

API reference: Carter Schonwald's
`Numerical.Array.Layout.Base.Layout` in wellposed/numerical.

Intentional modernization:
* remove the historical `basic` prefixes;
* make the unsafe address-to-flat-slot escape explicitly partial;
* replace the old generalized dense slice name and strided range triple with
  non-strided `RSlice`;
* make `applyProjection` the core rectilinear operation.
-/

namespace LessSludge

/- `Index rank` is intentionally the same representation as Carter's
rank-indexed `Shape rank Int` in the Haskell source. -/
abbrev Shape (rank : Nat) := Fin rank → Nat
abbrev Index (rank : Nat) := Shape rank

structure AddressRange (Address : Type) where
  least : Address
  greatest : Address

/-- Representation-owned layout operations. -/
class Layout (Form : Type) where
  Rank : Nat
  Address : Type
  LogicalForm : Type
  Transposed : Type

  logicalShape : Form → Shape Rank
  logicalForm : Form → LogicalForm
  transpose : Form → Transposed

  compareIndex : Form → Index Rank → Index Rank → Ordering

  addressRange : Form → Option (AddressRange Address)
  toAddress : Form → Index Rank → Option Address
  toIndex : Form → Address → Index Rank
  nextAddress : Form → Address → Option Address
  nextIndex :
    Form →
    Index Rank →
    Option Address →
    Option (Index Rank × Address)

  addressPopCount : Form → AddressRange Address → Nat

  /--
  Modernized form of Haskell's explicitly unsafe `basicAddressAsInt`.
  `none` means that this layout/address is not directly paired with a flat
  storage slot. It must not grow a detached address-to-storage plan.
  -/
  addressAsNat? : Form → Address → Option Nat

  /-- Semantically repeated `nextAddress`; negative shifts walk backwards. -/
  affineAddressShift : Form → Address → Int → Option Address

/-!
The Haskell class also has `fromSomeAddress`, needed for heterogeneous
zero-copy concatenation through `Dynamic`. It is intentionally not translated
until the Lean representation of existential/erased layouts is chosen.
-/

abbrev RankOf (Form : Type) [Layout Form] :=
  Layout.Rank (Form := Form)

abbrev AddressOf (Form : Type) [Layout Form] :=
  Layout.Address (Form := Form)

/-- Leftmost coordinate is innermost. Extents remain values. -/
structure Rowed (rank : Nat) where
  shape : Shape rank

/-- Rightmost coordinate is innermost. Extents remain values. -/
structure Columned (rank : Nat) where
  shape : Shape rank

/-- The permutation is also a value; construction must validate bijectivity. -/
structure CoordinatePermutation (rank : Nat) where
  axisAtPriority : Fin rank → Fin rank
  priorityOfAxis : Fin rank → Fin rank
  leftInverse :
    ∀ priority, priorityOfAxis (axisAtPriority priority) = priority
  rightInverse :
    ∀ axis, axisAtPriority (priorityOfAxis axis) = axis

/--
Priority zero is innermost. These definitions state the XYZ convention rather
than leaving "leftmost" and "rightmost" as comments.
-/
def rowedCoordinateOrder (rank : Nat) : CoordinatePermutation rank where
  axisAtPriority := id
  priorityOfAxis := id
  leftInverse := by intro priority; rfl
  rightInverse := by intro axis; rfl

def columnedCoordinateOrder (rank : Nat) : CoordinatePermutation rank where
  axisAtPriority := Fin.rev
  priorityOfAxis := Fin.rev
  leftInverse := by
    intro priority
    exact Fin.rev_rev priority
  rightInverse := by
    intro axis
    exact Fin.rev_rev axis

structure Permuted (rank : Nat) where
  shape : Shape rank
  innermostFirst : CoordinatePermutation rank

namespace Ordered

def elementCount {rank : Nat} (shape : Shape rank) : Nat :=
  (List.finRange rank).foldl (fun count axis => count * shape axis) 1

def inBounds {rank : Nat} (shape : Shape rank) (index : Index rank) : Bool :=
  (List.finRange rank).all (fun axis => index axis < shape axis)

def strideAtPriority
    {rank : Nat}
    (shape : Shape rank)
    (order : CoordinatePermutation rank)
    (priority : Nat) : Nat :=
  (List.range priority).foldl
    (fun stride candidate =>
      if h : candidate < rank then
        stride * shape (order.axisAtPriority ⟨candidate, h⟩)
      else
        stride)
    1

def address
    {rank : Nat}
    (shape : Shape rank)
    (order : CoordinatePermutation rank)
    (index : Index rank) : Nat :=
  (List.finRange rank).foldl
    (fun offset priority =>
      let axis := order.axisAtPriority priority
      offset + index axis * strideAtPriority shape order priority)
    0

def index
    {rank : Nat}
    (shape : Shape rank)
    (order : CoordinatePermutation rank)
    (address : Nat) : Index rank :=
  fun axis =>
    let extent := shape axis
    if extent = 0 then
      0
    else
      address /
          strideAtPriority shape order (order.priorityOfAxis axis) %
        extent

def addressRange {rank : Nat} (shape : Shape rank) : Option (AddressRange Nat) :=
  match elementCount shape with
  | 0 => none
  | count + 1 => some ⟨0, count⟩

def nextAddress {rank : Nat} (shape : Shape rank) (address : Nat) : Option Nat :=
  let next := address + 1
  if next < elementCount shape then some next else none

def nextIndex
    {rank : Nat}
    (shape : Shape rank)
    (order : CoordinatePermutation rank)
    (current : Index rank) : Option (Index rank × Nat) := do
  let currentAddress ←
    if inBounds shape current then some (address shape order current) else none
  let following ← nextAddress shape currentAddress
  pure (index shape order following, following)

def addressPopCount
    {rank : Nat}
    (shape : Shape rank)
    (range : AddressRange Nat) : Nat :=
  if range.least ≤ range.greatest ∧ range.greatest < elementCount shape then
    range.greatest - range.least + 1
  else
    0

def addressAsNat?
    {rank : Nat}
    (shape : Shape rank)
    (address : Nat) : Option Nat :=
  if address < elementCount shape then some address else none

def affineAddressShift
    {rank : Nat}
    (shape : Shape rank)
    (address : Nat)
    (displacement : Int) : Option Nat :=
  if 0 ≤ displacement then
    let shifted := address + displacement.toNat
    if shifted < elementCount shape then some shifted else none
  else
    let magnitude := (-displacement).toNat
    if magnitude ≤ address then
      let shifted := address - magnitude
      if shifted < elementCount shape then some shifted else none
    else
      none

def reverseShape {rank : Nat} (shape : Shape rank) : Shape rank :=
  fun axis => shape axis.rev

end Ordered

instance rowedLayout (rank : Nat) : Layout (Rowed rank) where
  Rank := rank
  Address := Nat
  LogicalForm := Rowed rank
  Transposed := Columned rank
  logicalShape := Rowed.shape
  logicalForm := id
  transpose := fun form => ⟨Ordered.reverseShape form.shape⟩
  compareIndex := fun form left right =>
    compare
      (Ordered.address form.shape (rowedCoordinateOrder rank) left)
      (Ordered.address form.shape (rowedCoordinateOrder rank) right)
  addressRange := fun form => Ordered.addressRange form.shape
  toAddress := fun form index =>
    if Ordered.inBounds form.shape index then
      some (Ordered.address form.shape (rowedCoordinateOrder rank) index)
    else
      none
  toIndex := fun form address =>
    Ordered.index form.shape (rowedCoordinateOrder rank) address
  nextAddress := fun form address => Ordered.nextAddress form.shape address
  nextIndex := fun form current _hint =>
    Ordered.nextIndex form.shape (rowedCoordinateOrder rank) current
  addressPopCount := fun form range =>
    Ordered.addressPopCount form.shape range
  addressAsNat? := fun form address =>
    Ordered.addressAsNat? form.shape address
  affineAddressShift := fun form address displacement =>
    Ordered.affineAddressShift form.shape address displacement

instance columnedLayout (rank : Nat) : Layout (Columned rank) where
  Rank := rank
  Address := Nat
  LogicalForm := Columned rank
  Transposed := Rowed rank
  logicalShape := Columned.shape
  logicalForm := id
  transpose := fun form => ⟨Ordered.reverseShape form.shape⟩
  compareIndex := fun form left right =>
    compare
      (Ordered.address form.shape (columnedCoordinateOrder rank) left)
      (Ordered.address form.shape (columnedCoordinateOrder rank) right)
  addressRange := fun form => Ordered.addressRange form.shape
  toAddress := fun form index =>
    if Ordered.inBounds form.shape index then
      some (Ordered.address form.shape (columnedCoordinateOrder rank) index)
    else
      none
  toIndex := fun form address =>
    Ordered.index form.shape (columnedCoordinateOrder rank) address
  nextAddress := fun form address => Ordered.nextAddress form.shape address
  nextIndex := fun form current _hint =>
    Ordered.nextIndex form.shape (columnedCoordinateOrder rank) current
  addressPopCount := fun form range =>
    Ordered.addressPopCount form.shape range
  addressAsNat? := fun form address =>
    Ordered.addressAsNat? form.shape address
  affineAddressShift := fun form address displacement =>
    Ordered.affineAddressShift form.shape address displacement

namespace InstanceChecks

def xyzShape : Shape 3 := fun axis => #[2, 3, 2][axis]
def index100 : Index 3 := fun axis => #[1, 0, 0][axis]
def index001 : Index 3 := fun axis => #[0, 0, 1][axis]
def rowedXYZ : Rowed 3 := ⟨xyzShape⟩
def columnedXYZ : Columned 3 := ⟨xyzShape⟩

example :
    (show Option Nat from
      Layout.toAddress rowedXYZ index100) = some 1 := by decide
example :
    (show Option Nat from
      Layout.toAddress columnedXYZ index001) = some 1 := by decide
example :
    (Layout.toIndex rowedXYZ (6 : Nat)) (0 : Fin 3) = 0 := by decide
example :
    (Layout.toIndex rowedXYZ (6 : Nat)) (2 : Fin 3) = 1 := by decide
example :
    (Layout.toIndex columnedXYZ (6 : Nat)) (0 : Fin 3) = 1 := by decide
example :
    Layout.nextAddress rowedXYZ (11 : Nat) = none := by decide

end InstanceChecks

/--
Non-strided, rank-aware projection.

`pick` consumes an axis and removes it.
`keep` consumes an axis and retains a half-open interval.
`all` consumes and retains a complete axis.
-/
inductive RSlice : Nat → Nat → Type where
  | nil : RSlice 0 0
  | pick {srcRank dstRank : Nat} :
      (coordinate : Nat) →
      RSlice srcRank dstRank →
      RSlice (Nat.succ srcRank) dstRank
  | keep {srcRank dstRank : Nat} :
      (first pastLast : Nat) →
      RSlice srcRank dstRank →
      RSlice (Nat.succ srcRank) (Nat.succ dstRank)
  | all {srcRank dstRank : Nat} :
      RSlice srcRank dstRank →
      RSlice (Nat.succ srcRank) (Nat.succ dstRank)

inductive ProjectionError where
  | pickedCoordinateOutOfBounds
  | emptyOrReversedInterval
  | intervalOutOfBounds

/--
Rectilinearity means that non-strided rank-changing projection is a core
operation. `rectilinearShape` is structural: for a nested layout it is the
outer tile-grid extent, not the full logical extent.
-/
class RectilinearLayout (Form : Type) extends Layout Form where
  Projected :
    {resultRank : Nat} →
    RSlice (Layout.Rank (Form := Form)) resultRank →
    Type
  projectedLayout :
    {resultRank : Nat} →
    (slice : RSlice (Layout.Rank (Form := Form)) resultRank) →
    Layout (Projected slice)
  projectedRank :
    {resultRank : Nat} →
    (slice : RSlice (Layout.Rank (Form := Form)) resultRank) →
    Layout.Rank (Form := Projected slice) = resultRank
  rectilinearShape : Form → Shape (Layout.Rank (Form := Form))
  applyProjection :
    {resultRank : Nat} →
    (form : Form) →
    (slice : RSlice (Layout.Rank (Form := Form)) resultRank) →
    Except ProjectionError (Projected slice)

/-!
Deliberately absent until their laws are stated:

* a factorization class;
* a blocked-layout subclass;
* `Padded`;
* kernel tile memory capabilities.

In particular, a name plus an associated `Decomposition` type is not yet a
law. A pure function ending in `Unit` is not a mutable tile handle. Wrapping a
rank-indexed family while using it at only one rank is not enough to explain
the higher-kinded role of padding.
-/

end LessSludge
