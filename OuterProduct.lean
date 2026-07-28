abbrev Index (rank : Nat) := Fin rank → Nat
structure AddressRange (α : Type u) where
  least : α
  greatest : α
class Layout (Form : Type u) (rank : Nat) where
  Address : Type v
  LogicalForm : Type w
  logicalShape : Form → Index rank
  blockExtent : Form → Index rank
  logicalForm : Form → LogicalForm
  compareIndex : Form → Index rank → Index rank → Ordering
  toAddress : Form → Index rank → Option Address
  toIndex : Form → Address → Index rank
  addressRange : Form → Option (AddressRange Address)
  nextAddress : Form → Address → Option Address
  previousAddress : Form → Address → Option Address
  seekGE : Form → Index rank → Option Address → Option (Index rank × Address)
  seekLE : Form → Index rank → Option Address → Option (Index rank × Address)
  addressPopulation : Form → AddressRange Address → Nat
  shiftAddress : Form → Address → Int → Option Address
structure Array1 (Form : Type u) [layout : Layout Form 1] where
  form : Form
  readAddress : layout.Address → IO Float
  writeAddress : layout.Address → Float → IO Unit
structure Array2 (Form : Type u) [layout : Layout Form 2] where
  form : Form
  readAddress : layout.Address → IO Float
  writeAddress : layout.Address → Float → IO Unit

private def foldAddresses
    {Form : Type u} {rank : Nat} [layout : Layout Form rank]
    {State : Type} (form : Form) (initial : State)
    (step : State → layout.Address → IO State) : IO State := do
  let rec go : Nat → Option layout.Address → State → IO State
    | 0, _, state => pure state
    | _ + 1, none, state => pure state
    | fuel + 1, some address, state => do
        let state ← step state address
        go fuel (layout.nextAddress form address) state
  match layout.addressRange form with
  | none => pure initial
  | some range =>
      go (layout.addressPopulation form range) (some range.least) initial

private def loadDense1
    {Form : Type u} [layout : Layout Form 1]
    (array : Array1 Form) : IO (Array Float) := do
  let size := layout.logicalShape array.form 0
  foldAddresses array.form (Array.mkArray size 0.0) fun values address => do
    let value ← array.readAddress address
    let i := layout.toIndex array.form address 0
    pure (values.set! i value)

def outerProduct
    {LeftForm : Type u} {RightForm : Type v} {OutForm : Type w}
    [leftLayout : Layout LeftForm 1]
    [rightLayout : Layout RightForm 1]
    [outLayout : Layout OutForm 2]
    (left : Array1 LeftForm) (right : Array1 RightForm)
    (out : Array2 OutForm) : IO Unit := do
  let outShape := outLayout.logicalShape out.form
  let leftSize := leftLayout.logicalShape left.form 0
  let rightSize := rightLayout.logicalShape right.form 0
  if outShape 0 != leftSize || outShape 1 != rightSize then
    throw (IO.userError "outerProduct: incompatible logical shapes")
  let leftValues ← loadDense1 left
  let rightValues ← loadDense1 right
  let _ ← foldAddresses out.form () fun _ address => do
    let ij := outLayout.toIndex out.form address
    out.writeAddress address (leftValues[ij 0]! * rightValues[ij 1]!)
  pure ()
