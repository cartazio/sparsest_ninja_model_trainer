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

private def loadDense2
    {Form : Type u} [layout : Layout Form 2]
    (array : Array2 Form) : IO (Array Float) := do
  let shape := layout.logicalShape array.form
  let columns := shape 1
  foldAddresses array.form (Array.replicate (shape 0 * columns) 0.0)
    fun values address => do
      let ij := layout.toIndex array.form address
      let value ← array.readAddress address
      pure (values.set! (ij 0 * columns + ij 1) value)

def sparseMatMul
    {LeftForm : Type u} {RightForm : Type v} {OutForm : Type w}
    [leftLayout : Layout LeftForm 2]
    [rightLayout : Layout RightForm 2]
    [outLayout : Layout OutForm 2]
    (left : Array2 LeftForm)
    (right : Array2 RightForm)
    (out : Array2 OutForm) : IO Unit := do
  let leftShape := leftLayout.logicalShape left.form
  let rightShape := rightLayout.logicalShape right.form
  let outShape := outLayout.logicalShape out.form
  let rows := leftShape 0
  let shared := leftShape 1
  let columns := rightShape 1
  if rightShape 0 != shared ||
      outShape 0 != rows || outShape 1 != columns then
    throw (IO.userError "sparseMatMul: incompatible logical shapes")

  let rightValues ← loadDense2 right
  let sums ← foldAddresses left.form
      (Array.replicate (rows * columns) 0.0) fun sums address => do
    let ij := leftLayout.toIndex left.form address
    let a ← left.readAddress address
    let rec addRow : Nat → Array Float → Array Float
      | 0, sums => sums
      | k + 1, sums =>
          let sums := sums.set! (ij 0 * columns + k)
            (sums[ij 0 * columns + k]! +
              a * rightValues[ij 1 * columns + k]!)
          addRow k sums
    pure (addRow columns sums)

  let _ ← foldAddresses out.form () fun _ address => do
    let ik := outLayout.toIndex out.form address
    out.writeAddress address sums[ik 0 * columns + ik 1]!
  pure ()
