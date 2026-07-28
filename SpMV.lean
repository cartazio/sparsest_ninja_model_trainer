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

def sparseMatVec
    {MatrixForm : Type u} {InputForm : Type v} {OutputForm : Type w}
    [matrixLayout : Layout MatrixForm 2]
    [inputLayout : Layout InputForm 1]
    [outputLayout : Layout OutputForm 1]
    (matrix : Array2 MatrixForm)
    (input : Array1 InputForm)
    (output : Array1 OutputForm) : IO Unit := do
  let matrixShape := matrixLayout.logicalShape matrix.form
  let inputSize := inputLayout.logicalShape input.form 0
  let outputSize := outputLayout.logicalShape output.form 0
  if matrixShape 1 != inputSize || matrixShape 0 != outputSize then
    throw (IO.userError "sparseMatVec: incompatible logical shapes")

  let inputValues ← loadDense1 input
  let sums ← foldAddresses matrix.form
      (Array.mkArray outputSize 0.0) fun sums address => do
    let ij := matrixLayout.toIndex matrix.form address
    let a ← matrix.readAddress address
    pure (sums.set! (ij 0) (sums[ij 0]! + a * inputValues[ij 1]!))

  let _ ← foldAddresses output.form () fun _ address => do
    let i := outputLayout.toIndex output.form address 0
    output.writeAddress address sums[i]!
  pure ()
