/-!
The executor of PAL pages: `parse`'s output and `run` of scripts/exp310_page.py, retold in Lean.
The Python line stands in a comment beside each clause.

A number is an `Int`, a missing one (Python's `None`) is `none`.
Only the operations that Crossing's programs use are described: set, add, digit, look, save, jpos, jnot, end.
One difference: a cell that was never written stops Python with a KeyError; here it reads as `none`.
-/
namespace Crossing

/-- The names of the cells in Crossing's programs. -/
inductive Cell
  | c1 | c2 | was | permit | slot | g | j | r1 | r2 | s1 | s2 | w1 | y1
  deriving DecidableEq, Repr

/-- The words of a look. -/
inductive Word
  | small | tiny | blue | yellow
  deriving DecidableEq, Repr

/-- A row's argument: a number written in the row, or a cell. -/
inductive Arg
  | num (n : Int)
  | cell (c : Cell)
  deriving DecidableEq, Repr

/-- The places a digit is taken from. `PLACE = {('right', '1'): 1, ('right', '2'): 2, ('down', '1'): 3, ('down', '2'): 4}` -/
inductive Place
  | right1 | right2 | down1 | down2
  deriving DecidableEq, Repr

/-- One row of a page. A jump holds the number of the row it goes to: `page['at'][a[1]]`, looked up by the project's own `parse`. -/
inductive Row
  | set (dst : Cell) (a : Arg)
  | add (dst : Cell) (a b : Arg)
  | look (words : List Word) (r0 r1 r2 r3 c0 c1 c2 c3 : Arg)
  | digit (dst : Cell) (p : Place)
  | save (src : Cell) (name : Cell)
  | jpos (a : Arg) (to : Nat)
  | jnot (a : Arg) (to : Nat)
  | done                                                     -- `end`
  deriving DecidableEq, Repr

structure Page where
  opens : List Cell
  rows : List Row

/-- A Python dict from cells to values. -/
abbrev Cells := List (Cell × Option Int)

/-- `d.get(c)` -/
def Cells.get (d : Cells) (c : Cell) : Option Int := (d.lookup c).join

/-- `d[c] = v` -/
def Cells.put (d : Cells) (c : Cell) (v : Option Int) : Cells :=
  if d.any (fun x => x.1 == c) then d.map (fun x => if x.1 == c then (c, v) else x) else d ++ [(c, v)]

/-- `MAGS = list(range(11)); while MAGS[-1] < 160: MAGS.append(max(MAGS[-1] + 1, round(MAGS[-1] * 1.2)))`: the numbers of the language's book -/
def mags : List Int := [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 17, 20, 24, 29, 35, 42, 50, 60, 72, 86, 103, 124, 149, 179]

def size (x : Int) : Int := if x < 0 then -x else x

/-- `NEAR = [min(MAGS, key=lambda m: (abs(m - x), m)) for x in range(2000)]`: the nearest number of the book, the smaller of two equally near -/
def near (x : Int) : Int := mags.foldl (fun best m => if size (m - x) < size (best - x) then m else best) 0

/-- `g = lambda x: NEAR[min(abs(x), 1999)] * (1 if x >= 0 else -1)` -/
def g (x : Int) : Int := near (min (size x) 1999) * (if x ≥ 0 then 1 else -1)

/-- A place on the eye's grid, (across, down), or `none`. -/
abbrev Reading := Option (Int × Int)

/-- The bounds of a look's field; `none` where a digit was missing. -/
abbrev Box := List (Option Int)

abbrev Eyes := List Word → Box → Reading

/-- The local variables of `run`. -/
structure Exec where
  cell : Cells
  saved : Cells := []
  asked : List (List Word × Box) := []
  i : Nat := 0
  now : Reading := none
  path : List Nat := []

/-- `val = lambda x: int(x) if number(x) else cell[x]` -/
def Exec.val (e : Exec) : Arg → Option Int
  | .num n => some n
  | .cell c => e.cell.get c

/-- `None if None in b[k:k + 2] else b[k] * 10 + b[k + 1]` -/
def bound : Option Int → Option Int → Option Int
  | some x, some y => some (x * 10 + y)
  | _, _ => none

/-- `now = dict(zip((1, 2, 3, 4), (z[0] // 10, z[0] % 10, z[1] // 10, z[1] % 10))) if z else {}` and `now.get(PLACE[a[2], a[3]])` -/
def digitOf (z : Reading) (p : Place) : Option Int :=
  match z with
  | none => none
  | some (across, down) =>
    match p with
    | .right1 => some (across / 10)
    | .right2 => some (across % 10)
    | .down1 => some (down / 10)
    | .down2 => some (down % 10)

/-- `v is not None and v > 0` -/
def isPos : Option Int → Bool
  | some v => v > 0
  | none => false

/-- One turn of `run`'s while loop, after `path.append(i); i += 1`. -/
def stepRow (eyes : Eyes) (r : Row) (e : Exec) : Exec :=
  match r with
  | .look words r0 r1 r2 r3 c0 c1 c2 c3 =>
    -- b = [val(x) for x in a[r + 1:c] + a[c + 1:]]
    -- b = tuple(None if None in b[k:k + 2] else b[k] * 10 + b[k + 1] for k in (0, 2, 4, 6))
    let b := [bound (e.val r0) (e.val r1), bound (e.val r2) (e.val r3), bound (e.val c0) (e.val c1), bound (e.val c2) (e.val c3)]
    -- asked.append((' '.join(a[:r]), b));  z = eyes(a[:r], b);  now = ...
    { e with asked := e.asked ++ [(words, b)], now := eyes words b }
  | .digit dst p =>
    -- cell[a[0]] = now.get(PLACE[a[2], a[3]])
    { e with cell := e.cell.put dst (digitOf e.now p) }
  | .save src name =>
    -- saved[a[1]] = cell[a[0]]
    { e with saved := e.saved.put name (e.cell.get src) }
  | .jpos a to =>
    -- v = val(a[0]);  if (v is not None and v > 0) == (op == 'jpos'): i = page['at'][a[1]]
    if isPos (e.val a) = true then { e with i := to } else e
  | .jnot a to =>
    if isPos (e.val a) = false then { e with i := to } else e
  | .set dst a =>
    -- v = [val(x) for x in a[1:]];  cell[a[0]] = None if None in v else CALC[op](*v);  set=lambda a: a
    { e with cell := e.cell.put dst (e.val a) }
  | .add dst a b =>
    -- add=lambda a, b: g(a + b)
    { e with cell := e.cell.put dst (match e.val a, e.val b with | some x, some y => some (g (x + y)) | _, _ => none) }
  | .done => e

/-- `while i < len(page['rows']) and page['rows'][i][0] != 'end': op, a = page['rows'][i]; path.append(i); i += 1; ...`, at most `fuel` turns -/
def loop (page : Page) (eyes : Eyes) : Nat → Exec → Exec
  | 0, e => e
  | fuel + 1, e =>
    match page.rows[e.i]? with
    | none => e
    | some .done => e
    | some r => loop page eyes fuel (stepRow eyes r { e with path := e.path ++ [e.i], i := e.i + 1 })

/-- The loop has come to its own end (and was not cut off by `fuel`). -/
def Exec.finished (page : Page) (e : Exec) : Bool :=
  match page.rows[e.i]? with
  | none => true
  | some .done => true
  | some _ => false

/-- `run(page, cells, eyes)`: `cell = {c: cells.get(c) for c in page['opens']}, saved = {}, asked = [], i = 0, now = {}, path = []`.
Every jump of these pages goes forward, so as many turns as the page has rows are enough (`executor_finishes` in Theorem1.lean). -/
def run (page : Page) (cells : Cells) (eyes : Eyes) : Exec :=
  loop page eyes page.rows.length { cell := page.opens.map (fun c => (c, cells.get c)) }

end Crossing
