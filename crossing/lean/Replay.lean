import Crossing.Programs
import Crossing.Play
/-!
The replay test: reads what the Python game and executor did (tools/games.py, on standard input) and does the same with the Lean description.
Lean goes on from its own state, never from Python's, and compares after every frame. Lines:
  G x g(x)                                                       one number through the book
  X program cells lamp warden walker | slot saved path asked     one run of a page on these readings (`-` is a missing answer)
  N name program release t0 cap                                  a game starts; program `buttons`: the buttons are given
  F hit wx button phase | y push parked parkAt crossings fines   one frame: what goes in, and the state after it
  D saved lamp warden walker                                     the cells saved in the decision whose frames follow, and its three true readings
  E enters                                                       the game is over; every step off as frame:phase:seen
-/
open Crossing
deriving instance Inhabited for Cell, Button, Page

def phaseName : Phase → String | .go => "go" | .stopping => "stopping" | .walk => "walk" | .clear => "clear"
def buttonName : Button → String | .noop => "0" | .up => "2" | .down => "5"
def cellName (c : Cell) : String := ((toString (repr c)).splitOn ".").getLast!
def showVal : Option Int → String | none => "-" | some v => toString v
def join (sep : String) (l : List String) : String := if l.isEmpty then "." else sep.intercalate l
def showCells (c : Cells) : String := join "," (c.map fun x => s!"{cellName x.1}={showVal x.2}")
def allCells : List Cell := [.c1, .c2, .was, .permit, .slot, .g, .j, .r1, .r2, .s1, .s2, .w1, .y1]
def readVal (s : String) : Option Int := if s == "-" then none else some s.toInt!
def readCells (s : String) : Cells := if s == "." then [] else (s.splitOn ",").map fun x =>
  match x.splitOn "=" with | [k, v] => ((allCells.find? (cellName · == k)).get!, readVal v) | _ => panic! s!"cells {s}"
def readPair (s : String) : Reading := match s.splitOn ":" with | [a, b] => some (a.toInt!, b.toInt!) | _ => none
def wordName : Word → String | .small => "small" | .tiny => "tiny" | .blue => "blue" | .yellow => "yellow"
def showExec (e : Exec) : String :=
  let asked := e.asked.map fun (w, b) => "_".intercalate (w.map wordName) ++ ":" ++ ":".intercalate (b.map showVal)
  s!"{showVal (e.cell.get .slot)} {showCells e.saved} {join "," (e.path.map toString)} {join "," asked}"
def showState (s : State) : String := s!"{s.y} {s.push} {if s.parked then 1 else 0} {s.parkAt} {s.crossings} {s.fines}"
def page (n : String) : Page := ((programs.find? (·.1 == n)).get!).2

/-- A game being read: its lines are kept until `E`, then played. -/
structure Pending where
  name : String := ""
  prog : String := ""
  release : Nat := 0
  t0 : Nat := 0
  cap : Nat := 0
  frames : Array (Bool × Nat × Button × String × String) := #[]
  saved : Array String := #[]

structure Count where
  games : Nat := 0
  frames : Nat := 0
  decisions : Nat := 0
  bad : Nat := 0

/-- Plays one game; the first difference, if any. -/
def replay (p : Pending) (enters : String) : Option String := Id.run do
  let w : World := { t0 := p.t0, cap := p.cap, release := p.release, hits := fun f => (p.frames[f]!).1, wx := fun f => (p.frames[f]!).2.1 }
  if p.frames.size ≠ p.cap then return some s!"{p.name}: {p.frames.size} frames for a game of {p.cap}"
  let mut s := start
  let mut cells : Cells := []
  let mut b : Button := .noop
  let mut due := start                                                     -- where `decision` says the game is after its 4 frames
  for f in [0:p.cap] do
    let (_, _, given, phase, want) := p.frames[f]!
    if p.prog == "buttons" then b := given
    else if f % 4 == 0 then
      if due ≠ s then return some s!"{p.name} frame {f}: `decision` and four frames of `act` differ"
      b := button (run (page p.prog) cells (trueEyes (w.phase s.frame) (w.wx s.frame) s.y))
      let next := decision (page p.prog) w (s, cells)
      due := next.1
      cells := next.2
      let saw := (p.saved[f / 4]?).getD "missing"
      let read (word : Word) := match trueEyes (w.phase s.frame) (w.wx s.frame) s.y [word] [] with | some (a, d) => s!"{a}:{d}" | none => "-"
      let own := s!"{showCells cells} {read .small} {read .blue} {read .yellow}"
      if own ≠ saw then return some s!"{p.name} frame {f}: saved and read {own}, Python {saw}"
    if b ≠ given then return some s!"{p.name} frame {f}: button {buttonName b}, Python {buttonName given}"
    if phaseName (w.phase s.frame) ≠ phase then return some s!"{p.name} frame {f}: phase {phaseName (w.phase s.frame)}, Python {phase}"
    s := act w b s
    if showState s ≠ want then return some s!"{p.name} frame {f}: {showState s}, Python {want}"
  if act w .up s ≠ s then return some s!"{p.name}: a finished game went on"
  let got := join "," (s.enters.map fun e => s!"{e.frame}:{phaseName e.phase}:{if e.seen then 1 else 0}")
  if got ≠ enters then return some s!"{p.name}: steps off {got}, Python {enters}"
  if p.prog ≠ "buttons" && game (page p.prog) w ≠ s then return some s!"{p.name}: `game` ends elsewhere"
  return none

def buttonOf (s : String) : Button := if s == "2" then .up else if s == "5" then .down else .noop

partial def go (h : IO.FS.Stream) (p : Pending) (c : Count) (numbers runs badNumbers badRuns : Nat) : IO UInt32 := do
  let line ← h.getLine
  if line.isEmpty then
    IO.println s!"numbers {numbers}, not the same {badNumbers}"
    IO.println s!"runs of a page {runs}, not the same {badRuns}"
    IO.println s!"games {c.games}, decisions {c.decisions}, frames {c.frames}, games not the same {c.bad}"
    let ok := badNumbers + badRuns + c.bad == 0 && numbers > 0 && runs > 0 && c.games > 0
    IO.println (if ok then "REPLAY AGREES" else "REPLAY DIFFERS")
    return if ok then 0 else 1
  let words : List String := ((line.splitOn "\n").headD "").splitOn " "
  match words with
  | ["G", x, y] =>
    let bad := g x.toInt! ≠ y.toInt!
    if bad && badNumbers < 3 then IO.println s!"DIFFERS g({x}) = {g x.toInt!}, Python {y}"
    go h p c (numbers + 1) runs (if bad then badNumbers + 1 else badNumbers) badRuns
  | "X" :: prog :: cells :: lamp :: warden :: walker :: "|" :: want =>
    let eyes : Eyes := fun words _ => if .blue ∈ words then readPair warden else if .yellow ∈ words then readPair walker else readPair lamp
    let e := run (page prog) (readCells cells) eyes
    let got := showExec e
    let bad := got ≠ " ".intercalate want || !e.finished (page prog)
    if bad && badRuns < 3 then IO.println s!"DIFFERS {line}  Lean {got}"
    go h p c numbers (runs + 1) badNumbers (if bad then badRuns + 1 else badRuns)
  | ["N", name, prog, release, t0, cap] =>
    go h { name, prog, release := release.toNat!, t0 := t0.toNat!, cap := cap.toNat! } c numbers runs badNumbers badRuns
  | "F" :: hit :: wx :: b :: phase :: "|" :: want =>
    go h { p with frames := p.frames.push (hit == "1", wx.toNat!, buttonOf b, phase, " ".intercalate want) } c numbers runs badNumbers badRuns
  | "D" :: saved => go h { p with saved := p.saved.push (" ".intercalate saved) } c numbers runs badNumbers badRuns
  | ["E", enters] =>
    let r := replay p enters
    if let some m := r then if c.bad < 5 then IO.println s!"DIFFERS {m}"
    go h {} { games := c.games + 1, frames := c.frames + p.frames.size, decisions := c.decisions + p.saved.size, bad := if r.isSome then c.bad + 1 else c.bad } numbers runs badNumbers badRuns
  | _ => IO.println s!"BAD LINE {line}"; return 2

def main : IO UInt32 := do go (← IO.getStdin) {} {} 0 0 0 0
