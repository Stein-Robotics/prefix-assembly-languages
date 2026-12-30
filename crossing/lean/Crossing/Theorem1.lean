import Lean.Elab.Tactic
import Crossing.Play
import Crossing.Programs
/-!
Theorem 1 of ../scripts/crossing_proof.py: a game played by crossing.pal never has a step off the kerb while the lamp is red.
The proof follows the five steps of that page's "argument for theorem 1". The statement is at the end of this file.
-/
namespace Crossing

/-! ## The game: steps 1 and 2 of the argument -/

/-- The walker stands at the kerb and an UP would take him off it. -/
def Free (s : State) : Prop := s.y = 160 ∧ s.push = 0 ∧ s.parked = false

/-- What is to be kept: he is between the far pavement and the kerb, every step off so far was on green, no fine. -/
structure Good (s : State) : Prop where
  high : 28 < s.y
  low : s.y ≤ 160
  green : ∀ e ∈ s.enters, e.phase = .walk
  fines : s.fines = 0

theorem letGo_unset {w : World} (h : w.release = 0) (s : State) : letGo w s = s := by
  simp [letGo, h]

theorem pushBack_frame (a : Button) (s : State) : (pushBack a s).frame = s.frame := by
  unfold pushBack; split
  · split <;> rfl
  · split <;> rfl

theorem pushBack_good (a : Button) {s : State} (h : Good s) : Good (pushBack a s) := by
  obtain ⟨h0, h1, h2, h3⟩ := h
  unfold pushBack; split
  · split <;> exact ⟨by simp only; omega, by simp only; omega, h2, h3⟩
  · split <;> exact ⟨h0, h1, h2, h3⟩

/-- A walker who is pushed to the kerb is parked there, so UP cannot take him off it at that frame. -/
theorem pushBack_free {s : State} (h : Free (pushBack .up s)) : Free s := by
  unfold pushBack at h
  split at h
  · split at h
    · simp [Free] at h
    · rename_i h2
      obtain ⟨a, _, c⟩ := h
      exact absurd ⟨a, c⟩ h2
  · simpa using h

/-- Step 1: a step off the kerb needs a free walker at the kerb and UP. Step 2: after UP he is not free at the kerb. -/
theorem move_up {w : World} {s : State} (h : Good s) (lamp : Free s → w.phase s.frame = .walk) :
    Good (move w .up s) ∧ ¬ Free (move w .up s) := by
  obtain ⟨h0, h1, h2, h3⟩ := h
  unfold move
  split
  · rename_i hp
    refine ⟨⟨h0, h1, h2, h3⟩, fun hf => ?_⟩
    obtain ⟨_, b, c⟩ := hf
    simp [b, c] at hp
  · rename_i hp
    have hpush : s.push = 0 := by
      cases Nat.eq_zero_or_pos s.push with
      | inl h => exact h
      | inr h => exact absurd (Or.inl (by omega)) hp
    have hpark : s.parked = false := by
      cases hq : s.parked with
      | false => rfl
      | true => exact absurd (Or.inr hq) hp
    simp only
    have key : (∀ e ∈ (stepUp w s).enters, e.phase = .walk) ∧ (stepUp w s).fines = 0 ∧ (stepUp w s).y < 160 := by
      unfold stepUp
      split
      · have hw := lamp ⟨by omega, hpush, hpark⟩
        refine ⟨?_, by simp [hw, h3], by simp only; omega⟩
        intro e he
        simp only [List.mem_append, List.mem_singleton] at he
        cases he with
        | inl he => exact h2 e he
        | inr he => rw [he]; exact hw
      · exact ⟨h2, h3, by simp only; omega⟩
    obtain ⟨k2, k3, k4⟩ := key
    unfold arrive
    split
    · exact ⟨⟨by simp, by simp, k2, k3⟩, by simp [Free]⟩
    · exact ⟨⟨by omega, by omega, k2, k3⟩, fun hf => by have := hf.1; omega⟩

theorem carHit_good {w : World} {s : State} (h : Good s) : Good (carHit w s) := by
  obtain ⟨h0, h1, h2, h3⟩ := h
  unfold carHit; split <;> exact ⟨h0, h1, h2, h3⟩

theorem carHit_not_free {w : World} {s : State} (h : ¬ Free s) : ¬ Free (carHit w s) := by
  unfold carHit; split
  · simp [Free]
  · exact h

/-- One frame of UP: if the lamp is green or the walker is not free at the kerb, nothing goes wrong, and afterwards he is not free at the kerb. -/
theorem act_up {w : World} {s : State} (hr : w.release = 0) (h : Good s) (lamp : Free s → w.phase s.frame = .walk)
    (go : s.frame < w.cap ∨ ¬ Free s) : Good (act w .up s) ∧ ¬ Free (act w .up s) := by
  unfold act
  split
  · refine ⟨h, ?_⟩
    cases go with
    | inl g => omega
    | inr g => exact g
  · have hp := pushBack_good .up h
    have hm := move_up (w := w) hp (fun f => by rw [pushBack_frame]; exact lamp (pushBack_free f))
    rw [letGo_unset hr]
    have h1 := carHit_good (w := w) hm.1
    have h2 := carHit_not_free (w := w) hm.2
    exact ⟨⟨h1.high, h1.low, h1.green, h1.fines⟩, h2⟩

/-- One frame without a button: no step off. -/
theorem act_noop {w : World} {s : State} (hr : w.release = 0) (h : Good s) : Good (act w .noop s) := by
  unfold act
  split
  · exact h
  · rw [letGo_unset hr]
    have hp := pushBack_good .noop h
    have hm : move w .noop (pushBack .noop s) = pushBack .noop s := by unfold move; split <;> rfl
    rw [hm]
    have h1 := carHit_good (w := w) hp
    exact ⟨h1.high, h1.low, h1.green, h1.fines⟩

theorem four_up {w : World} {s : State} (hr : w.release = 0) (h : Good s) (lamp : Free s → w.phase s.frame = .walk) (on : s.frame < w.cap) :
    Good (act w .up (act w .up (act w .up (act w .up s)))) ∧ ¬ Free (act w .up (act w .up (act w .up (act w .up s)))) := by
  have a := act_up hr h lamp (Or.inl on)
  have b := act_up hr a.1 (fun f => absurd f a.2) (Or.inr a.2)
  have c := act_up hr b.1 (fun f => absurd f b.2) (Or.inr b.2)
  exact act_up hr c.1 (fun f => absurd f c.2) (Or.inr c.2)

theorem four_noop {w : World} {s : State} (hr : w.release = 0) (h : Good s) :
    Good (act w .noop (act w .noop (act w .noop (act w .noop s)))) :=
  act_noop hr (act_noop hr (act_noop hr (act_noop hr h)))

/-! ## The program: steps 4 and 5 of the argument -/

/-- From these saved cells the page presses UP although it reads the lamp red: a run of UP goes on. -/
def goesOn (page : Page) (c : Cells) : Bool := button (run page c (trueEyes .go 0 160)) = .up

/-- The saved cells that `n` decisions can lead to from those in `todo`, with either lamp. -/
def spread (page : Page) : Nat → List Cells → List Cells → List Cells
  | 0, seen, _ => seen
  | n + 1, seen, todo =>
    let new := (todo.flatMap fun c => [(run page c (trueEyes .go 0 160)).saved, (run page c (trueEyes .walk 0 160)).saved]).eraseDups.filter (fun c => !seen.contains c)
    spread page n (seen ++ new) new

def reached (page : Page) : List Cells := spread page 25 [[]] [[]]

/-- For the warden and the walker at these places: every saved cell state stays in the list; a decision presses UP only if it reads green, or a run goes on,
or the walker is off the kerb (design C looks at him); after a decision without UP no run goes on; and the executor ends by itself. -/
def checked (page : Page) (list : List Cells) (wx : Nat) (y : Int) : Bool :=
  list.contains [] && !goesOn page [] &&
  list.all fun c => [Phase.go, .stopping, .walk, .clear].all fun ph =>
    let e := run page c (trueEyes ph wx y)
    list.contains e.saved && e.finished page &&
    (if button e = .up then ph = .walk || goesOn page c || y ≠ 160 else !goesOn page e.saved)

/-- What `checked` says of a page, as a proposition. -/
structure Machine (page : Page) (list : List Cells) : Prop where
  empty : [] ∈ list
  rest : goesOn page [] = false
  stays : ∀ c ∈ list, ∀ ph wx y, 28 < y → y ≤ 160 → (run page c (trueEyes ph wx y)).saved ∈ list
  ends : ∀ c ∈ list, ∀ ph wx y, 28 < y → y ≤ 160 → (run page c (trueEyes ph wx y)).finished page = true
  begins : ∀ c ∈ list, ∀ ph wx y, 28 < y → y ≤ 160 → button (run page c (trueEyes ph wx y)) = .up → ph = .walk ∨ goesOn page c = true ∨ y ≠ 160
  stops : ∀ c ∈ list, ∀ ph wx y, 28 < y → y ≤ 160 → button (run page c (trueEyes ph wx y)) ≠ .up → goesOn page (run page c (trueEyes ph wx y)).saved = false

theorem machine_of_checked {page : Page} {list : List Cells} (h : ∀ wx y, 28 < y → y ≤ 160 → checked page list wx y = true) : Machine page list := by
  have all : ∀ c ∈ list, ∀ ph wx y, 28 < y → y ≤ 160 →
      ((run page c (trueEyes ph wx y)).saved ∈ list ∧ (run page c (trueEyes ph wx y)).finished page = true) ∧
      (if button (run page c (trueEyes ph wx y)) = .up then ph = .walk || goesOn page c || y ≠ 160 else !goesOn page (run page c (trueEyes ph wx y)).saved) = true := by
    intro c hc ph wx y y1 y2
    have := h wx y y1 y2
    simp only [checked, Bool.and_eq_true, List.all_eq_true, List.contains_iff_mem] at this
    exact this.2 c hc ph (by cases ph <;> simp)
  have first := h 0 160 (by omega) (by omega)
  simp only [checked, Bool.and_eq_true, List.contains_iff_mem] at first
  refine ⟨first.1.1, by simpa using first.1.2, fun c hc ph wx y y1 y2 => (all c hc ph wx y y1 y2).1.1,
    fun c hc ph wx y y1 y2 => (all c hc ph wx y y1 y2).1.2, ?_, ?_⟩
  · intro c hc ph wx y y1 y2 hb
    have := (all c hc ph wx y y1 y2).2
    simpa [hb, or_assoc] using this
  · intro c hc ph wx y y1 y2 hb
    have := (all c hc ph wx y y1 y2).2
    simpa [hb] using this

/-- The same check with the walker's places counted out one by one, for a page that looks at him. -/
theorem checked_of_places {page : Page} {list : List Cells} (h : ∀ wx, (List.range 132).all (fun k => checked page list wx ((k : Int) + 29)) = true) :
    ∀ wx y, 28 < y → y ≤ 160 → checked page list wx y = true := by
  intro wx y y1 y2
  have := List.all_eq_true.mp (h wx) (y - 29).toNat (by simp; omega)
  have e : (((y - 29).toNat : Nat) : Int) + 29 = y := by omega
  rwa [e] at this

open Lean Elab Tactic Meta in
/-- Closes `a = b` with `Eq.refl a` and leaves the whole comparison to the kernel. Nothing is trusted: a false claim is refused when the theorem is added. -/
elab "by_kernel" : tactic => do
  let goal ← getMainGoal
  let some (_, a, _) := (← instantiateMVars (← goal.getType)).eq? | throwError "not an equation"
  goal.assign (← mkEqRefl a)

/-! ## The game and the program together: step 3 of the argument -/

/-- What holds at the start of every decision. -/
structure Inv (page : Page) (list : List Cells) (x : State × Cells) : Prop where
  good : Good x.1
  known : x.2 ∈ list
  away : goesOn page x.2 = true → ¬ Free x.1                 -- while a run of UP goes on the walker is not free at the kerb

theorem inv_decision {page : Page} {list : List Cells} (m : Machine page list) {w : World} (hr : w.release = 0) {x : State × Cells}
    (h : Inv page list x) : Inv page list (decision page w x) := by
  unfold decision
  split
  · exact h
  · rename_i hc
    simp only
    generalize hph : w.phase x.1.frame = ph
    have hs := m.stays x.2 h.known ph (w.wx x.1.frame) x.1.y h.good.high h.good.low
    have hb := m.begins x.2 h.known ph (w.wx x.1.frame) x.1.y h.good.high h.good.low
    have he := m.stops x.2 h.known ph (w.wx x.1.frame) x.1.y h.good.high h.good.low
    generalize run page x.2 (trueEyes ph (w.wx x.1.frame) x.1.y) = e at hs hb he
    by_cases hu : button e = .up
    · rw [hu]
      have lamp : Free x.1 → w.phase x.1.frame = .walk := fun f => by
        cases hb hu with
        | inl g => rw [hph]; exact g
        | inr g => cases g with
          | inl g => exact absurd f (h.away g)
          | inr g => exact absurd f.1 g
      have r := four_up hr h.good lamp (by omega)
      exact ⟨r.1, hs, fun _ => r.2⟩
    · have hn : button e = .noop := by
        unfold button at hu ⊢
        split
        · rename_i q; simp [q] at hu
        · rfl
      rw [hn]
      exact ⟨four_noop hr h.good, hs, fun g => by rw [he hu] at g; exact absurd g (by simp)⟩

theorem inv_decisions {page : Page} {list : List Cells} (m : Machine page list) {w : World} (hr : w.release = 0) (n : Nat) :
    Inv page list (decisions page w n) := by
  induction n with
  | zero => exact ⟨⟨by simp [decisions, start], by simp [decisions, start], by simp [decisions, start], rfl⟩, m.empty, fun g => by simp [decisions, m.rest] at g⟩
  | succ n ih => exact inv_decision m hr ih

theorem safe {page : Page} {list : List Cells} (m : Machine page list) {w : World} (hr : w.release = 0) :
    (∀ e ∈ (game page w).enters, e.phase = .walk) ∧ (game page w).fines = 0 :=
  have h := (inv_decisions m hr w.cap).good
  ⟨h.green, h.fines⟩

/-! ## Two checks on the description itself: a game is played to its end, and `run` is never cut short -/

theorem act_frame (w : World) (a : Button) (s : State) : (act w a s).frame = if s.frame ≥ w.cap then s.frame else s.frame + 1 := by
  have h1 : ∀ s, (letGo w s).frame = s.frame := fun s => by unfold letGo; split <;> rfl
  have h2 : ∀ s, (stepUp w s).frame = s.frame := fun s => by unfold stepUp; split <;> rfl
  have h3 : ∀ s, (arrive s).frame = s.frame := fun s => by unfold arrive; split <;> rfl
  have h4 : ∀ s, (move w a s).frame = s.frame := fun s => by
    unfold move; split
    · rfl
    · cases a <;> simp [h2, h3]
  have h5 : ∀ s, (carHit w s).frame = s.frame := fun s => by unfold carHit; split <;> rfl
  unfold act; split
  · rfl
  · simp [h1, h4, h5, pushBack_frame]

/-- After `game`'s decisions the game is over: its frame count is its length. -/
theorem game_is_over (page : Page) (w : World) : (game page w).frame = w.cap := by
  have : ∀ n, (decisions page w n).1.frame ≤ w.cap ∧ (n ≤ (decisions page w n).1.frame ∨ (decisions page w n).1.frame = w.cap) := by
    intro n
    induction n with
    | zero => simp [decisions, start]
    | succ n ih =>
      simp only [decisions, decision]
      split
      · omega
      · simp only [act_frame]
        repeat' split
        all_goals omega
  have := this w.cap
  unfold game
  omega

/-! ## The programs -/

theorem machine_E : Machine crossingE (reached crossingE) := machine_of_checked (fun _ _ _ _ => by by_kernel)

/-- In every decision of every game the executor ends by itself. -/
theorem executor_finishes (w : World) (hr : w.release = 0) (n : Nat) (ph : Phase) (wx : Nat) (y : Int) (y1 : 28 < y) (y2 : y ≤ 160) :
    (run crossingE (decisions crossingE w n).2 (trueEyes ph wx y)).finished crossingE = true :=
  machine_E.ends _ (inv_decisions machine_E hr n).known ph wx y y1 y2

/-- The same for the decisions that are really made: with the phase, the warden and the walker of the game itself. -/
theorem actual_finishes (w : World) (hr : w.release = 0) (n : Nat) :
    (run crossingE (decisions crossingE w n).2
      (trueEyes (w.phase (decisions crossingE w n).1.frame) (w.wx (decisions crossingE w n).1.frame) (decisions crossingE w n).1.y)).finished crossingE = true :=
  machine_E.ends _ (inv_decisions machine_E hr n).known _ _ _ (inv_decisions machine_E hr n).good.high (inv_decisions machine_E hr n).good.low

/-- **Theorem 1.** For every starting place `4 * t0` of the signal that the game can have, every length `cap` in frames,
whatever the cars do (`hits`: at which frames one touches the walker) and wherever the warden is (`wx`), with `release` unset:
in the game played by crossing.pal every step off the kerb is made while the lamp is green, and there is no fine. -/
theorem never_off_the_kerb_on_red (t0 : Fin 25) (cap : Nat) (hits : Nat → Bool) (wx : Nat → Nat) :
    let s := game crossingE { t0 := 4 * t0, cap := cap, release := 0, hits := hits, wx := wx }
    (∀ e ∈ s.enters, e.phase = .walk) ∧ s.fines = 0 :=
  safe machine_E rfl

theorem never_off_the_kerb_on_red_A (t0 : Fin 25) (cap : Nat) (hits : Nat → Bool) (wx : Nat → Nat) :
    let s := game designA { t0 := 4 * t0, cap := cap, release := 0, hits := hits, wx := wx }
    (∀ e ∈ s.enters, e.phase = .walk) ∧ s.fines = 0 :=
  safe (machine_of_checked (list := reached designA) (fun _ _ _ _ => by by_kernel)) rfl

theorem never_off_the_kerb_on_red_B (t0 : Fin 25) (cap : Nat) (hits : Nat → Bool) (wx : Nat → Nat) :
    let s := game designB { t0 := 4 * t0, cap := cap, release := 0, hits := hits, wx := wx }
    (∀ e ∈ s.enters, e.phase = .walk) ∧ s.fines = 0 :=
  safe (machine_of_checked (list := reached designB) (fun _ _ _ _ => by by_kernel)) rfl

/-- Design C looks at the walker as well, and walks on when it reads him off the kerb. -/
theorem never_off_the_kerb_on_red_C (t0 : Fin 25) (cap : Nat) (hits : Nat → Bool) (wx : Nat → Nat) :
    let s := game designC { t0 := 4 * t0, cap := cap, release := 0, hits := hits, wx := wx }
    (∀ e ∈ s.enters, e.phase = .walk) ∧ s.fines = 0 :=
  safe (machine_of_checked (list := reached designC) (checked_of_places (fun _ => by by_kernel))) rfl

theorem never_off_the_kerb_on_red_D (t0 : Fin 25) (cap : Nat) (hits : Nat → Bool) (wx : Nat → Nat) :
    let s := game designD { t0 := 4 * t0, cap := cap, release := 0, hits := hits, wx := wx }
    (∀ e ∈ s.enters, e.phase = .walk) ∧ s.fines = 0 :=
  safe (machine_of_checked (list := reached designD) (fun _ _ _ _ => by by_kernel)) rfl

end Crossing
