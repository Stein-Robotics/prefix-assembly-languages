import Crossing.Theorem1
/-!
The statement can fail, and it is not empty. Each of these is one game, worked out by Lean's kernel.
-/
namespace Crossing

def noCars : Nat → Bool := fun _ => false

/-- The claim is not empty: with crossing.pal the walker does step off, on green, and arrives. -/
theorem it_does_cross : ∃ (t0 : Fin 25) (cap : Nat) (hits : Nat → Bool) (wx : Nat → Nat),
    let s := game crossingE { t0 := 4 * t0, cap := cap, release := 0, hits := hits, wx := wx }
    s.crossings = 1 ∧ s.enters.map (·.phase) = [.walk] :=
  ⟨0, 300, noCars, fun _ => 72, by decide +kernel⟩

/-- With the permit on, the same statement is false: at the game's first frame, the warden at his hut, he steps off on red. -/
theorem permit_steps_off_on_red : ∃ (t0 : Fin 25) (cap : Nat) (hits : Nat → Bool) (wx : Nat → Nat),
    let s := game crossingPermit { t0 := 4 * t0, cap := cap, release := 0, hits := hits, wx := wx }
    ∃ e ∈ s.enters, e.phase ≠ .walk :=
  ⟨0, 4, noCars, fun _ => 130, by decide +kernel⟩

/-- In a game with `release = 4` the same statement is false for crossing.pal itself: he steps off on red and is fined. -/
theorem release4_steps_off_on_red : ∃ (t0 : Fin 25) (cap : Nat) (hits : Nat → Bool) (wx : Nat → Nat),
    let s := game crossingE { t0 := 4 * t0, cap := cap, release := 4, hits := hits, wx := wx }
    (∃ e ∈ s.enters, e.phase ≠ .walk) ∧ s.fines ≥ 1 :=
  ⟨0, 300, noCars, fun _ => 72, by decide +kernel⟩

end Crossing
