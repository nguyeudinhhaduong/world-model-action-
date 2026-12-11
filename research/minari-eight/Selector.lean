import Lean

namespace EpisodeSelector

/-- One matched pair, scored in the same fixed-point units. -/
structure Episode where
  useActor : Bool
  actor : Int
  flow : Int

def total (f : Episode → Int) (xs : List Episode) : Int :=
  match xs with
  | [] => 0
  | e :: rest => f e + total f rest

def selected (e : Episode) := if e.useActor then e.actor else e.flow
def onActor (e : Episode) := if e.useActor then e.actor - e.flow else 0
def onFlow (e : Episode) := if e.useActor then 0 else e.actor - e.flow

theorem decomposition (xs : List Episode) :
    total selected xs - total Episode.flow xs = total onActor xs ∧
    total selected xs - total Episode.actor xs = -(total onFlow xs) := by
  induction xs with
  | nil => simp [total]
  | cons e xs ih =>
    rcases ih with ⟨h₁, h₂⟩
    cases h : e.useActor <;>
      simp [total, selected, onActor, onFlow, h] <;> omega

theorem beats_both_iff (xs : List Episode) :
    (total selected xs > total Episode.flow xs ∧ total selected xs > total Episode.actor xs) ↔
    (total onActor xs > 0 ∧ total onFlow xs < 0) := by
  rcases decomposition xs with ⟨h₁, h₂⟩
  omega

/-- If actor and flow are conditional expected scores in a common unit, even a
gate chosen from independent calibration data is bounded by the per-state oracle. -/
theorem gate_le_oracle (xs : List Episode) :
    total selected xs ≤ total (fun e => max e.actor e.flow) xs := by
  induction xs with
  | nil => simp [total]
  | cons e xs ih =>
    have ha := Int.le_max_left e.actor e.flow
    have hf := Int.le_max_right e.actor e.flow
    cases h : e.useActor <;> simp [total, selected, h] <;> omega

/-- For a uniform lottery over n choices, k choose Actor independently of
the episode. The expected score multiplied by n cannot exceed n times the
better endpoint. a and f are integer endpoint values in a common unit. -/
theorem lottery_bound (a f : Int) (k m : Nat) :
    (k : Int) * a + (m : Int) * f ≤ ((k : Int) + (m : Int)) * max a f := by
  have hk : (0 : Int) ≤ (k : Int) := by omega
  have hm : (0 : Int) ≤ (m : Int) := by omega
  have ha := Int.mul_le_mul_of_nonneg_left (Int.le_max_left a f) hk
  have hf := Int.mul_le_mul_of_nonneg_left (Int.le_max_right a f) hm
  rw [Int.add_mul]
  omega

#print axioms decomposition
#print axioms beats_both_iff
#print axioms gate_le_oracle
#print axioms lottery_bound

end EpisodeSelector
