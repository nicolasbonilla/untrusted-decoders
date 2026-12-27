/- Tests with weights, and the margin from labels, in any code. -/
import AnyDecoder.Sets

open Finset
open scoped symmDiff

namespace AnyDecoder

variable {E A B : Type*} [DecidableEq E] [AddCommGroup A] [AddCommGroup B]

/-! ### 7. Tests with weights bound every explanation from below -/

/-- **Weak duality, any code.**  Test `i` has the weight `z i ≥ 0`; `t i e` says whether mechanism `e` flips it.  If the tests that `e` flips have a
total weight of at most `w e`, a set `Q` of mechanisms that flips every test (an odd number of times) weighs at least `∑ z i`. -/
theorem tests_bound {ι : Type*} [Fintype ι] (t : ι → E → ZMod 2) (z : ι → ℝ) (hz : ∀ i, 0 ≤ z i) (w : E → ℝ)
    (hw : ∀ e, ∑ i with t i e ≠ 0, z i ≤ w e) {Q : Finset E} (hQ : ∀ i, ∑ e ∈ Q, t i e ≠ 0) : ∑ i, z i ≤ wt w Q := by
  have h1 : ∀ i, ∃ e ∈ Q, t i e ≠ 0 := by
    intro i
    by_contra hcon
    push Not at hcon
    exact hQ i (sum_eq_zero hcon)
  have h2 : ∀ i, z i ≤ ∑ e ∈ Q, if t i e ≠ 0 then z i else 0 := by
    intro i
    obtain ⟨e, he, hne⟩ := h1 i
    calc z i = if t i e ≠ 0 then z i else 0 := by simp [hne]
      _ ≤ ∑ e ∈ Q, if t i e ≠ 0 then z i else 0 := by
          apply single_le_sum (f := fun e => if t i e ≠ 0 then z i else 0) _ he
          intro e _
          split_ifs
          · exact hz i
          · exact le_refl _
  calc ∑ i, z i ≤ ∑ i, ∑ e ∈ Q, if t i e ≠ 0 then z i else 0 := sum_le_sum fun i _ => h2 i
    _ = ∑ e ∈ Q, ∑ i, if t i e ≠ 0 then z i else 0 := sum_comm
    _ = ∑ e ∈ Q, ∑ i with t i e ≠ 0, z i := by simp only [sum_filter]
    _ ≤ wt w Q := sum_le_sum fun e _ => hw e

/-- A test is a set of detectors, with or without the observable: an additive function of the events and of the answer. -/
structure Test (C : Code E A B) where
  onA : A →+ ZMod 2
  onB : B →+ ZMod 2

namespace Test

variable {C : Code E A B}

/-- does mechanism `e` flip the test? -/
def flips (T : Test C) (e : E) : ZMod 2 := T.onA (C.H e) + T.onB (C.L e)

theorem sum_flips (T : Test C) (Q : Finset E) : ∑ e ∈ Q, T.flips e = T.onA (C.syn Q) + T.onB (C.obs Q) := by
  unfold flips Code.syn Code.obs
  rw [sum_add_distrib, map_sum, map_sum]

end Test

/-- **The margin from labels, any code.**  `R` is shown together with tests that every explanation of the events with another answer flips.  If `R`
weighs at most `g` more than the tests, it passes the margin test; so the bounds of part 6 hold, whoever wrote the tests. -/
theorem margin_of_tests {ι : Type*} [Fintype ι] (C : Code E A B) (w : E → ℝ) {R : Finset E} {g : ℝ} (T : ι → Test C) (z : ι → ℝ)
    (hz : ∀ i, 0 ≤ z i) (hw : ∀ e, ∑ i with (T i).flips e ≠ 0, z i ≤ w e)
    (hflip : ∀ i b, b ≠ C.obs R → (T i).onA (C.syn R) + (T i).onB b ≠ 0) (hg : wt w R ≤ ∑ i, z i + g) :
    ∀ Q, C.syn Q = C.syn R → C.obs Q ≠ C.obs R → wt w R ≤ wt w Q + g := by
  intro Q hs ho
  have h := tests_bound (fun i e => (T i).flips e) z hz w hw (Q := Q) (by
    intro i
    rw [Test.sum_flips, hs]
    exact hflip i _ ho)
  linarith

end AnyDecoder
