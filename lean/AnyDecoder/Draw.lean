/- Theorem 6: the list of the proof as a source of runs.  Draw a pair (path, faults on it) from the list with its own probability, draw the other faults from the
noise, and keep the run only if this pair is the one that a fixed rule gives to it.  Then the kept runs have the law of the noise, given that some wrong answer
passes the check, and a draw is kept with the probability of such a run over the sum of the list.  So the errors of every decoder behind the check, at any error rate,
can be read off a few of them. -/
import AnyDecoder.Probability

open Finset
open scoped symmDiff

namespace AnyDecoder

section Draw

variable {E A B : Type*} [DecidableEq E] [AddCommGroup A] [AddCommGroup B] [Fintype E]

/-- the probability that the faults on `x.1` are exactly `x.2` -/
noncomputable def exactly (μ : Finset E → ℝ) (x : Finset E × Finset E) : ℝ := ∑ F with F ∩ x.1 = x.2, μ F

theorem exactly_nonneg {μ : Finset E → ℝ} (hμ : ∀ F, 0 ≤ μ F) (x : Finset E × Finset E) : 0 ≤ exactly μ x := sum_nonneg fun F _ => hμ F

theorem le_exactly {μ : Finset E → ℝ} (hμ : ∀ F, 0 ≤ μ F) {x : Finset E × Finset E} {F : Finset E} (h : F ∩ x.1 = x.2) : μ F ≤ exactly μ x :=
  single_le_sum (f := μ) (fun G _ => hμ G) (mem_filter.mpr ⟨mem_univ F, h⟩)

open Classical in
/-- the probability that one draw gives the run `F` and that it is kept: the pair `x` of the list `I` with probability `exactly μ x / ∑ exactly`, then the run `F` with
probability `μ F / exactly μ x` if its faults on `x.1` are `x.2`, and it is kept if it is `bad` and if `x` is the pair that the rule `path` gives to it -/
noncomputable def keptLaw (μ : Finset E → ℝ) (I : Finset (Finset E × Finset E)) (bad : Finset E → Prop) (path : Finset E → Finset E × Finset E) (F : Finset E) : ℝ :=
  ∑ x ∈ I, exactly μ x / (∑ y ∈ I, exactly μ y) * ((if F ∩ x.1 = x.2 then μ F / exactly μ x else 0) * if bad F ∧ path F = x then 1 else 0)

open Classical in
/-- **Exact draws.**  If the rule gives to every bad run a pair of the list that belongs to it, then a draw gives the run `F` and is kept with probability
`μ F / ∑ exactly` if `F` is bad, and never otherwise.  Every bad run comes with its own probability, whatever the list contains besides. -/
theorem exact_draw {μ : Finset E → ℝ} (hμ : ∀ F, 0 ≤ μ F) (I : Finset (Finset E × Finset E)) (bad : Finset E → Prop) (path : Finset E → Finset E × Finset E)
    (hpath : ∀ F, bad F → path F ∈ I ∧ F ∩ (path F).1 = (path F).2) (F : Finset E) :
    keptLaw μ I bad path F = if bad F then μ F / ∑ y ∈ I, exactly μ y else 0 := by
  unfold keptLaw
  by_cases hF : bad F
  · obtain ⟨h1, h2⟩ := hpath F hF
    rw [ite_eq_left hF, sum_eq_single (path F)]
    · rw [ite_eq_left h2, ite_eq_left ⟨hF, rfl⟩, mul_one]
      by_cases h0 : exactly μ (path F) = 0
      · have h3 : μ F = 0 := le_antisymm (h0 ▸ le_exactly hμ h2) (hμ F)
        rw [h0, h3]
        simp
      · field_simp
    · intro x _ hx
      rw [ite_eq_right (fun h : bad F ∧ path F = x => hx h.2.symm)]
      simp
    · intro h
      exact absurd h1 h
  · rw [ite_eq_right hF]
    apply sum_eq_zero
    intro x _
    rw [ite_eq_right (fun h : bad F ∧ path F = x => hF h.1)]
    simp

open Classical in
/-- **The share of the draws that is kept** is the probability of a bad run over the sum of the list: the looser the bound, the fewer. -/
theorem kept_share {μ : Finset E → ℝ} (hμ : ∀ F, 0 ≤ μ F) (I : Finset (Finset E × Finset E)) (bad : Finset E → Prop) (path : Finset E → Finset E × Finset E)
    (hpath : ∀ F, bad F → path F ∈ I ∧ F ∩ (path F).1 = (path F).2) :
    ∑ F, keptLaw μ I bad path F = (∑ F with bad F, μ F) / ∑ y ∈ I, exactly μ y := by
  rw [sum_congr rfl fun F _ => exact_draw hμ I bad path hpath F, ← sum_filter, sum_div]

open Classical in
/-- **Every event among the bad runs** has the probability of the list times the share of the draws that are kept and show it. -/
theorem event_of_draws {μ : Finset E → ℝ} (hμ : ∀ F, 0 ≤ μ F) (I : Finset (Finset E × Finset E)) (bad : Finset E → Prop) (path : Finset E → Finset E × Finset E)
    (hpath : ∀ F, bad F → path F ∈ I ∧ F ∩ (path F).1 = (path F).2) (wrong : Finset E → Prop) (hw : ∀ F, wrong F → bad F) :
    ∑ F with wrong F, μ F = (∑ y ∈ I, exactly μ y) * ∑ F with wrong F, keptLaw μ I bad path F := by
  have h0 : ∀ y ∈ I, 0 ≤ exactly μ y := fun y _ => exactly_nonneg hμ y
  rw [mul_sum]
  apply sum_congr rfl
  intro F hF
  have hb := hw F (mem_filter.mp hF).2
  rw [exact_draw hμ I bad path hpath F, ite_eq_left hb]
  by_cases hS : ∑ y ∈ I, exactly μ y = 0
  · obtain ⟨h1, h2⟩ := hpath F hb
    have h3 : exactly μ (path F) = 0 := (sum_eq_zero_iff_of_nonneg h0).mp hS _ h1
    have h4 : μ F = 0 := le_antisymm (h3 ▸ le_exactly hμ h2) (hμ F)
    rw [hS, h4]
    simp
  · field_simp

/-! ### The check -/

/-- some wrong answer passes the check with the weights `w` and the margin `g`: these are the runs in which a decoder behind the check can err -/
def WrongPasses (C : Code E A B) (w : E → ℝ) (g : ℝ) (F : Finset E) : Prop := ∃ R, PassesMargin C w g F R ∧ C.obs R ≠ C.obs F

open Classical in
/-- the list of Theorem 4: the minimal logical sets with their cheap sets of faults -/
noncomputable def cheapPairs (C : Code E A B) (w : E → ℝ) (g : ℝ) : Finset (Finset E × Finset E) :=
  univ.filter fun x => C.Minimal x.1 ∧ x.2 ⊆ x.1 ∧ wt w x.1 ≤ 2 * wt w x.2 + g

/-- every run in which a wrong answer passes has a pair on the list -/
theorem pair_of_wrong (C : Code E A B) (w : E → ℝ) (g : ℝ) {F : Finset E} (h : WrongPasses C w g F) :
    ∃ x, x ∈ cheapPairs C w g ∧ F ∩ x.1 = x.2 := by
  obtain ⟨R, hR, ho⟩ := h
  obtain ⟨P, hP, hc⟩ := heavy_of_margin C w hR.1 ho hR.2
  exact ⟨(P, F ∩ P), by simp [cheapPairs, hP, hc], rfl⟩

open Classical in
/-- **A test for every decoder.**  There is a rule for which the kept runs have the law of the noise, given that a wrong answer passes; and whatever a decoder behind the
check does, its error is the sum of the list times the share of the draws that are kept and in which it is wrong. -/
theorem decoder_error_of_draws (C : Code E A B) (w : E → ℝ) (g : ℝ) {μ : Finset E → ℝ} (hμ : ∀ F, 0 ≤ μ F) :
    ∃ path : Finset E → Finset E × Finset E,
      (∀ F, keptLaw μ (cheapPairs C w g) (WrongPasses C w g) path F = if WrongPasses C w g F then μ F / ∑ y ∈ cheapPairs C w g, exactly μ y else 0) ∧
      ∀ out : Finset E → Finset E, (∀ F, PassesMargin C w g F (out F)) →
        ∑ F with C.obs (out F) ≠ C.obs F, μ F =
          (∑ y ∈ cheapPairs C w g, exactly μ y) * ∑ F with C.obs (out F) ≠ C.obs F, keptLaw μ (cheapPairs C w g) (WrongPasses C w g) path F := by
  let path : Finset E → Finset E × Finset E := fun F => if h : WrongPasses C w g F then (pair_of_wrong C w g h).choose else (∅, ∅)
  have hpath : ∀ F, WrongPasses C w g F → path F ∈ cheapPairs C w g ∧ F ∩ (path F).1 = (path F).2 := by
    intro F hF
    have h := (pair_of_wrong C w g hF).choose_spec
    simp only [path, dite_eq_left hF]
    exact h
  refine ⟨path, exact_draw hμ _ _ path hpath, fun out hout => ?_⟩
  have h := event_of_draws hμ _ _ path hpath (fun F => C.obs (out F) ≠ C.obs F) fun F hF => ⟨out F, hout F, hF⟩
  convert h

end Draw

end AnyDecoder
