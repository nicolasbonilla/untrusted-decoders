/- An explicit bound on the probability of a wrong answer, for every decoder. -/
import AnyDecoder.Sets
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real

open Finset
open scoped symmDiff

namespace AnyDecoder

variable {E A B : Type*} [DecidableEq E] [AddCommGroup A] [AddCommGroup B]

/-! ### 6. Whatever the decoder: an explicit bound on the probability of a wrong answer -/

section Probability

/-- the odds that `e` puts on the scales: `exp (w e / 2)` if it is a fault, `exp (- w e / 2)` if not -/
noncomputable def tilt (w : E → ℝ) (P F : Finset E) : ℝ := ∏ e ∈ P, Real.exp (if e ∈ F then w e / 2 else -(w e / 2))

theorem sum_biUnion_le_sum {ι κ : Type*} [DecidableEq κ] {s : Finset ι} {t : ι → Finset κ} (μ : κ → ℝ) (hμ : ∀ F, 0 ≤ μ F) :
    ∑ F ∈ s.biUnion t, μ F ≤ ∑ P ∈ s, ∑ F ∈ t P, μ F := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    rw [biUnion_insert, sum_insert ha]
    have h := sum_union_inter (s₁ := t a) (s₂ := s.biUnion t) (f := μ)
    have h2 : 0 ≤ ∑ F ∈ t a ∩ s.biUnion t, μ F := sum_nonneg fun F _ => hμ F
    linarith

theorem tilt_pos (w : E → ℝ) (P F : Finset E) : 0 < tilt w P F := prod_pos fun _ _ => Real.exp_pos _

theorem tilt_ge (w : E → ℝ) {P F : Finset E} {g : ℝ} (h : wt w P ≤ 2 * wt w (F ∩ P) + g) : 1 ≤ Real.exp (g / 2) * tilt w P F := by
  unfold tilt
  rw [← Real.exp_sum, ← Real.exp_add]
  apply Real.one_le_exp
  have h1 : ∑ e ∈ P, (if e ∈ F then w e / 2 else -(w e / 2)) = wt w (F ∩ P) - wt w P / 2 := by
    have h2 : ∀ e ∈ P, (if e ∈ F then w e / 2 else -(w e / 2)) = (if e ∈ F then w e else 0) - w e / 2 := by
      intro e _
      split_ifs <;> ring
    rw [sum_congr rfl h2, sum_sub_distrib, ← sum_filter, ← sum_div, filter_mem_eq_inter, inter_comm]
    rfl
  rw [h1]
  linarith

variable [Fintype E]

/-- **The union bound.**  `μ F` is the probability that `F` is the set of faults; `bad F` implies that the faults carry at least half of
`w(P) - g` on some set `P` of the family. -/
theorem union_bound (μ : Finset E → ℝ) (hμ : ∀ F, 0 ≤ μ F) (w : E → ℝ) (g : ℝ) (fam : Finset (Finset E)) (bad : Finset E → Prop)
    [DecidablePred bad] (hbad : ∀ F, bad F → ∃ P ∈ fam, wt w P ≤ 2 * wt w (F ∩ P) + g) :
    ∑ F with bad F, μ F ≤ Real.exp (g / 2) * ∑ P ∈ fam, ∑ F, μ F * tilt w P F := by
  have h1 : ∀ F, bad F → μ F ≤ ∑ P ∈ fam, μ F * (Real.exp (g / 2) * tilt w P F) := by
    intro F hF
    obtain ⟨P, hP, h⟩ := hbad F hF
    have h2 := tilt_ge w h
    calc μ F ≤ μ F * (Real.exp (g / 2) * tilt w P F) := le_mul_of_one_le_right (hμ F) h2
      _ ≤ ∑ P ∈ fam, μ F * (Real.exp (g / 2) * tilt w P F) :=
          single_le_sum (f := fun P => μ F * (Real.exp (g / 2) * tilt w P F))
            (fun Q _ => mul_nonneg (hμ F) (mul_nonneg (Real.exp_pos _).le (tilt_pos w Q F).le)) hP
  calc ∑ F with bad F, μ F ≤ ∑ F with bad F, ∑ P ∈ fam, μ F * (Real.exp (g / 2) * tilt w P F) :=
        sum_le_sum fun F hF => h1 F (mem_filter.mp hF).2
    _ ≤ ∑ F, ∑ P ∈ fam, μ F * (Real.exp (g / 2) * tilt w P F) := by
        apply sum_le_sum_of_subset_of_nonneg (filter_subset _ _)
        intro F _ _
        exact sum_nonneg fun Q _ => mul_nonneg (hμ F) (mul_nonneg (Real.exp_pos _).le (tilt_pos w Q F).le)
    _ = Real.exp (g / 2) * ∑ P ∈ fam, ∑ F, μ F * tilt w P F := by
        rw [sum_comm, mul_sum]
        apply sum_congr rfl
        intro P _
        rw [mul_sum]
        apply sum_congr rfl
        intro F _
        ring

/-- independent faults: `e` is a fault with probability `q e` -/
def indep (q : E → ℝ) (F : Finset E) : ℝ := (∏ e ∈ F, q e) * ∏ e ∈ Fᶜ, (1 - q e)

theorem indep_nonneg {q : E → ℝ} (h0 : ∀ e, 0 ≤ q e) (h1 : ∀ e, q e ≤ 1) (F : Finset E) : 0 ≤ indep q F :=
  mul_nonneg (prod_nonneg fun e _ => h0 e) (prod_nonneg fun e _ => by linarith [h1 e])

theorem indep_total (q : E → ℝ) : ∑ F, indep q F = 1 := by
  unfold indep
  rw [← Fintype.prod_add]
  simp

theorem indep_tilt (q w : E → ℝ) (P : Finset E) :
    ∑ F, indep q F * tilt w P F = ∏ e ∈ P, (q e * Real.exp (w e / 2) + (1 - q e) * Real.exp (-(w e / 2))) := by
  let f : E → ℝ := fun e => q e * (if e ∈ P then Real.exp (w e / 2) else 1)
  let g : E → ℝ := fun e => (1 - q e) * (if e ∈ P then Real.exp (-(w e / 2)) else 1)
  have h1 : ∀ F : Finset E, indep q F * tilt w P F = (∏ e ∈ F, f e) * ∏ e ∈ Fᶜ, g e := by
    intro F
    let x : E → ℝ := fun e => if e ∈ P then Real.exp (if e ∈ F then w e / 2 else -(w e / 2)) else 1
    have h2 : tilt w P F = ∏ e, x e :=
      (Finset.prod_ite_mem_eq P fun e => Real.exp (if e ∈ F then w e / 2 else -(w e / 2))).symm
    have h3 : ∏ e, x e = (∏ e ∈ F, x e) * ∏ e ∈ Fᶜ, x e := (Finset.prod_mul_prod_compl F x).symm
    have h4 : ∏ e ∈ F, x e = ∏ e ∈ F, (if e ∈ P then Real.exp (w e / 2) else 1) := by
      apply prod_congr rfl
      intro e he
      simp only [x, he, if_true]
    have h5 : ∏ e ∈ Fᶜ, x e = ∏ e ∈ Fᶜ, (if e ∈ P then Real.exp (-(w e / 2)) else 1) := by
      apply prod_congr rfl
      intro e he
      rw [mem_compl] at he
      simp only [x, he, if_false]
    have h6 : ∏ e ∈ F, f e = (∏ e ∈ F, q e) * ∏ e ∈ F, (if e ∈ P then Real.exp (w e / 2) else 1) := prod_mul_distrib
    have h7 : ∏ e ∈ Fᶜ, g e = (∏ e ∈ Fᶜ, (1 - q e)) * ∏ e ∈ Fᶜ, (if e ∈ P then Real.exp (-(w e / 2)) else 1) := prod_mul_distrib
    rw [h2, h3, h4, h5, h6, h7]
    unfold indep
    ring
  calc ∑ F, indep q F * tilt w P F = ∑ F : Finset E, (∏ e ∈ F, f e) * ∏ e ∈ Fᶜ, g e := sum_congr rfl fun F _ => h1 F
    _ = ∏ e, (f e + g e) := (Fintype.prod_add f g).symm
    _ = ∏ e, (if e ∈ P then q e * Real.exp (w e / 2) + (1 - q e) * Real.exp (-(w e / 2)) else 1) := by
        apply prod_congr rfl
        intro e _
        simp only [f, g]
        split_ifs <;> ring
    _ = _ := Finset.prod_ite_mem_eq P _

/-- the weight of the noise -/
noncomputable def logit (p : E → ℝ) (e : E) : ℝ := Real.log ((1 - p e) / p e)

theorem exp_half_logit {p : E → ℝ} {e : E} (h0 : 0 < p e) (h1 : p e < 1) :
    Real.exp (logit p e / 2) = Real.sqrt (1 - p e) / Real.sqrt (p e) := by
  unfold logit
  rw [Real.exp_half, Real.exp_log (div_pos (by linarith) h0), Real.sqrt_div (by linarith)]

theorem exp_neg_half_logit {p : E → ℝ} {e : E} (h0 : 0 < p e) (h1 : p e < 1) :
    Real.exp (-(logit p e / 2)) = Real.sqrt (p e) / Real.sqrt (1 - p e) := by
  rw [Real.exp_neg, exp_half_logit h0 h1, inv_div]

/-- the factor of one mechanism: `2 √(p (1 - p))` -/
theorem factor {p : E → ℝ} {e : E} (h0 : 0 < p e) (h1 : p e < 1) :
    p e * Real.exp (logit p e / 2) + (1 - p e) * Real.exp (-(logit p e / 2)) = 2 * Real.sqrt (p e * (1 - p e)) := by
  rw [exp_half_logit h0 h1, exp_neg_half_logit h0 h1, Real.sqrt_mul h0.le]
  have ha : 0 < Real.sqrt (p e) := Real.sqrt_pos.mpr h0
  have hb : 0 < Real.sqrt (1 - p e) := Real.sqrt_pos.mpr (by linarith)
  have ha2 : Real.sqrt (p e) * Real.sqrt (p e) = p e := Real.mul_self_sqrt h0.le
  have hb2 : Real.sqrt (1 - p e) * Real.sqrt (1 - p e) = 1 - p e := Real.mul_self_sqrt (by linarith)
  have h2 : p e * (Real.sqrt (1 - p e) / Real.sqrt (p e)) = Real.sqrt (p e) * Real.sqrt (1 - p e) := by
    rw [mul_div_assoc', div_eq_iff ha.ne']
    linear_combination (-Real.sqrt (1 - p e)) * ha2
  have h3 : (1 - p e) * (Real.sqrt (p e) / Real.sqrt (1 - p e)) = Real.sqrt (p e) * Real.sqrt (1 - p e) := by
    rw [mul_div_assoc', div_eq_iff hb.ne']
    linear_combination (-Real.sqrt (p e)) * hb2
  rw [h2, h3]
  ring

/-- what a decoder behind the margin test hands out: an explanation of the events, and no explanation with another answer is lighter by more
than `g` -/
def PassesMargin (C : Code E A B) (w : E → ℝ) (g : ℝ) (F R : Finset E) : Prop :=
  C.syn R = C.syn F ∧ ∀ Q, C.syn Q = C.syn R → C.obs Q ≠ C.obs R → wt w R ≤ wt w Q + g

open Classical in
/-- the minimal logical sets; on a decoding graph with two sides, the simple paths between the sides -/
noncomputable def minimalSets (C : Code E A B) : Finset (Finset E) := univ.filter fun P => C.Minimal P

open Classical in
/-- **Any decoder, independent faults.**  Mechanism `e` is a fault with probability `q e ≤ p e < 1 / 2`, the weights are those of `p`.  `out` is
any function of the faults, so it may know them and lie; only what it hands out has to pass the margin test.  Its probability of a wrong answer
is at most `exp (g / 2)` times the sum of `∏ 2 √(p (1 - p))` over the minimal logical sets. -/
theorem any_decoder_bound (C : Code E A B) (p q : E → ℝ) (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1 / 2) (hq0 : ∀ e, 0 ≤ q e)
    (hq : ∀ e, q e ≤ p e) (g : ℝ) (out : Finset E → Finset E) (hout : ∀ F, PassesMargin C (logit p) g F (out F)) :
    ∑ F with C.obs (out F) ≠ C.obs F, indep q F ≤
      Real.exp (g / 2) * ∑ P ∈ minimalSets C, ∏ e ∈ P, 2 * Real.sqrt (p e * (1 - p e)) := by
  have h1 : ∀ F, C.obs (out F) ≠ C.obs F → ∃ P ∈ minimalSets C, wt (logit p) P ≤ 2 * wt (logit p) (F ∩ P) + g := by
    intro F hF
    obtain ⟨P, hP, h⟩ := heavy_of_margin C (logit p) (hout F).1 hF (hout F).2
    exact ⟨P, by simp [minimalSets, hP], h⟩
  refine (union_bound (indep q) (indep_nonneg hq0 fun e => by linarith [hq e, hp1 e]) (logit p) g (minimalSets C) _ h1).trans ?_
  apply mul_le_mul_of_nonneg_left _ (Real.exp_pos _).le
  apply sum_le_sum
  intro P _
  rw [indep_tilt]
  apply prod_le_prod₀
  · intro e _
    have := hq0 e
    have := hq e
    have := hp1 e
    exact add_nonneg (mul_nonneg (hq0 e) (Real.exp_pos _).le) (mul_nonneg (by linarith) (Real.exp_pos _).le)
  · intro e _
    rw [← factor (hp0 e) (by linarith [hp1 e])]
    have h2 : 0 ≤ logit p e := by
      unfold logit
      apply Real.log_nonneg
      rw [le_div_iff₀ (hp0 e)]
      linarith [hp1 e]
    have h3 : Real.exp (-(logit p e / 2)) ≤ Real.exp (logit p e / 2) := Real.exp_le_exp.mpr (by linarith)
    nlinarith [hq e]

open Classical in
/-- **Any decoder, correlated faults.**  All that is known of the noise is that the mechanisms of a set `S` are all faults with probability at
most `∏ p e`, for every `S`.  The factor of a mechanism becomes `√(p (1 - p)) + √(p / (1 - p))`. -/
theorem any_decoder_bound_correlated (C : Code E A B) (p : E → ℝ) (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1) (μ : Finset E → ℝ)
    (hμ0 : ∀ F, 0 ≤ μ F) (hμ : ∀ S, ∑ F with S ⊆ F, μ F ≤ ∏ e ∈ S, p e) (g : ℝ) (out : Finset E → Finset E)
    (hout : ∀ F, PassesMargin C (logit p) g F (out F)) :
    ∑ F with C.obs (out F) ≠ C.obs F, μ F ≤
      Real.exp (g / 2) * ∑ P ∈ minimalSets C, ∏ e ∈ P, (Real.sqrt (p e * (1 - p e)) + Real.sqrt (p e / (1 - p e))) := by
  have h1 : ∀ F, C.obs (out F) ≠ C.obs F → ∃ P ∈ minimalSets C, wt (logit p) P ≤ 2 * wt (logit p) (F ∩ P) + g := by
    intro F hF
    obtain ⟨P, hP, h⟩ := heavy_of_margin C (logit p) (hout F).1 hF (hout F).2
    exact ⟨P, by simp [minimalSets, hP], h⟩
  -- one set `P`: sum over the part `S` of it that is faulty
  have h2 : ∀ P : Finset E, ∑ F with wt (logit p) P ≤ 2 * wt (logit p) (F ∩ P) + g, μ F ≤
      Real.exp (g / 2) * ∏ e ∈ P, (Real.sqrt (p e * (1 - p e)) + Real.sqrt (p e / (1 - p e))) := by
    intro P
    have h3 : ∑ F with wt (logit p) P ≤ 2 * wt (logit p) (F ∩ P) + g, μ F ≤
        ∑ S ∈ P.powerset, if wt (logit p) P ≤ 2 * wt (logit p) S + g then ∏ e ∈ S, p e else 0 := by
      calc ∑ F with wt (logit p) P ≤ 2 * wt (logit p) (F ∩ P) + g, μ F
          = ∑ S ∈ P.powerset, ∑ F with (wt (logit p) P ≤ 2 * wt (logit p) (F ∩ P) + g) ∧ F ∩ P = S, μ F := by
            rw [← sum_fiberwise_of_maps_to (s := univ.filter fun F => wt (logit p) P ≤ 2 * wt (logit p) (F ∩ P) + g)
              (t := P.powerset) (g := fun F => F ∩ P) (fun F _ => mem_powerset.mpr inter_subset_right)]
            apply sum_congr rfl
            intro S _
            rw [filter_filter]
        _ ≤ _ := by
            apply sum_le_sum
            intro S hS
            split_ifs with hh
            · refine (sum_le_sum_of_subset_of_nonneg ?_ fun F _ _ => hμ0 F).trans (hμ S)
              intro F hF
              simp only [mem_filter, mem_univ, true_and] at hF ⊢
              rw [← hF.2]
              exact inter_subset_left
            · apply le_of_eq
              apply sum_eq_zero
              intro F hF
              simp only [mem_filter, mem_univ, true_and] at hF
              rw [hF.2] at hF
              exact absurd hF.1 hh
    refine h3.trans ?_
    have h4 : ∀ e ∈ P, Real.sqrt (p e * (1 - p e)) + Real.sqrt (p e / (1 - p e)) =
        p e * Real.exp (logit p e / 2) + Real.exp (-(logit p e / 2)) := by
      intro e _
      rw [exp_half_logit (hp0 e) (hp1 e), exp_neg_half_logit (hp0 e) (hp1 e), Real.sqrt_mul (hp0 e).le, Real.sqrt_div (hp0 e).le]
      have ha : 0 < Real.sqrt (p e) := Real.sqrt_pos.mpr (hp0 e)
      have ha2 : Real.sqrt (p e) * Real.sqrt (p e) = p e := Real.mul_self_sqrt (hp0 e).le
      congr 1
      rw [mul_div_assoc', eq_div_iff ha.ne']
      linear_combination (Real.sqrt (1 - p e)) * ha2
    rw [prod_congr rfl h4, prod_add, mul_sum]
    apply sum_le_sum
    intro S hS
    have hSP := mem_powerset.mp hS
    have hpos : 0 ≤ ∏ e ∈ S, p e := prod_nonneg fun e _ => (hp0 e).le
    have hE : (∏ e ∈ S, p e * Real.exp (logit p e / 2)) * ∏ e ∈ P \ S, Real.exp (-(logit p e / 2)) =
        (∏ e ∈ S, p e) * tilt (logit p) P S := by
      rw [prod_mul_distrib, mul_assoc]
      congr 1
      unfold tilt
      rw [← prod_sdiff hSP, mul_comm]
      congr 1
      · apply prod_congr rfl
        intro e he
        simp [(mem_sdiff.mp he).2]
      · apply prod_congr rfl
        intro e he
        simp [he]
    rw [hE]
    split_ifs with hh
    · have h5 : 1 ≤ Real.exp (g / 2) * tilt (logit p) P S := tilt_ge _ (by rwa [inter_eq_left.mpr hSP])
      calc ∏ e ∈ S, p e ≤ (∏ e ∈ S, p e) * (Real.exp (g / 2) * tilt (logit p) P S) := le_mul_of_one_le_right hpos h5
        _ = _ := by ring
    · exact mul_nonneg (Real.exp_pos _).le (mul_nonneg hpos (tilt_pos _ _ _).le)
  calc ∑ F with C.obs (out F) ≠ C.obs F, μ F
      ≤ ∑ F ∈ (minimalSets C).biUnion fun P => univ.filter fun F => wt (logit p) P ≤ 2 * wt (logit p) (F ∩ P) + g, μ F := by
        apply sum_le_sum_of_subset_of_nonneg
        · intro F hF
          obtain ⟨P, hP, h⟩ := h1 F (mem_filter.mp hF).2
          rw [mem_biUnion]
          exact ⟨P, hP, by simp [h]⟩
        · intro F _ _
          exact hμ0 F
    _ ≤ ∑ P ∈ minimalSets C, ∑ F with wt (logit p) P ≤ 2 * wt (logit p) (F ∩ P) + g, μ F := sum_biUnion_le_sum μ hμ0
    _ ≤ ∑ P ∈ minimalSets C, Real.exp (g / 2) * ∏ e ∈ P, (Real.sqrt (p e * (1 - p e)) + Real.sqrt (p e / (1 - p e))) :=
        sum_le_sum fun P _ => h2 P
    _ = _ := by rw [mul_sum]

end Probability

end AnyDecoder
