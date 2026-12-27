/- The bound for every decoder pays for the margin exactly the factor of the law, `(√Γ + 1/√Γ) / 2` with `Γ = exp g`. -/
import AnyDecoder.Graph

open Finset
open scoped symmDiff

namespace AnyDecoder

/-! ### 12. Faults and non-faults on a logical set are mirror images -/

section Mirror

/-- `exp (c / 2)` where the cost `c` is at most the margin, together with its mirror image -/
theorem mirror_pair {c g : ℝ} (hg : 0 ≤ g) :
    (if c ≤ g then Real.exp (c / 2) else 0) + (if -c ≤ g then Real.exp (-c / 2) else 0) ≤ Real.exp (g / 2) + Real.exp (-(g / 2)) := by
  have p1 := Real.exp_pos (g / 2)
  have p2 := Real.exp_pos (-(g / 2))
  split_ifs with h1 h2 h2
  · have a1 : Real.exp (-c / 2) = (Real.exp (c / 2))⁻¹ := by
      rw [← Real.exp_neg]
      congr 1
      ring
    have a2 : Real.exp (-(g / 2)) = (Real.exp (g / 2))⁻¹ := Real.exp_neg _
    have x0 := Real.exp_pos (c / 2)
    have h3 : Real.exp (c / 2) ≤ Real.exp (g / 2) := Real.exp_le_exp.mpr (by linarith)
    have h4 : 1 ≤ Real.exp (c / 2) * Real.exp (g / 2) := by
      rw [← Real.exp_add]
      exact Real.one_le_exp (by linarith)
    rw [a1, a2]
    generalize Real.exp (c / 2) = x at *
    generalize Real.exp (g / 2) = y at *
    have h5 : y + y⁻¹ - (x + x⁻¹) = (y - x) * (1 - (x * y)⁻¹) := by
      field_simp
      ring
    have h6 : (x * y)⁻¹ ≤ 1 := inv_le_one_of_one_le₀ h4
    have h7 := mul_nonneg (sub_nonneg.mpr h3) (sub_nonneg.mpr h6)
    linarith
  · have h3 : Real.exp (c / 2) ≤ Real.exp (g / 2) := Real.exp_le_exp.mpr (by linarith)
    linarith
  · have h3 : Real.exp (-c / 2) ≤ Real.exp (g / 2) := Real.exp_le_exp.mpr (by linarith)
    linarith
  · linarith

variable {E A B : Type*} [DecidableEq E] [Fintype E]

/-- the probability that the faults on `P` are exactly `S`, written with the cost `w(P) - 2 w(S)` of `P` -/
theorem prob_eq_cost {p : E → ℝ} (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1) {P S : Finset E} (hSP : S ⊆ P) :
    (∏ e ∈ S, p e) * ∏ e ∈ P \ S, (1 - p e) =
      (∏ e ∈ P, Real.sqrt (p e * (1 - p e))) * Real.exp ((wt (logit p) P - 2 * wt (logit p) S) / 2) := by
  have h1 : ∀ e, p e = Real.sqrt (p e * (1 - p e)) * Real.exp (-(logit p e / 2)) := by
    intro e
    have ha : 0 < Real.sqrt (p e) := Real.sqrt_pos.mpr (hp0 e)
    have hb : 0 < Real.sqrt (1 - p e) := Real.sqrt_pos.mpr (by linarith [hp1 e])
    rw [exp_neg_half_logit (hp0 e) (hp1 e), Real.sqrt_mul (hp0 e).le]
    have ha2 : Real.sqrt (p e) * Real.sqrt (p e) = p e := Real.mul_self_sqrt (hp0 e).le
    rw [mul_div_assoc', eq_div_iff hb.ne']
    linear_combination (-Real.sqrt (1 - p e)) * ha2
  have h2 : ∀ e, 1 - p e = Real.sqrt (p e * (1 - p e)) * Real.exp (logit p e / 2) := by
    intro e
    have ha : 0 < Real.sqrt (p e) := Real.sqrt_pos.mpr (hp0 e)
    have hb2 : Real.sqrt (1 - p e) * Real.sqrt (1 - p e) = 1 - p e := Real.mul_self_sqrt (by linarith [hp1 e])
    rw [exp_half_logit (hp0 e) (hp1 e), Real.sqrt_mul (hp0 e).le]
    rw [mul_div_assoc', eq_div_iff ha.ne']
    linear_combination (-Real.sqrt (p e)) * hb2
  have h3 : ∏ e ∈ S, p e = (∏ e ∈ S, Real.sqrt (p e * (1 - p e))) * Real.exp (-(wt (logit p) S / 2)) := by
    have h : -(wt (logit p) S / 2) = ∑ e ∈ S, -(logit p e / 2) := by
      unfold wt
      rw [sum_neg_distrib, sum_div]
    rw [h, Real.exp_sum, ← prod_mul_distrib]
    exact prod_congr rfl fun e _ => h1 e
  have h4 : ∏ e ∈ P \ S, (1 - p e) = (∏ e ∈ P \ S, Real.sqrt (p e * (1 - p e))) * Real.exp (wt (logit p) (P \ S) / 2) := by
    have h : wt (logit p) (P \ S) / 2 = ∑ e ∈ P \ S, logit p e / 2 := by
      unfold wt
      rw [sum_div]
    rw [h, Real.exp_sum, ← prod_mul_distrib]
    exact prod_congr rfl fun e _ => h2 e
  have h5 : wt (logit p) P = wt (logit p) S + wt (logit p) (P \ S) := by
    have h := wt_split (logit p) P S
    rwa [inter_eq_right.mpr hSP] at h
  have h6 : (wt (logit p) P - 2 * wt (logit p) S) / 2 = -(wt (logit p) S / 2) + wt (logit p) (P \ S) / 2 := by
    rw [h5]
    ring
  rw [h3, h4, ← prod_sdiff hSP, h6, Real.exp_add]
  ring

/-- **The mirror on one logical set.**  Independent faults with probabilities `p`, weights `log ((1 - p) / p)`.  The parts `S` and `P \ S` of `P` are
mirror images: their costs `c = w(P) - 2 w(S)` are opposite, and their probabilities have the ratio `exp c`.  So a bound for a cost and its
opposite is a bound for the whole set. -/
theorem mirror_sum_le {p : E → ℝ} (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1) (φ : ℝ → ℝ) (K : ℝ)
    (hφ : ∀ c, φ c * Real.exp (c / 2) + φ (-c) * Real.exp (-c / 2) ≤ 2 * K) (P : Finset E) :
    ∑ S ∈ P.powerset, φ (wt (logit p) P - 2 * wt (logit p) S) * ((∏ e ∈ S, p e) * ∏ e ∈ P \ S, (1 - p e)) ≤
      K * ∏ e ∈ P, 2 * Real.sqrt (p e * (1 - p e)) := by
  let c : Finset E → ℝ := fun S => wt (logit p) P - 2 * wt (logit p) S
  let r : ℝ := ∏ e ∈ P, Real.sqrt (p e * (1 - p e))
  let f : Finset E → ℝ := fun S => φ (c S) * Real.exp (c S / 2)
  have h1 : ∑ S ∈ P.powerset, φ (wt (logit p) P - 2 * wt (logit p) S) * ((∏ e ∈ S, p e) * ∏ e ∈ P \ S, (1 - p e)) =
      r * ∑ S ∈ P.powerset, f S := by
    rw [mul_sum]
    apply sum_congr rfl
    intro S hS
    rw [prob_eq_cost hp0 hp1 (mem_powerset.mp hS)]
    show φ (c S) * (r * Real.exp (c S / 2)) = r * (φ (c S) * Real.exp (c S / 2))
    ring
  have h2 : ∑ S ∈ P.powerset, f S = ∑ S ∈ P.powerset, f (P \ S) := by
    refine sum_nbij' (fun S => P \ S) (fun S => P \ S) ?_ ?_ ?_ ?_ ?_
    · intro S _
      exact mem_powerset.mpr sdiff_subset
    · intro S _
      exact mem_powerset.mpr sdiff_subset
    · intro S hS
      exact Finset.sdiff_sdiff_eq_self (mem_powerset.mp hS)
    · intro S hS
      exact Finset.sdiff_sdiff_eq_self (mem_powerset.mp hS)
    · intro S hS
      show f S = f (P \ (P \ S))
      rw [Finset.sdiff_sdiff_eq_self (mem_powerset.mp hS)]
  have h3 : ∀ S ∈ P.powerset, f S + f (P \ S) ≤ 2 * K := by
    intro S hS
    have h4 : c (P \ S) = -c S := by
      have h := wt_split (logit p) P S
      rw [inter_eq_right.mpr (mem_powerset.mp hS)] at h
      show wt (logit p) P - 2 * wt (logit p) (P \ S) = -(wt (logit p) P - 2 * wt (logit p) S)
      linarith
    show φ (c S) * Real.exp (c S / 2) + φ (c (P \ S)) * Real.exp (c (P \ S) / 2) ≤ _
    rw [h4]
    exact hφ (c S)
  have h5 : 2 * ∑ S ∈ P.powerset, f S ≤ 2 ^ P.card * (2 * K) := by
    calc 2 * ∑ S ∈ P.powerset, f S = ∑ S ∈ P.powerset, (f S + f (P \ S)) := by
          rw [sum_add_distrib, ← h2]
          ring
      _ ≤ ∑ S ∈ P.powerset, 2 * K := sum_le_sum h3
      _ = _ := by
          rw [sum_const, card_powerset, nsmul_eq_mul]
          push_cast
          ring
  have h6 : ∏ e ∈ P, 2 * Real.sqrt (p e * (1 - p e)) = 2 ^ P.card * r := by rw [prod_mul_distrib, prod_const]
  have hr : 0 ≤ r := prod_nonneg fun e _ => Real.sqrt_nonneg _
  have h7 := mul_le_mul_of_nonneg_left h5 hr
  rw [h1, h6]
  linarith

open Classical in
/-- The probability that `P` costs at most `g`, that is `w(P) ≤ 2 w(faults on P) + g`, is at most `(√Γ + 1/√Γ) / 2 · ∏ 2 √(p (1 - p))`, `Γ = exp g`. -/
theorem light_prob_le {p : E → ℝ} (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1) {g : ℝ} (hg : 0 ≤ g) (P : Finset E) :
    ∑ S ∈ P.powerset with wt (logit p) P ≤ 2 * wt (logit p) S + g, (∏ e ∈ S, p e) * ∏ e ∈ P \ S, (1 - p e) ≤
      (Real.exp (g / 2) + Real.exp (-(g / 2))) / 2 * ∏ e ∈ P, 2 * Real.sqrt (p e * (1 - p e)) := by
  refine le_trans (le_of_eq ?_) (mirror_sum_le hp0 hp1 (fun c => if c ≤ g then 1 else 0) _ ?_ P)
  · rw [sum_filter]
    apply sum_congr rfl
    intro S _
    by_cases h : wt (logit p) P ≤ 2 * wt (logit p) S + g
    · have h' : wt (logit p) P - 2 * wt (logit p) S ≤ g := by linarith
      simp only [ite_eq_left h, ite_eq_left h', one_mul]
    · have h' : ¬ wt (logit p) P - 2 * wt (logit p) S ≤ g := fun h2 => h (by linarith)
      simp only [ite_eq_right h, ite_eq_right h', zero_mul]
  · intro c
    have h := mirror_pair (c := c) hg
    simp only [ite_mul, one_mul, zero_mul]
    linarith

open Classical in
/-- The probability that `P` costs less than `-g`, that is `w(P) + g < 2 w(faults on P)`, is at most `1 / (2 √Γ) · ∏ 2 √(p (1 - p))`, `Γ = exp g`. -/
theorem cheap_prob_le {p : E → ℝ} (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1) {g : ℝ} (hg : 0 ≤ g) (P : Finset E) :
    ∑ S ∈ P.powerset with wt (logit p) P + g < 2 * wt (logit p) S, (∏ e ∈ S, p e) * ∏ e ∈ P \ S, (1 - p e) ≤
      Real.exp (-(g / 2)) / 2 * ∏ e ∈ P, 2 * Real.sqrt (p e * (1 - p e)) := by
  refine le_trans (le_of_eq ?_) (mirror_sum_le hp0 hp1 (fun c => if c < -g then 1 else 0) _ ?_ P)
  · rw [sum_filter]
    apply sum_congr rfl
    intro S _
    by_cases h : wt (logit p) P + g < 2 * wt (logit p) S
    · have h' : wt (logit p) P - 2 * wt (logit p) S < -g := by linarith
      simp only [ite_eq_left h, ite_eq_left h', one_mul]
    · have h' : ¬ wt (logit p) P - 2 * wt (logit p) S < -g := fun h2 => h (by linarith)
      simp only [ite_eq_right h, ite_eq_right h', zero_mul]
  · intro c
    have p2 := Real.exp_pos (-(g / 2))
    simp only [ite_mul, one_mul, zero_mul]
    split_ifs with h1 h2 h2
    · linarith
    · have h3 : Real.exp (c / 2) ≤ Real.exp (-(g / 2)) := Real.exp_le_exp.mpr (by linarith)
      linarith
    · have h3 : Real.exp (-c / 2) ≤ Real.exp (-(g / 2)) := Real.exp_le_exp.mpr (by linarith)
      linarith
    · linarith

open Classical in
/-- independent faults: add up over the sets `P` of a family and over the parts of `P` that may be the faults on `P` -/
theorem indep_union_le {p : E → ℝ} (hp0 : ∀ e, 0 ≤ p e) (hp1 : ∀ e, p e ≤ 1) (fam : Finset (Finset E)) (cond : Finset E → Finset E → Prop)
    (bad : Finset E → Prop) (h : ∀ F, bad F → ∃ P ∈ fam, cond P (F ∩ P)) :
    ∑ F with bad F, indep p F ≤ ∑ P ∈ fam, ∑ S ∈ P.powerset with cond P S, (∏ e ∈ S, p e) * ∏ e ∈ P \ S, (1 - p e) := by
  calc ∑ F with bad F, indep p F ≤ ∑ F ∈ fam.biUnion fun P => univ.filter fun F => cond P (F ∩ P), indep p F := by
        apply sum_le_sum_of_subset_of_nonneg
        · intro F hF
          obtain ⟨P, hP, h1⟩ := h F (mem_filter.mp hF).2
          exact mem_biUnion.mpr ⟨P, hP, mem_filter.mpr ⟨mem_univ F, h1⟩⟩
        · intro F _ _
          exact indep_nonneg hp0 hp1 F
    _ ≤ ∑ P ∈ fam, ∑ F with cond P (F ∩ P), indep p F := sum_biUnion_le_sum _ (indep_nonneg hp0 hp1)
    _ ≤ _ := by
        apply sum_le_sum
        intro P _
        rw [← sum_fiberwise_of_maps_to (s := univ.filter fun F => cond P (F ∩ P)) (t := P.powerset.filter fun S => cond P S) (g := fun F => F ∩ P)
          (fun F hF => mem_filter.mpr ⟨mem_powerset.mpr inter_subset_right, (mem_filter.mp hF).2⟩)]
        apply sum_le_sum
        intro S hS
        rw [← indep_marginal p (mem_powerset.mp (mem_filter.mp hS).1)]
        apply sum_le_sum_of_subset_of_nonneg
        · intro F hF
          exact mem_filter.mpr ⟨mem_univ F, (mem_filter.mp hF).2⟩
        · intro F _ _
          exact indep_nonneg hp0 hp1 F

variable [AddCommGroup A] [AddCommGroup B]

open Classical in
/-- **Any code, any decoder, independent faults, with the factor of the law.**  `out` may know the faults and lie; only what it hands out has to
pass the margin test with the weights of the noise.  Its probability of a wrong answer is at most `(√Γ + 1/√Γ) / 2`, `Γ = exp g`, times the
sum of `∏ 2 √(p (1 - p))` over the minimal logical sets. -/
theorem any_decoder_bound_mirror (C : Code E A B) {p : E → ℝ} (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1 / 2) {g : ℝ} (hg : 0 ≤ g)
    (out : Finset E → Finset E) (hout : ∀ F, PassesMargin C (logit p) g F (out F)) :
    ∑ F with C.obs (out F) ≠ C.obs F, indep p F ≤
      (Real.exp (g / 2) + Real.exp (-(g / 2))) / 2 * ∑ P ∈ minimalSets C, ∏ e ∈ P, 2 * Real.sqrt (p e * (1 - p e)) := by
  have hw : ∀ e, 0 ≤ logit p e := by
    intro e
    unfold logit
    apply Real.log_nonneg
    rw [le_div_iff₀ (hp0 e)]
    linarith [hp1 e]
  refine (any_decoder_bound_star_indep C hw (fun e => (hp0 e).le) (fun e => by linarith [hp1 e]) g out hout).trans ?_
  rw [mul_sum]
  apply sum_le_sum
  intro P _
  refine le_trans ?_ (light_prob_le hp0 (fun e => by linarith [hp1 e]) hg P)
  apply sum_le_sum_of_subset_of_nonneg
  · intro S hS
    have h := mem_filter.mp hS
    exact mem_filter.mpr ⟨h.1, h.2.1⟩
  · intro S _ _
    exact mul_nonneg (prod_nonneg fun e _ => (hp0 e).le) (prod_nonneg fun e _ => by linarith [hp1 e])

open Classical in
/-- **One line for every code, with the factor of the law.**  If at every detector the numbers `2 √(p (1 - p))` of the mechanisms that trigger it,
one of them left out, add up to at most `r ≤ 1`, and every minimal logical set has at least `d` elements, every decoder behind the margin test
errs with probability at most `(√Γ + 1/√Γ) / 2 · r ^ (d - 1)` times the sum of these numbers over the mechanisms that change an observable. -/
theorem any_decoder_bound_degree_mirror {V : Type*} (C : Code E (V → ZMod 2) B) {p : E → ℝ} (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1 / 2)
    {r : ℝ} (hr0 : 0 ≤ r) (hr1 : r ≤ 1)
    (hr : ∀ v e', C.H e' v ≠ 0 → ∑ e with C.H e v ≠ 0 ∧ e ≠ e', 2 * Real.sqrt (p e * (1 - p e)) ≤ r) {d : ℕ}
    (hd : ∀ P, C.Minimal P → d ≤ P.card) {g : ℝ} (hg : 0 ≤ g) (out : Finset E → Finset E)
    (hout : ∀ F, PassesMargin C (logit p) g F (out F)) :
    ∑ F with C.obs (out F) ≠ C.obs F, indep p F ≤
      (Real.exp (g / 2) + Real.exp (-(g / 2))) / 2 * ((∑ e with C.L e ≠ 0, 2 * Real.sqrt (p e * (1 - p e))) * r ^ (d - 1)) := by
  have hb : ∀ e, 0 ≤ 2 * Real.sqrt (p e * (1 - p e)) := fun e => mul_nonneg (by norm_num) (Real.sqrt_nonneg _)
  have h0 : 0 ≤ (Real.exp (g / 2) + Real.exp (-(g / 2))) / 2 := by
    have := Real.exp_pos (g / 2)
    have := Real.exp_pos (-(g / 2))
    linarith
  exact (any_decoder_bound_mirror C hp0 hp1 hg out hout).trans (mul_le_mul_of_nonneg_left (sum_minimal_le_pow C hb hr0 hr1 hr hd) h0)

omit [Fintype E] in
/-- **A refusal.**  `R` explains the events of the faults `F` with a wrong answer, and every explanation with another answer is heavier by more than
`g`, so that the right answer does not pass.  Then the faults carry more than half of `w(P) + g` on some minimal logical set `P`. -/
theorem heavy_of_refusal (C : Code E A B) (w : E → ℝ) {F R : Finset E} {g : ℝ} (hs : C.syn R = C.syn F) (ho : C.obs R ≠ C.obs F)
    (hm : ∀ Q, C.syn Q = C.syn R → C.obs Q ≠ C.obs R → wt w R + g < wt w Q) : ∃ P, C.Minimal P ∧ wt w P + g < 2 * wt w (F ∩ P) := by
  obtain ⟨P, hP, hmin⟩ := C.exists_minimal (C.logical_of_wrong hs ho)
  refine ⟨P, hmin, ?_⟩
  have h1 : C.syn (R ∆ P) = C.syn R := by rw [C.syn_symmDiff, hmin.1.1, add_zero]
  have h2 : C.obs (R ∆ P) ≠ C.obs R := by
    rw [C.obs_symmDiff]
    intro h
    exact hmin.1.2 (by simpa using h)
  have h3 := hm _ h1 h2
  rw [wt_symmDiff] at h3
  have h4 := wt_split w P R
  rw [sdiff_eq_inter_of_subset hP] at h3 h4
  linarith

/-- the right answer does not pass: some explanation with a wrong answer is lighter by more than `g` than every explanation with another answer -/
def Refused (C : Code E A B) (w : E → ℝ) (g : ℝ) (F : Finset E) : Prop :=
  ∃ R, C.syn R = C.syn F ∧ C.obs R ≠ C.obs F ∧ ∀ Q, C.syn Q = C.syn R → C.obs Q ≠ C.obs R → wt w R + g < wt w Q

open Classical in
/-- **What no decoder can mend.**  The probability that the check insists on a wrong answer, because every explanation with another answer is heavier
by more than `g`, is at most `1 / (2 √Γ)` times the same sum.  With one observable this is the error of the best decoder behind the check. -/
theorem refusal_bound_mirror (C : Code E A B) {p : E → ℝ} (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1) {g : ℝ} (hg : 0 ≤ g) :
    ∑ F with Refused C (logit p) g F, indep p F ≤
      Real.exp (-(g / 2)) / 2 * ∑ P ∈ minimalSets C, ∏ e ∈ P, 2 * Real.sqrt (p e * (1 - p e)) := by
  let cond : Finset E → Finset E → Prop := fun P S => wt (logit p) P + g < 2 * wt (logit p) S
  have h0 : ∀ F, Refused C (logit p) g F → ∃ P ∈ minimalSets C, cond P (F ∩ P) := by
    intro F hF
    obtain ⟨R, h1, h2, h3⟩ := hF
    obtain ⟨P, hP, h4⟩ := heavy_of_refusal C (logit p) h1 h2 h3
    exact ⟨P, mem_minimalSets.mpr hP, h4⟩
  refine (indep_union_le (fun e => (hp0 e).le) (fun e => (hp1 e).le) (minimalSets C) cond _ h0).trans ?_
  rw [mul_sum]
  exact sum_le_sum fun P _ => cheap_prob_le hp0 hp1 hg P

end Mirror

end AnyDecoder
