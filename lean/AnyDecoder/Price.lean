/- The price of an untrusted decoder: the mirror symmetry of the odds, the factor `1 + Γ`, and the square root.  See the end for a list. -/
import AnyDecoder.Sets
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset

open Finset

namespace AnyDecoder

/-! ### Price, 1. The mirror

`π y a` is the probability that `y` is seen and that `a` is the right answer.  The numbers need not add up to one. -/

section Mirror

variable {Y A : Type*} [AddCommGroup A]

/-- the logarithm of the odds of the answer `a` against the one that differs from it by `c` -/
noncomputable def logOdds (π : Y → A → ℝ) (c : A) (y : Y) (a : A) : ℝ := Real.log (π y a / π y (a + c))

/-- the odds of the other answer are the inverse ones -/
theorem logOdds_add (two : ∀ a : A, a + a = 0) (π : Y → A → ℝ) (c : A) (y : Y) (a : A) :
    logOdds π c y (a + c) = -logOdds π c y a := by
  unfold logOdds
  rw [add_assoc, two, add_zero, ← Real.log_inv, inv_div]

theorem mul_exp_neg_logOdds {π : Y → A → ℝ} (hπ : ∀ y a, 0 < π y a) (c : A) (y : Y) (a : A) :
    π y a * Real.exp (-logOdds π c y a) = π y (a + c) := by
  unfold logOdds
  rw [← Real.log_inv, inv_div, Real.exp_log (div_pos (hπ _ _) (hπ _ _)), mul_div_cancel₀ _ (hπ y a).ne']

variable [Fintype Y] [Fintype A]

/-- **The mirror.**  For every function `φ`.  A shot in which the wrong answer is likelier by the factor `e ^ x` is `e ^ x` times rarer than its
mirror image. -/
theorem mirror (two : ∀ a : A, a + a = 0) {π : Y → A → ℝ} (hπ : ∀ y a, 0 < π y a) (c : A) (φ : ℝ → ℝ) :
    ∑ y, ∑ a, π y a * φ (-logOdds π c y a) = ∑ y, ∑ a, π y a * Real.exp (-logOdds π c y a) * φ (logOdds π c y a) := by
  apply sum_congr rfl
  intro y _
  rw [← Equiv.sum_comp (Equiv.addRight c)]
  apply sum_congr rfl
  intro a _
  rw [mul_exp_neg_logOdds hπ, Equiv.coe_addRight, logOdds_add two, neg_neg]

/-- the mean of `e ^ (-D)` is one -/
theorem mirror_total (two : ∀ a : A, a + a = 0) {π : Y → A → ℝ} (hπ : ∀ y a, 0 < π y a) (c : A) :
    ∑ y, ∑ a, π y a * Real.exp (-logOdds π c y a) = ∑ y, ∑ a, π y a := by
  have h := mirror two hπ c (fun _ => 1)
  simp only [mul_one] at h
  exact h.symm

/-- odds of `e ^ x` or more for the wrong answer are at least `e ^ x` times rarer than the same odds for the right one -/
theorem mirror_tail (two : ∀ a : A, a + a = 0) {π : Y → A → ℝ} (hπ : ∀ y a, 0 < π y a) (c : A) (x : ℝ) :
    ∑ y, ∑ a with logOdds π c y a ≤ -x, π y a ≤ Real.exp (-x) * ∑ y, ∑ a with x ≤ logOdds π c y a, π y a := by
  have h := mirror two hπ c (fun t => if x ≤ t then (1 : ℝ) else 0)
  beta_reduce at h
  have h1 : ∑ y, ∑ a with logOdds π c y a ≤ -x, π y a = ∑ y, ∑ a, π y a * (if x ≤ -logOdds π c y a then (1 : ℝ) else 0) := by
    apply sum_congr rfl
    intro y _
    rw [sum_filter]
    apply sum_congr rfl
    intro a _
    by_cases h2 : logOdds π c y a ≤ -x
    · have h3 : x ≤ -logOdds π c y a := by linarith
      rw [ite_eq_left h2, ite_eq_left h3, mul_one]
    · have h3 : ¬ x ≤ -logOdds π c y a := fun h4 => h2 (by linarith)
      rw [ite_eq_right h2, ite_eq_right h3, mul_zero]
  rw [h1, h, mul_sum]
  apply sum_le_sum
  intro y _
  rw [sum_filter, mul_sum]
  apply sum_le_sum
  intro a _
  by_cases h2 : x ≤ logOdds π c y a
  · rw [ite_eq_left h2, ite_eq_left h2, mul_one, mul_comm]
    exact mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr (by linarith)) (hπ y a).le
  · rw [ite_eq_right h2, ite_eq_right h2, mul_zero, mul_zero]

/-- **The square root behind the mirror.**  After a tilt by `e ^ (-D / 2)` the law of the odds is symmetric, for every code and every noise. -/
theorem mirror_half (two : ∀ a : A, a + a = 0) {π : Y → A → ℝ} (hπ : ∀ y a, 0 < π y a) (c : A) (ψ : ℝ → ℝ) :
    ∑ y, ∑ a, π y a * Real.exp (-logOdds π c y a / 2) * ψ (-logOdds π c y a) =
      ∑ y, ∑ a, π y a * Real.exp (-logOdds π c y a / 2) * ψ (logOdds π c y a) := by
  have h := mirror two hπ c (fun x => Real.exp (x / 2) * ψ x)
  beta_reduce at h
  simp only [← mul_assoc] at h
  rw [h]
  apply sum_congr rfl
  intro y _
  apply sum_congr rfl
  intro a _
  have h1 : Real.exp (-logOdds π c y a) * Real.exp (logOdds π c y a / 2) = Real.exp (-logOdds π c y a / 2) := by
    rw [← Real.exp_add]
    congr 1
    ring
  rw [← h1]
  ring

end Mirror

/-! ### Price, 2. The price -/

section Price

/-- the check with the factor `Γ` accepts the answer `a` at `y`: no answer is more than `Γ` times as likely -/
def Accepted {Y A : Type*} (π : Y → A → ℝ) (Γ : ℝ) (y : Y) (a : A) : Prop := ∀ b, π y b ≤ Γ * π y a

/-- the error of the best decoder, the one that gives a likeliest answer -/
noncomputable def optError {Y A : Type*} [Fintype Y] [Fintype A] [Nonempty A] (π : Y → A → ℝ) : ℝ :=
  ∑ y, (∑ a, π y a - univ.sup' univ_nonempty (π y))

/-- the probabilities of what is seen and of the right answer, if `ω` is all that happens in a shot (the set of faults, say) -/
def joint {Ω Y A : Type*} [Fintype Ω] [DecidableEq Y] [DecidableEq A] (μ : Ω → ℝ) (y : Ω → Y) (l : Ω → A) (y₀ : Y) (a : A) : ℝ :=
  ∑ ω with y ω = y₀ ∧ l ω = a, μ ω

/-- the weight of all answers but `x` -/
theorem sum_ne {A : Type*} [Fintype A] [DecidableEq A] (f : A → ℝ) (x : A) : ∑ a with x ≠ a, f a = ∑ a, f a - f x := by
  have h : (univ.filter fun a => x ≠ a) = univ.erase x := by
    ext a
    simp only [mem_filter, mem_univ, true_and, mem_erase, and_true]
    exact ne_comm
  rw [h, ← add_sum_erase univ f (mem_univ x), add_sub_cancel_left]

/-- if a second answer is accepted, everything together weighs at most `1 + Γ` times as much as all answers but the first -/
theorem total_le_of_second {A : Type*} [Fintype A] [DecidableEq A] {f : A → ℝ} (hf : ∀ a, 0 ≤ f a) {Γ : ℝ} (hΓ : 0 ≤ Γ) {a₀ a₁ : A}
    (hne : a₁ ≠ a₀) (h : f a₀ ≤ Γ * f a₁) : ∑ a, f a ≤ (1 + Γ) * (∑ a, f a - f a₀) := by
  have h1 : f a₁ ≤ ∑ a, f a - f a₀ := by
    rw [← add_sum_erase univ f (mem_univ a₀), add_sub_cancel_left]
    exact single_le_sum (fun a _ => hf a) (mem_erase.mpr ⟨hne, mem_univ a₁⟩)
  have h2 : Γ * f a₁ ≤ Γ * (∑ a, f a - f a₀) := mul_le_mul_of_nonneg_left h1 hΓ
  linarith

/-- **The price of an untrusted decoder.**  `out` is any function of all that happens in a shot, so the decoder may know the faults and lie; only
its answers have to be accepted.  It errs at most `1 + Γ` times as often as the best decoder. -/
theorem price_of_liar {Ω Y A : Type*} [Fintype Ω] [Fintype Y] [DecidableEq Y] [Fintype A] [DecidableEq A] [Nonempty A] {μ : Ω → ℝ}
    (hμ : ∀ ω, 0 ≤ μ ω) (y : Ω → Y) (l : Ω → A) {Γ : ℝ} (hΓ : 0 ≤ Γ) (out : Ω → A)
    (hout : ∀ ω, Accepted (joint μ y l) Γ (y ω) (out ω)) :
    ∑ ω with out ω ≠ l ω, μ ω ≤ (1 + Γ) * optError (joint μ y l) := by
  have hj : ∀ y₀ a, 0 ≤ joint μ y l y₀ a := fun y₀ a => sum_nonneg fun ω _ => hμ ω
  have htot : ∀ y₀, ∑ a, joint μ y l y₀ a = ∑ ω with y ω = y₀, μ ω := by
    intro y₀
    rw [← sum_fiberwise (univ.filter fun ω => y ω = y₀) l μ]
    apply sum_congr rfl
    intro a _
    rw [filter_filter]
    rfl
  have hsplit : ∑ ω with out ω ≠ l ω, μ ω = ∑ y₀, ∑ ω with out ω ≠ l ω ∧ y ω = y₀, μ ω := by
    rw [← sum_fiberwise (univ.filter fun ω => out ω ≠ l ω) y μ]
    apply sum_congr rfl
    intro y₀ _
    rw [filter_filter]
  rw [hsplit, optError, mul_sum]
  apply sum_le_sum
  intro y₀ _
  obtain ⟨a₀, _, h₀⟩ := exists_mem_eq_sup' (univ_nonempty (α := A)) (joint μ y l y₀)
  rw [h₀]
  by_cases h : ∃ ω, y ω = y₀ ∧ out ω ≠ a₀
  · obtain ⟨ω, hω, hne⟩ := h
    have h1 := hout ω a₀
    rw [hω] at h1
    have h2 : ∑ ω with out ω ≠ l ω ∧ y ω = y₀, μ ω ≤ ∑ ω with y ω = y₀, μ ω := by
      apply sum_le_sum_of_subset_of_nonneg
      · intro ω' h'
        simp only [mem_filter, mem_univ, true_and] at h' ⊢
        exact h'.2
      · intro ω' _ _
        exact hμ ω'
    rw [← htot y₀] at h2
    exact h2.trans (total_le_of_second (hj y₀) hΓ hne h1)
  · have h' : ∀ ω, y ω = y₀ → out ω = a₀ := fun ω hω => by
      by_contra hne
      exact h ⟨ω, hω, hne⟩
    have h2 : ∑ ω with out ω ≠ l ω ∧ y ω = y₀, μ ω = ∑ a with a₀ ≠ a, joint μ y l y₀ a := by
      have h3 : ∑ a with a₀ ≠ a, joint μ y l y₀ a = ∑ a with a₀ ≠ a, ∑ ω ∈ (univ.filter fun ω => out ω ≠ l ω ∧ y ω = y₀) with l ω = a, μ ω := by
        apply sum_congr rfl
        intro a ha
        rw [mem_filter] at ha
        rw [filter_filter]
        apply sum_congr _ (fun _ _ => rfl)
        apply filter_congr
        intro ω _
        constructor
        · rintro ⟨h4, h5⟩
          exact ⟨⟨by rw [h' ω h4, h5]; exact ha.2, h4⟩, h5⟩
        · rintro ⟨⟨_, h4⟩, h5⟩
          exact ⟨h4, h5⟩
      rw [h3]
      refine (sum_fiberwise_of_maps_to (fun ω hω => ?_) μ).symm
      simp only [mem_filter, mem_univ, true_and] at hω ⊢
      rw [← h' ω hω.2]
      exact hω.1
    rw [h2, sum_ne]
    have h6 : 0 ≤ ∑ a, joint μ y l y₀ a - joint μ y l y₀ a₀ := by
      rw [← sum_ne]
      exact sum_nonneg fun a _ => hj y₀ a
    nlinarith [mul_nonneg hΓ h6]

/-- **The price, for a decoder that knows `y` and the right answer `a`.** -/
theorem price {Y A : Type*} [Fintype Y] [Fintype A] [DecidableEq A] [Nonempty A] {π : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) {Γ : ℝ} (hΓ : 0 ≤ Γ)
    (out : Y → A → A) (hout : ∀ y a, Accepted π Γ y (out y a)) :
    ∑ y, ∑ a with out y a ≠ a, π y a ≤ (1 + Γ) * optError π := by
  classical
  have hj : joint (fun x : Y × A => π x.1 x.2) Prod.fst Prod.snd = π := by
    funext y a
    have h : (univ.filter fun x : Y × A => x.1 = y ∧ x.2 = a) = {(y, a)} := by
      ext x
      simp only [mem_filter, mem_univ, true_and, mem_singleton, Prod.ext_iff]
    unfold joint
    rw [h, sum_singleton]
  have h := price_of_liar (μ := fun x : Y × A => π x.1 x.2) (fun x => hπ x.1 x.2) Prod.fst Prod.snd hΓ (fun x => out x.1 x.2)
    (by rw [hj]; exact fun x => hout x.1 x.2)
  rw [hj, sum_filter, Fintype.sum_prod_type] at h
  simpa only [sum_filter] using h

/-- **The price, for any code and any noise.**  `μ F` is the probability that `F` is the set of faults. -/
theorem price_code {E A B : Type*} [DecidableEq E] [Fintype E] [AddCommGroup A] [AddCommGroup B] [Fintype A] [DecidableEq A] [Fintype B]
    [DecidableEq B] (C : Code E A B) {μ : Finset E → ℝ} (hμ : ∀ F, 0 ≤ μ F) {Γ : ℝ} (hΓ : 0 ≤ Γ) (out : Finset E → B)
    (hout : ∀ F, Accepted (joint μ C.syn C.obs) Γ (C.syn F) (out F)) :
    ∑ F with out F ≠ C.obs F, μ F ≤ (1 + Γ) * optError (joint μ C.syn C.obs) :=
  price_of_liar hμ C.syn C.obs hΓ out hout

/-! ### Price, 3. The check: what is not accepted is replaced by a likeliest answer -/

variable {Y A : Type*}

open Classical in
/-- what is handed out in the place of the answer `x`; `best y` is a likeliest answer -/
noncomputable def checked (π : Y → A → ℝ) (Γ : ℝ) (best : Y → A) (y : Y) (x : A) : A := if Accepted π Γ y x then x else best y

theorem checked_accepted {π : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) {Γ : ℝ} (hΓ : 1 ≤ Γ) {best : Y → A} (hbest : ∀ y b, π y b ≤ π y (best y))
    (y : Y) (x : A) : Accepted π Γ y (checked π Γ best y x) := by
  unfold checked
  split_ifs with h
  · exact h
  · intro b
    have h1 := hbest y b
    have h2 := mul_nonneg (sub_nonneg.mpr hΓ) (hπ y (best y))
    linarith

variable [Fintype Y] [Fintype A] [DecidableEq A]

/-- **The check does no harm.**  A decoder that sees only `y` errs with the check at most as often as without it. -/
theorem check_harmless {π : Y → A → ℝ} (Γ : ℝ) {best : Y → A} (hbest : ∀ y b, π y b ≤ π y (best y)) (X : Y → A) :
    ∑ y, ∑ a with checked π Γ best y (X y) ≠ a, π y a ≤ ∑ y, ∑ a with X y ≠ a, π y a := by
  apply sum_le_sum
  intro y _
  rw [sum_ne, sum_ne]
  have h : π y (X y) ≤ π y (checked π Γ best y (X y)) := by
    unfold checked
    split_ifs
    · exact le_rfl
    · exact hbest y _
  linarith

/-- **The price, with the check.**  `X` is any decoder, even one that knows the right answer and lies. -/
theorem price_checked [Nonempty A] {π : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) {Γ : ℝ} (hΓ : 1 ≤ Γ) {best : Y → A}
    (hbest : ∀ y b, π y b ≤ π y (best y)) (X : Y → A → A) :
    ∑ y, ∑ a with checked π Γ best y (X y a) ≠ a, π y a ≤ (1 + Γ) * optError π :=
  price hπ (by linarith) (fun y a => checked π Γ best y (X y a)) fun y a => checked_accepted hπ hΓ hbest y (X y a)

/-- no decoder that sees only `y` errs less often than `optError` -/
theorem optError_le [Nonempty A] (π : Y → A → ℝ) (X : Y → A) : optError π ≤ ∑ y, ∑ a with X y ≠ a, π y a := by
  unfold optError
  apply sum_le_sum
  intro y _
  rw [sum_ne]
  have h := le_sup' (π y) (mem_univ (X y))
  linarith

/-- and one that gives a likeliest answer errs exactly as often -/
theorem optError_best [Nonempty A] {π : Y → A → ℝ} {best : Y → A} (hbest : ∀ y b, π y b ≤ π y (best y)) :
    ∑ y, ∑ a with best y ≠ a, π y a = optError π := by
  unfold optError
  apply sum_congr rfl
  intro y _
  rw [sum_ne]
  congr 1
  exact le_antisymm (le_sup' (π y) (mem_univ (best y))) (sup'_le _ _ fun b _ => hbest y b)

/-- the factor `1 + Γ` cannot be made smaller: two answers with the odds `Γ` -/
theorem price_sharp {Γ : ℝ} (hΓ : 1 ≤ Γ) : ∃ π : Unit → Bool → ℝ, (∀ y a, 0 < π y a) ∧ (∀ y a, Accepted π Γ y (!a)) ∧
    ∑ y, ∑ a with (!a) ≠ a, π y a = (1 + Γ) * optError π ∧ 0 < optError π := by
  let π : Unit → Bool → ℝ := fun _ a => cond a Γ 1
  have hbest : ∀ y b, π y b ≤ π y ((fun _ => true) y) := by
    intro y b
    cases b
    · exact hΓ
    · exact le_refl Γ
  have hopt : optError π = 1 := by
    rw [← optError_best (π := π) (best := fun _ => true) hbest, Fintype.sum_unique, sum_ne, Fintype.sum_bool]
    show Γ + 1 - Γ = 1
    ring
  have hne : ∀ a : Bool, (!a) ≠ a := by decide
  refine ⟨π, ?_, ?_, ?_, ?_⟩
  · intro y a
    cases a
    · exact one_pos
    · exact lt_of_lt_of_le one_pos hΓ
  · intro y a b
    cases a <;> cases b
    · show (1 : ℝ) ≤ Γ * Γ
      nlinarith
    · show Γ ≤ Γ * Γ
      nlinarith
    · show (1 : ℝ) ≤ Γ * 1
      linarith
    · show Γ ≤ Γ * 1
      linarith
  · rw [hopt, Fintype.sum_unique, filter_eq_self.mpr fun a _ => hne a, Fintype.sum_bool]
    show Γ + 1 = (1 + Γ) * 1
    ring
  · rw [hopt]
    exact one_pos

end Price

/-! ### Price, 4. No other rule does better

A rule decides from `y` alone which answers it accepts, always at least one: the set `S y`. -/

section Rules

variable {Y A : Type*} [Fintype Y] [Fintype A] [DecidableEq A]

/-- the error of a liar behind the rule: some wrong answer is accepted -/
def liarError (π : Y → A → ℝ) (S : Y → Finset A) : ℝ := ∑ y, ∑ a with (∃ b ∈ S y, b ≠ a), π y a

/-- the errors that no decoder can mend behind the rule: the right answer is not accepted -/
def lockedError (π : Y → A → ℝ) (S : Y → Finset A) : ℝ := ∑ y, ∑ a with a ∉ S y, π y a

/-- no decoder errs more often than the liar -/
theorem le_liarError {π : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) {S : Y → Finset A} (out : Y → A → A) (h : ∀ y a, out y a ∈ S y) :
    ∑ y, ∑ a with out y a ≠ a, π y a ≤ liarError π S := by
  unfold liarError
  apply sum_le_sum
  intro y _
  apply sum_le_sum_of_subset_of_nonneg
  · intro a ha
    exact mem_filter.mpr ⟨mem_univ a, out y a, h y a, (mem_filter.mp ha).2⟩
  · intro a _ _
    exact hπ y a

/-- no decoder errs less often than `lockedError` -/
theorem lockedError_le {π : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) {S : Y → Finset A} (out : Y → A → A) (h : ∀ y a, out y a ∈ S y) :
    lockedError π S ≤ ∑ y, ∑ a with out y a ≠ a, π y a := by
  unfold lockedError
  apply sum_le_sum
  intro y _
  apply sum_le_sum_of_subset_of_nonneg
  · intro a ha
    refine mem_filter.mpr ⟨mem_univ a, fun h1 => (mem_filter.mp ha).2 ?_⟩
    have h2 := h y a
    rwa [h1] at h2
  · intro a _ _
    exact hπ y a

/-- one value of `y`, any rule: it accepts two answers and pays everything, or one answer and pays `1 + Γ` times what that one misses -/
theorem rule_ge {f : A → ℝ} (hf : ∀ a, 0 ≤ f a) {Γ : ℝ} (hΓ : 0 ≤ Γ) {a₀ : A} (h₀ : ∀ b, f b ≤ f a₀) {s : Finset A} (hs : s.Nonempty) :
    min (∑ a, f a) ((1 + Γ) * (∑ a, f a - f a₀)) ≤ ∑ a with (∃ b ∈ s, b ≠ a), f a + Γ * ∑ a with a ∉ s, f a := by
  obtain ⟨x, hx⟩ := hs
  by_cases h : ∃ b ∈ s, b ≠ x
  · obtain ⟨b, hb, hbx⟩ := h
    have h1 : (univ.filter fun a => ∃ b ∈ s, b ≠ a) = univ := by
      apply filter_eq_self.mpr
      intro a _
      by_cases h2 : x = a
      · exact ⟨b, hb, fun h3 => hbx (h3.trans h2.symm)⟩
      · exact ⟨x, hx, h2⟩
    rw [h1]
    have h3 : 0 ≤ ∑ a with a ∉ s, f a := sum_nonneg fun a _ => hf a
    exact (min_le_left _ _).trans (le_add_of_nonneg_right (mul_nonneg hΓ h3))
  · have h1 : (univ.filter fun a => ∃ b ∈ s, b ≠ a) = univ.filter fun a => x ≠ a := by
      apply filter_congr
      intro a _
      constructor
      · rintro ⟨b, hb, hba⟩ h2
        exact h ⟨b, hb, fun h3 => hba (h3.trans h2)⟩
      · intro h2
        exact ⟨x, hx, h2⟩
    have h2 : (univ.filter fun a => a ∉ s) = univ.filter fun a => x ≠ a := by
      apply filter_congr
      intro a _
      constructor
      · intro h3 h4
        rw [← h4] at h3
        exact h3 hx
      · intro h3 h4
        exact h ⟨a, h4, fun h5 => h3 h5.symm⟩
    rw [h1, h2, sum_ne]
    refine (min_le_right _ _).trans ?_
    linarith [mul_nonneg (add_nonneg zero_le_one hΓ) (sub_nonneg.mpr (h₀ x))]

/-- one value of `y`, at most two answers: the check pays the least that is possible -/
theorem check_le {f : A → ℝ} (hf : ∀ a, 0 ≤ f a) {Γ : ℝ} (hΓ : 1 ≤ Γ) {a₀ : A} (h₀ : ∀ b, f b ≤ f a₀)
    (two : ∀ a b c : A, a ≠ b → c = a ∨ c = b) {s : Finset A} (hs : ∀ a, a ∈ s ↔ ∀ b, f b ≤ Γ * f a) :
    ∑ a with (∃ b ∈ s, b ≠ a), f a + Γ * ∑ a with a ∉ s, f a ≤ min (∑ a, f a) ((1 + Γ) * (∑ a, f a - f a₀)) := by
  have ha₀ : a₀ ∈ s := (hs a₀).mpr fun b => (h₀ b).trans (le_mul_of_one_le_left (hf a₀) hΓ)
  by_cases h : ∃ a₁ ∈ s, a₁ ≠ a₀
  · -- both answers are accepted
    obtain ⟨a₁, ha₁, hne⟩ := h
    have h3 : (univ.filter fun a => a ∉ s) = ∅ := by
      apply filter_eq_empty_iff.mpr
      intro a _ h4
      rcases two a₁ a₀ a hne with h5 | h5
      · rw [h5] at h4
        exact h4 ha₁
      · rw [h5] at h4
        exact h4 ha₀
    have h4 : ∑ a with (∃ b ∈ s, b ≠ a), f a ≤ ∑ a, f a := sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun a _ _ => hf a
    have h5 : ∑ a, f a ≤ (1 + Γ) * (∑ a, f a - f a₀) := total_le_of_second hf (by linarith) hne ((hs a₁).mp ha₁ a₀)
    rw [h3, sum_empty, mul_zero, add_zero]
    exact le_min h4 (h4.trans h5)
  · -- only the likeliest one is
    have h3 : ∀ b ∈ s, b = a₀ := by
      intro b hb
      by_contra h4
      exact h ⟨b, hb, h4⟩
    have h4 : (univ.filter fun a => ∃ b ∈ s, b ≠ a) = univ.filter fun a => a₀ ≠ a := by
      apply filter_congr
      intro a _
      constructor
      · rintro ⟨b, hb, hba⟩
        rwa [h3 b hb] at hba
      · intro h5
        exact ⟨a₀, ha₀, h5⟩
    have h5 : (univ.filter fun a => a ∉ s) = univ.filter fun a => a₀ ≠ a := by
      apply filter_congr
      intro a _
      constructor
      · intro h6 h7
        rw [← h7] at h6
        exact h6 ha₀
      · intro h6 h7
        exact h6 (h3 a h7).symm
    have h6 : Γ * (∑ a, f a - f a₀) ≤ f a₀ := by
      by_cases h7 : ∃ a₁, a₁ ≠ a₀
      · obtain ⟨a₁, hne⟩ := h7
        have h8 : ∑ a, f a - f a₀ = f a₁ := by
          rw [← sum_ne]
          apply sum_eq_single_of_mem a₁ (mem_filter.mpr ⟨mem_univ _, hne.symm⟩)
          intro b hb hb1
          rcases two a₁ a₀ b hne with h9 | h9
          · exact absurd h9 hb1
          · exact absurd h9.symm (mem_filter.mp hb).2
        have h9 : ¬ ∀ b, f b ≤ Γ * f a₁ := fun h10 => hne (h3 a₁ ((hs a₁).mpr h10))
        push Not at h9
        obtain ⟨b, hb⟩ := h9
        rw [h8]
        exact hb.le.trans (h₀ b)
      · have h8 : ∑ a, f a - f a₀ = 0 := by
          rw [← sum_ne]
          apply sum_eq_zero
          intro a ha
          exact (h7 ⟨a, (mem_filter.mp ha).2.symm⟩).elim
        rw [h8, mul_zero]
        exact hf a₀
    rw [h4, h5, sum_ne]
    refine le_min ?_ (le_of_eq (by ring))
    linarith

/-- one value of `y`, any number of answers: accept everything, or only a likeliest answer, whichever costs less -/
theorem all_or_one_le {f : A → ℝ} (hf : ∀ a, 0 ≤ f a) {Γ : ℝ} {a₀ : A} {s : Finset A}
    (h₁ : ∑ a, f a ≤ (1 + Γ) * (∑ a, f a - f a₀) → s = univ) (h₂ : ¬ ∑ a, f a ≤ (1 + Γ) * (∑ a, f a - f a₀) → s = {a₀}) :
    ∑ a with (∃ b ∈ s, b ≠ a), f a + Γ * ∑ a with a ∉ s, f a ≤ min (∑ a, f a) ((1 + Γ) * (∑ a, f a - f a₀)) := by
  by_cases h : ∑ a, f a ≤ (1 + Γ) * (∑ a, f a - f a₀)
  · rw [min_eq_left h]
    have h3 : (univ.filter fun a => a ∉ s) = ∅ := by
      apply filter_eq_empty_iff.mpr
      intro a _ h4
      rw [h₁ h] at h4
      exact h4 (mem_univ a)
    rw [h3, sum_empty, mul_zero, add_zero]
    exact sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun a _ _ => hf a
  · rw [min_eq_right (not_le.mp h).le]
    have h4 : (univ.filter fun a => ∃ b ∈ s, b ≠ a) = univ.filter fun a => a₀ ≠ a := by
      apply filter_congr
      intro a _
      rw [h₂ h]
      constructor
      · rintro ⟨b, hb, hba⟩
        rwa [mem_singleton.mp hb] at hba
      · intro h5
        exact ⟨a₀, mem_singleton_self a₀, h5⟩
    have h5 : (univ.filter fun a => a ∉ s) = univ.filter fun a => a₀ ≠ a := by
      apply filter_congr
      intro a _
      rw [h₂ h, mem_singleton]
      exact ne_comm
    rw [h4, h5, sum_ne]
    exact le_of_eq (by ring)

open Classical in
/-- the rule "everything or one": all answers are accepted where that costs less, otherwise only a likeliest one -/
noncomputable def allOrOne (π : Y → A → ℝ) (Γ : ℝ) (best : Y → A) (y : Y) : Finset A :=
  if ∑ a, π y a ≤ (1 + Γ) * (∑ a, π y a - π y (best y)) then univ else {best y}

/-- **The best rule for any number of answers** accepts everything or one answer.  (Where two answers are accepted a liar wins anyway; to accept
the others, too, costs nothing and mends more.) -/
theorem allOrOne_is_best {π : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) {Γ : ℝ} (hΓ : 0 ≤ Γ) {best : Y → A} (hbest : ∀ y b, π y b ≤ π y (best y))
    {S : Y → Finset A} (hS : ∀ y, (S y).Nonempty) :
    liarError π (allOrOne π Γ best) + Γ * lockedError π (allOrOne π Γ best) ≤ liarError π S + Γ * lockedError π S := by
  unfold liarError lockedError
  rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  apply sum_le_sum
  intro y _
  exact (all_or_one_le (hπ y) (a₀ := best y) (fun h => ite_eq_left h) (fun h => ite_eq_right h)).trans (rule_ge (hπ y) hΓ (hbest y) (hS y))

/-- **Two answers: among all rules the check is the best one.**  `S₀` is the check with the factor `Γ`, `S` any rule that accepts at least one
answer everywhere: the liar's error plus `Γ` times the error that nobody can mend is never smaller than for the check. -/
theorem check_is_best_rule [Nonempty A] {π : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) {Γ : ℝ} (hΓ : 1 ≤ Γ)
    (two : ∀ a b c : A, a ≠ b → c = a ∨ c = b) {S₀ S : Y → Finset A} (hS₀ : ∀ y a, a ∈ S₀ y ↔ Accepted π Γ y a)
    (hS : ∀ y, (S y).Nonempty) : liarError π S₀ + Γ * lockedError π S₀ ≤ liarError π S + Γ * lockedError π S := by
  unfold liarError lockedError
  rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  apply sum_le_sum
  intro y _
  obtain ⟨a₀, _, h₀⟩ := exists_max_image univ (π y) univ_nonempty
  have h₁ : ∀ b, π y b ≤ π y a₀ := fun b => h₀ b (mem_univ b)
  exact (check_le (hπ y) hΓ h₁ two (hS₀ y)).trans (rule_ge (hπ y) (by linarith) h₁ (hS y))

/-- a decoder that is told the right answer reaches `liarError`: this is the largest error behind the rule -/
theorem exists_liar (π : Y → A → ℝ) {S : Y → Finset A} (hS : ∀ y, (S y).Nonempty) :
    ∃ out : Y → A → A, (∀ y a, out y a ∈ S y) ∧ ∑ y, ∑ a with out y a ≠ a, π y a = liarError π S := by
  have h : ∀ y a, ∃ x ∈ S y, (∃ b ∈ S y, b ≠ a) → x ≠ a := by
    intro y a
    by_cases h1 : ∃ b ∈ S y, b ≠ a
    · obtain ⟨b, hb, hne⟩ := h1
      exact ⟨b, hb, fun _ => hne⟩
    · obtain ⟨x, hx⟩ := hS y
      exact ⟨x, hx, fun h2 => absurd h2 h1⟩
  choose out h1 h2 using h
  refine ⟨out, h1, ?_⟩
  unfold liarError
  apply sum_congr rfl
  intro y _
  apply sum_congr _ fun _ _ => rfl
  apply filter_congr
  intro a _
  exact ⟨fun h3 => ⟨out y a, h1 y a, h3⟩, fun h3 => h2 y a h3⟩

/-- a decoder that is told the right answer and gives it whenever it may reaches `lockedError`: this is the least error behind the rule -/
theorem exists_honest (π : Y → A → ℝ) {S : Y → Finset A} (hS : ∀ y, (S y).Nonempty) :
    ∃ out : Y → A → A, (∀ y a, out y a ∈ S y) ∧ ∑ y, ∑ a with out y a ≠ a, π y a = lockedError π S := by
  have h : ∀ y a, ∃ x ∈ S y, a ∈ S y → x = a := by
    intro y a
    by_cases h1 : a ∈ S y
    · exact ⟨a, h1, fun _ => rfl⟩
    · obtain ⟨x, hx⟩ := hS y
      exact ⟨x, hx, fun h2 => absurd h2 h1⟩
  choose out h1 h2 using h
  refine ⟨out, h1, ?_⟩
  unfold lockedError
  apply sum_congr rfl
  intro y _
  apply sum_congr _ fun _ _ => rfl
  apply filter_congr
  intro a _
  constructor
  · intro h3 h4
    exact h3 (h2 y a h4)
  · intro h3 h4
    have h5 := h1 y a
    rw [h4] at h5
    exact h3 h5

/-- **The mean of the two errors.**  Two answers, any rule: what a liar can spoil and what nobody can mend are together at least twice the error
of the best decoder. -/
theorem two_optError_le [Nonempty A] {π : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) (two : ∀ a b c : A, a ≠ b → c = a ∨ c = b) {S : Y → Finset A}
    (hS : ∀ y, (S y).Nonempty) : 2 * optError π ≤ liarError π S + lockedError π S := by
  unfold liarError lockedError optError
  rw [mul_sum, ← sum_add_distrib]
  apply sum_le_sum
  intro y _
  obtain ⟨a₀, _, h₀⟩ := exists_mem_eq_sup' (univ_nonempty (α := A)) (π y)
  have h₁ : ∀ b, π y b ≤ π y a₀ := fun b => by
    rw [← h₀]
    exact le_sup' (π y) (mem_univ b)
  have h₂ := rule_ge (hπ y) zero_le_one h₁ (hS y)
  have h₃ : ∑ a, π y a - π y a₀ ≤ π y a₀ := by
    rw [← sum_ne]
    by_cases h₄ : ∃ a₁, a₁ ≠ a₀
    · obtain ⟨a₁, hne⟩ := h₄
      refine (le_of_eq ?_).trans (h₁ a₁)
      apply sum_eq_single_of_mem a₁ (mem_filter.mpr ⟨mem_univ _, hne.symm⟩)
      intro b hb hb1
      rcases two a₁ a₀ b hne with h₅ | h₅
      · exact absurd h₅ hb1
      · exact absurd h₅.symm (mem_filter.mp hb).2
    · rw [sum_eq_zero]
      · exact hπ y a₀
      · intro a ha
        exact (h₄ ⟨a, (mem_filter.mp ha).2.symm⟩).elim
  rw [h₀]
  rw [min_eq_right (by linarith), one_mul] at h₂
  linarith

end Rules

/-! ### Price, 5. The square root, for every code and without a limit

`overlap π` is the sum of `√(π y a π y b)` over all pairs of different answers: the overlap of Bhattacharyya. -/

section SquareRoot

variable {Y A : Type*} [Fintype Y] [Fintype A] [DecidableEq A]

noncomputable def overlap (π : Y → A → ℝ) : ℝ := ∑ y, ∑ a, ∑ b ∈ univ.erase a, Real.sqrt (π y a * π y b)

/-- every pair is counted twice -/
theorem two_mul_le_pairs (f : A → ℝ) (a₀ : A) :
    2 * ∑ a ∈ univ.erase a₀, Real.sqrt (f a₀ * f a) ≤ ∑ a, ∑ b ∈ univ.erase a, Real.sqrt (f a * f b) := by
  rw [← add_sum_erase univ (fun a => ∑ b ∈ univ.erase a, Real.sqrt (f a * f b)) (mem_univ a₀), two_mul]
  apply add_le_add le_rfl
  apply sum_le_sum
  intro a ha
  rw [mul_comm]
  exact single_le_sum (f := fun b => Real.sqrt (f a * f b)) (fun b _ => Real.sqrt_nonneg _)
    (mem_erase.mpr ⟨(ne_of_mem_erase ha).symm, mem_univ a₀⟩)

theorem le_sqrt_mul {x y : ℝ} (hx : 0 ≤ x) (h : x ≤ y) : x ≤ Real.sqrt (y * x) :=
  calc x = Real.sqrt (x * x) := (Real.sqrt_mul_self hx).symm
    _ ≤ Real.sqrt (y * x) := Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_right h hx)

/-- two answers with odds between one and `s ^ 2` -/
theorem add_le_mul_sqrt {x y s : ℝ} (hy : 0 ≤ y) (hs : 1 ≤ s) (h1 : y ≤ x) (h2 : x ≤ s ^ 2 * y) : x + y ≤ (s + 1 / s) * Real.sqrt (x * y) := by
  have hx : 0 ≤ x := hy.trans h1
  have hs0 : 0 < s := lt_of_lt_of_le one_pos hs
  rw [Real.sqrt_mul hx]
  have hu : Real.sqrt x * Real.sqrt x = x := Real.mul_self_sqrt hx
  have hv : Real.sqrt y * Real.sqrt y = y := Real.mul_self_sqrt hy
  have huv : Real.sqrt y ≤ Real.sqrt x := Real.sqrt_le_sqrt h1
  have hus : Real.sqrt x ≤ s * Real.sqrt y := by
    rw [← Real.sqrt_sq hs0.le, ← Real.sqrt_mul (sq_nonneg s)]
    exact Real.sqrt_le_sqrt h2
  have h3 : Real.sqrt y ≤ s * Real.sqrt x := huv.trans (le_mul_of_one_le_left (Real.sqrt_nonneg x) hs)
  have h4 : 0 ≤ (s * Real.sqrt y - Real.sqrt x) * (s * Real.sqrt x - Real.sqrt y) := mul_nonneg (sub_nonneg.mpr hus) (sub_nonneg.mpr h3)
  have h5 : s * (1 / s) = 1 := mul_one_div_cancel hs0.ne'
  have h6 : s * ((s + 1 / s) * (Real.sqrt x * Real.sqrt y)) = s ^ 2 * (Real.sqrt x * Real.sqrt y) + Real.sqrt x * Real.sqrt y := by
    linear_combination (Real.sqrt x * Real.sqrt y) * h5
  have h7 : (s * Real.sqrt y - Real.sqrt x) * (s * Real.sqrt x - Real.sqrt y) =
      s ^ 2 * (Real.sqrt x * Real.sqrt y) + Real.sqrt x * Real.sqrt y - s * (x + y) := by
    linear_combination (-s) * hu + (-s) * hv
  refine le_of_mul_le_mul_left ?_ hs0
  rw [h6]
  linarith

/-- **The square-root law for every code, every noise and every `Γ`.**  `S₀` is the check with the factor `Γ`.  The best decoder errs at most
`overlap / 2`, a liar behind the check at most `√Γ + 1 / √Γ` times that, and the errors that nobody can mend are at most `1 / √Γ` times that. -/
theorem sqrt_law [Nonempty A] {π : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) {Γ : ℝ} (hΓ : 1 ≤ Γ) {S₀ : Y → Finset A}
    (hS₀ : ∀ y a, a ∈ S₀ y ↔ Accepted π Γ y a) :
    optError π ≤ overlap π / 2 ∧ liarError π S₀ ≤ (Real.sqrt Γ + 1 / Real.sqrt Γ) * (overlap π / 2) ∧
      lockedError π S₀ ≤ 1 / Real.sqrt Γ * (overlap π / 2) := by
  have hΓ0 : 0 ≤ Γ := by linarith
  have hs : 1 ≤ Real.sqrt Γ := by
    have h := Real.sqrt_le_sqrt hΓ
    rwa [Real.sqrt_one] at h
  have hs0 : 0 < Real.sqrt Γ := lt_of_lt_of_le one_pos hs
  have hs1 : 1 ≤ Real.sqrt Γ + 1 / Real.sqrt Γ := by
    have := one_div_pos.mpr hs0
    linarith
  have hsq : Real.sqrt Γ ^ 2 = Γ := Real.sq_sqrt hΓ0
  -- one value of `y`: `X` is the sum of `√(π y a₀ π y a)` over the answers `a` other than the likeliest one, `a₀`
  have key : ∀ y, ∃ X : ℝ, X ≤ (∑ a, ∑ b ∈ univ.erase a, Real.sqrt (π y a * π y b)) / 2 ∧ ∑ a, π y a - univ.sup' univ_nonempty (π y) ≤ X ∧
      ∑ a with (∃ b ∈ S₀ y, b ≠ a), π y a ≤ (Real.sqrt Γ + 1 / Real.sqrt Γ) * X ∧ ∑ a with a ∉ S₀ y, π y a ≤ 1 / Real.sqrt Γ * X := by
    intro y
    obtain ⟨a₀, _, h₀⟩ := exists_mem_eq_sup' (univ_nonempty (α := A)) (π y)
    have h₁ : ∀ b, π y b ≤ π y a₀ := fun b => by
      rw [← h₀]
      exact le_sup' (π y) (mem_univ b)
    have hX0 : 0 ≤ ∑ a ∈ univ.erase a₀, Real.sqrt (π y a₀ * π y a) := sum_nonneg fun a _ => Real.sqrt_nonneg _
    have hrest : ∑ a, π y a - π y a₀ = ∑ a ∈ univ.erase a₀, π y a := by
      rw [← add_sum_erase univ (π y) (mem_univ a₀), add_sub_cancel_left]
    have h2 : ∑ a ∈ univ.erase a₀, π y a ≤ ∑ a ∈ univ.erase a₀, Real.sqrt (π y a₀ * π y a) :=
      sum_le_sum fun a _ => le_sqrt_mul (hπ y a) (h₁ a)
    refine ⟨∑ a ∈ univ.erase a₀, Real.sqrt (π y a₀ * π y a), ?_, ?_, ?_, ?_⟩
    · have := two_mul_le_pairs (π y) a₀
      linarith
    · rw [h₀, hrest]
      exact h2
    · by_cases h : ∃ a₁ ∈ S₀ y, a₁ ≠ a₀
      · obtain ⟨a₁, ha₁, hne⟩ := h
        have h3 : ∑ a with (∃ b ∈ S₀ y, b ≠ a), π y a ≤ ∑ a, π y a := sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun a _ _ => hπ y a
        refine h3.trans ?_
        have h4 : a₁ ∈ univ.erase a₀ := mem_erase.mpr ⟨hne, mem_univ a₁⟩
        have h5 : π y a₀ + π y a₁ ≤ (Real.sqrt Γ + 1 / Real.sqrt Γ) * Real.sqrt (π y a₀ * π y a₁) :=
          add_le_mul_sqrt (hπ y a₁) hs (h₁ a₁) (by rw [hsq]; exact (hS₀ y a₁).mp ha₁ a₀)
        have h6 : ∑ a ∈ (univ.erase a₀).erase a₁, π y a ≤
            (Real.sqrt Γ + 1 / Real.sqrt Γ) * ∑ a ∈ (univ.erase a₀).erase a₁, Real.sqrt (π y a₀ * π y a) := by
          refine (sum_le_sum fun a _ => le_sqrt_mul (hπ y a) (h₁ a)).trans ?_
          exact le_mul_of_one_le_left (sum_nonneg fun a _ => Real.sqrt_nonneg _) hs1
        rw [← add_sum_erase univ (π y) (mem_univ a₀), ← add_sum_erase (univ.erase a₀) (π y) h4,
          ← add_sum_erase (univ.erase a₀) (fun a => Real.sqrt (π y a₀ * π y a)) h4, mul_add]
        linarith
      · have h3 : ∑ a with (∃ b ∈ S₀ y, b ≠ a), π y a ≤ ∑ a ∈ univ.erase a₀, π y a := by
          apply sum_le_sum_of_subset_of_nonneg
          · intro a ha
            obtain ⟨b, hb, hba⟩ := (mem_filter.mp ha).2
            refine mem_erase.mpr ⟨fun h4 => h ⟨b, hb, fun h5 => hba (h5.trans h4.symm)⟩, mem_univ a⟩
          · intro a _ _
            exact hπ y a
        exact (h3.trans h2).trans (le_mul_of_one_le_left hX0 hs1)
    · have h3 : ∑ a with a ∉ S₀ y, π y a ≤ ∑ a with a ∉ S₀ y, 1 / Real.sqrt Γ * Real.sqrt (π y a₀ * π y a) := by
        apply sum_le_sum
        intro a ha
        have h4 : ¬ Accepted π Γ y a := fun h5 => (mem_filter.mp ha).2 ((hS₀ y a).mpr h5)
        unfold Accepted at h4
        push Not at h4
        obtain ⟨b, hb⟩ := h4
        have h5 : Γ * π y a * π y a ≤ π y a₀ * π y a := mul_le_mul_of_nonneg_right (hb.le.trans (h₁ b)) (hπ y a)
        have h6 : Real.sqrt Γ * π y a ≤ Real.sqrt (π y a₀ * π y a) := by
          rw [← Real.sqrt_sq (mul_nonneg hs0.le (hπ y a))]
          apply Real.sqrt_le_sqrt
          rw [mul_pow, hsq]
          exact (le_of_eq (by ring)).trans h5
        rw [one_div, inv_mul_eq_div, le_div_iff₀ hs0]
        linarith
      refine h3.trans ?_
      rw [← mul_sum]
      apply mul_le_mul_of_nonneg_left _ (one_div_pos.mpr hs0).le
      apply sum_le_sum_of_subset_of_nonneg
      · intro a ha
        refine mem_erase.mpr ⟨fun h4 => (mem_filter.mp ha).2 ?_, mem_univ a⟩
        rw [h4]
        exact (hS₀ y a₀).mpr fun b => (h₁ b).trans (le_mul_of_one_le_left (hπ y a₀) hΓ)
      · intro a _ _
        exact Real.sqrt_nonneg _
  choose X h1 h2 h3 h4 using key
  unfold optError liarError lockedError
  have hX : ∑ y, X y ≤ overlap π / 2 := by
    unfold overlap
    rw [sum_div]
    exact sum_le_sum fun y _ => h1 y
  refine ⟨(sum_le_sum fun y _ => h2 y).trans hX, ?_, ?_⟩
  · refine (sum_le_sum fun y _ => h3 y).trans ?_
    rw [← mul_sum]
    exact mul_le_mul_of_nonneg_left hX (by linarith)
  · refine (sum_le_sum fun y _ => h4 y).trans ?_
    rw [← mul_sum]
    exact mul_le_mul_of_nonneg_left hX (one_div_pos.mpr hs0).le

/-- the overlap is what the tilt of `mirror_half` leaves: the mean of `e ^ (-D / 2)`, added up over all shifts `c` -/
theorem overlap_eq [AddCommGroup A] {π : Y → A → ℝ} (hπ : ∀ y a, 0 < π y a) :
    overlap π = ∑ c ∈ univ.erase (0 : A), ∑ y, ∑ a, π y a * Real.exp (-logOdds π c y a / 2) := by
  have h1 : ∀ (c : A) (y : Y) (a : A), π y a * Real.exp (-logOdds π c y a / 2) = Real.sqrt (π y a * π y (a + c)) := by
    intro c y a
    have h2 : Real.exp (-logOdds π c y a / 2) = Real.sqrt (π y (a + c)) / Real.sqrt (π y a) := by
      unfold logOdds
      rw [Real.exp_half, ← Real.log_inv, inv_div, Real.exp_log (div_pos (hπ _ _) (hπ _ _)), Real.sqrt_div (hπ _ _).le]
    have h3 : 0 < Real.sqrt (π y a) := Real.sqrt_pos.mpr (hπ y a)
    have h4 : Real.sqrt (π y a) * Real.sqrt (π y a) = π y a := Real.mul_self_sqrt (hπ y a).le
    rw [h2, Real.sqrt_mul (hπ y a).le, mul_div_assoc', div_eq_iff h3.ne']
    linear_combination (-Real.sqrt (π y (a + c))) * h4
  unfold overlap
  symm
  rw [sum_comm]
  apply sum_congr rfl
  intro y _
  rw [sum_comm]
  apply sum_congr rfl
  intro a _
  apply sum_equiv (Equiv.addLeft a)
  · intro c
    simp
  · intro c _
    rw [h1]
    rfl

end SquareRoot

/-! ### Price, 6. Odds that are known only up to a factor

The check is made with the numbers `ρ` in the place of the probabilities `π`.  Outside of a set `bad` of values of `y` the odds of `ρ` are those
of `π` up to the factor `Δ`. -/

section Estimated

variable {Y A : Type*} [Fintype Y] [Fintype A] [DecidableEq A]

/-- the price at one value of `y` -/
theorem price_at [Nonempty A] {f : A → ℝ} (hf : ∀ a, 0 ≤ f a) {Γ : ℝ} (hΓ : 0 ≤ Γ) {out : A → A} (hout : ∀ a b, f b ≤ Γ * f (out a)) :
    ∑ a with out a ≠ a, f a ≤ (1 + Γ) * (∑ a, f a - univ.sup' univ_nonempty f) := by
  have h := price (Y := Unit) (π := fun _ => f) (fun _ => hf) hΓ (fun _ => out) (fun _ => hout)
  simpa only [optError, Fintype.sum_unique] using h

/-- **The price, if the odds are known up to the factor `Δ`**: `Γ * Δ` takes the place of `Γ`, and the shots in `bad` are added. -/
theorem price_estimated [Nonempty A] {π ρ : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) (hρ : ∀ y a, 0 < ρ y a) {Γ Δ : ℝ} (hΓ : 1 ≤ Γ) (hΔ : 0 ≤ Δ)
    {bad : Finset Y} (hgood : ∀ y, y ∉ bad → ∀ a b, π y b * ρ y a ≤ Δ * (π y a * ρ y b)) {best : Y → A}
    (hbest : ∀ y b, ρ y b ≤ ρ y (best y)) (X : Y → A → A) :
    ∑ y, ∑ a with checked ρ Γ best y (X y a) ≠ a, π y a ≤ (1 + Γ * Δ) * optError π + ∑ y ∈ bad, ∑ a, π y a := by
  classical
  have hΓΔ : 0 ≤ Γ * Δ := mul_nonneg (by linarith) hΔ
  have key : ∀ y, ∑ a with checked ρ Γ best y (X y a) ≠ a, π y a ≤
      (1 + Γ * Δ) * (∑ a, π y a - univ.sup' univ_nonempty (π y)) + if y ∈ bad then ∑ a, π y a else 0 := by
    intro y
    by_cases hy : y ∈ bad
    · rw [ite_eq_left hy]
      have h1 : ∑ a with checked ρ Γ best y (X y a) ≠ a, π y a ≤ ∑ a, π y a :=
        sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun a _ _ => hπ y a
      have h2 : 0 ≤ ∑ a, π y a - univ.sup' univ_nonempty (π y) :=
        sub_nonneg.mpr (sup'_le _ _ fun b _ => single_le_sum (fun a _ => hπ y a) (mem_univ b))
      have h3 := mul_nonneg (add_nonneg zero_le_one hΓΔ) h2
      linarith
    · rw [ite_eq_right hy, add_zero]
      apply price_at (hπ y) hΓΔ (out := fun a => checked ρ Γ best y (X y a))
      intro a b
      have h1 := hgood y hy (checked ρ Γ best y (X y a)) b
      have h2 := checked_accepted (fun y a => (hρ y a).le) hΓ hbest y (X y a) b
      have h3 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h2 (hπ y (checked ρ Γ best y (X y a)))) hΔ
      refine le_of_mul_le_mul_right ((h1.trans h3).trans (le_of_eq ?_)) (hρ y (checked ρ Γ best y (X y a)))
      ring
  refine (sum_le_sum fun y _ => key y).trans (le_of_eq ?_)
  rw [sum_add_distrib, ← mul_sum, sum_ite_mem, univ_inter]
  rfl

/-- **The check does no harm, if the odds are known up to the factor `Δ ≤ Γ`**, but for the shots in `bad` -/
theorem check_harmless_estimated {π ρ : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) (hρ : ∀ y a, 0 < ρ y a) {Γ Δ : ℝ} (hΔ : 0 < Δ) (hΓ : Δ ≤ Γ)
    {bad : Finset Y} (hgood : ∀ y, y ∉ bad → ∀ a b, π y b * ρ y a ≤ Δ * (π y a * ρ y b)) {best : Y → A}
    (hbest : ∀ y b, ρ y b ≤ ρ y (best y)) (X : Y → A) :
    ∑ y, ∑ a with checked ρ Γ best y (X y) ≠ a, π y a ≤ ∑ y, ∑ a with X y ≠ a, π y a + ∑ y ∈ bad, ∑ a, π y a := by
  classical
  have key : ∀ y, ∑ a with checked ρ Γ best y (X y) ≠ a, π y a ≤ ∑ a with X y ≠ a, π y a + if y ∈ bad then ∑ a, π y a else 0 := by
    intro y
    by_cases hy : y ∈ bad
    · rw [ite_eq_left hy]
      have h1 : ∑ a with checked ρ Γ best y (X y) ≠ a, π y a ≤ ∑ a, π y a :=
        sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun a _ _ => hπ y a
      have h2 : 0 ≤ ∑ a with X y ≠ a, π y a := sum_nonneg fun a _ => hπ y a
      linarith
    · rw [ite_eq_right hy, add_zero, sum_ne, sum_ne]
      have h : π y (X y) ≤ π y (checked ρ Γ best y (X y)) := by
        unfold checked
        split_ifs with h1
        · exact le_rfl
        · unfold Accepted at h1
          push Not at h1
          obtain ⟨b, hb⟩ := h1
          have h2 : Δ * ρ y (X y) ≤ ρ y (best y) := (mul_le_mul_of_nonneg_right hΓ (hρ y (X y)).le).trans (hb.le.trans (hbest y b))
          have h3 := (mul_le_mul_of_nonneg_left h2 (hπ y (X y))).trans (hgood y hy (best y) (X y))
          refine le_of_mul_le_mul_right (h3.trans (le_of_eq ?_)) (mul_pos hΔ (hρ y (X y)))
          ring
      linarith
  refine (sum_le_sum fun y _ => key y).trans (le_of_eq ?_)
  rw [sum_add_distrib, sum_ite_mem, univ_inter]

end Estimated

/-! ### Price, 7. The square-root law for codes of growing distance -/

section Root

open Filter Topology

variable {A : Type*} [AddCommGroup A] [Fintype A]

/-- the weight of the shots in which the right answer is at most `e ^ x` times as likely as the one that differs from it by `c` -/
noncomputable def oddsLaw {Y : Type*} [Fintype Y] (π : Y → A → ℝ) (c : A) (x : ℝ) : ℝ := ∑ y, ∑ a with logOdds π c y a ≤ x, π y a

theorem oddsLaw_eq {Y : Type*} [Fintype Y] (π : Y → A → ℝ) (c : A) (x : ℝ) :
    oddsLaw π c x = ∑ y, ∑ a, π y a * (if logOdds π c y a ≤ x then (1 : ℝ) else 0) := by
  unfold oddsLaw
  refine sum_congr rfl fun y _ => ?_
  rw [sum_filter]
  refine sum_congr rfl fun a _ => ?_
  split_ifs
  · rw [mul_one]
  · rw [mul_zero]

theorem oddsLaw_neg {Y : Type*} [Fintype Y] (two : ∀ a : A, a + a = 0) {π : Y → A → ℝ} (hπ : ∀ y a, 0 < π y a) (c : A) (x : ℝ) :
    oddsLaw π c (-x) = ∑ y, ∑ a, π y a * Real.exp (-logOdds π c y a) * (if x ≤ logOdds π c y a then (1 : ℝ) else 0) := by
  rw [← mirror two hπ c (fun t => if x ≤ t then (1 : ℝ) else 0), oddsLaw_eq]
  refine sum_congr rfl fun y _ => sum_congr rfl fun a _ => ?_
  have h : (logOdds π c y a ≤ -x) = (x ≤ -logOdds π c y a) := propext ⟨fun h => by linarith, fun h => by linarith⟩
  simp only [h]

/-- the window inequality from above: exact, for every law -/
theorem oddsLaw_window_le {Y : Type*} [Fintype Y] (two : ∀ a : A, a + a = 0) {π : Y → A → ℝ} (hπ : ∀ y a, 0 < π y a) (c : A) (x z : ℝ) :
    oddsLaw π c (-x) ≤ Real.exp (-x) * oddsLaw π c z + oddsLaw π c (-z) := by
  rw [oddsLaw_neg two hπ, oddsLaw_neg two hπ, oddsLaw_eq, mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun y _ => ?_
  rw [mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun a _ => ?_
  have h0 := (hπ y a).le
  have he := mul_nonneg h0 (Real.exp_pos (-logOdds π c y a)).le
  have hx := mul_nonneg (Real.exp_pos (-x)).le h0
  generalize logOdds π c y a = D at *
  by_cases h1 : x ≤ D
  · by_cases h2 : D ≤ z
    · have h3 := mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (neg_le_neg h1)) h0
      by_cases h4 : z ≤ D
      · simp only [h1, h2, h4, ite_true, mul_one]
        linarith
      · simp only [h1, h2, h4, ite_true, ite_false, mul_one, mul_zero, add_zero]
        linarith
    · have h4 : z ≤ D := (not_le.mp h2).le
      simp only [h1, h2, h4, ite_true, ite_false, mul_one, mul_zero, zero_add]
      exact le_rfl
  · by_cases h2 : D ≤ z <;> by_cases h4 : z ≤ D <;> simp only [h1, h2, h4, ite_true, ite_false, mul_one, mul_zero, zero_add, add_zero] <;> linarith

/-- the window inequality from below: exact, for every law -/
theorem oddsLaw_le_window {Y : Type*} [Fintype Y] (two : ∀ a : A, a + a = 0) {π : Y → A → ℝ} (hπ : ∀ y a, 0 < π y a) (c : A) (x z : ℝ) :
    oddsLaw π c z ≤ Real.exp z * oddsLaw π c (-x) + oddsLaw π c x := by
  rw [oddsLaw_neg two hπ, oddsLaw_eq, oddsLaw_eq, mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun y _ => ?_
  rw [mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun a _ => ?_
  have h0 := (hπ y a).le
  have h3 : π y a * 1 ≤ π y a * (Real.exp z * Real.exp (-logOdds π c y a)) ∨ z < logOdds π c y a := by
    by_cases h : logOdds π c y a ≤ z
    · refine Or.inl (mul_le_mul_of_nonneg_left ?_ h0)
      rw [← Real.exp_add]
      exact Real.one_le_exp (by linarith)
    · exact Or.inr (not_le.mp h)
  have he : 0 ≤ Real.exp z * (π y a * Real.exp (-logOdds π c y a)) :=
    mul_nonneg (Real.exp_pos _).le (mul_nonneg h0 (Real.exp_pos _).le)
  generalize logOdds π c y a = D at *
  by_cases h2 : D ≤ z
  · rcases h3 with h3 | h3
    · by_cases h1 : x ≤ D
      · by_cases h4 : D ≤ x <;> simp only [h1, h2, h4, ite_true, ite_false, mul_one, mul_zero, add_zero] <;> linarith
      · have h4 : D ≤ x := (not_le.mp h1).le
        simp only [h1, h2, h4, ite_true, ite_false, mul_one, mul_zero, zero_add]
        exact le_rfl
    · exact absurd h2 (not_le.mpr h3)
  · by_cases h1 : x ≤ D <;> by_cases h4 : D ≤ x <;> simp only [h1, h2, h4, ite_true, ite_false, mul_one, mul_zero, zero_add, add_zero] <;> linarith

/-- odds against the right answer are errors of the best decoder -/
theorem oddsLaw_le_optError {Y : Type*} [Fintype Y] {π : Y → A → ℝ} (hπ : ∀ y a, 0 < π y a) (c : A) {x : ℝ} (hx : x < 0) :
    oddsLaw π c x ≤ optError π := by
  classical
  unfold oddsLaw optError
  refine sum_le_sum fun y _ => ?_
  obtain ⟨a₀, _, h₀⟩ := exists_mem_eq_sup' (univ_nonempty (α := A)) (π y)
  rw [h₀, ← sum_ne (π y) a₀]
  refine sum_le_sum_of_subset_of_nonneg ?_ fun a _ _ => (hπ y a).le
  intro a ha
  refine mem_filter.mpr ⟨mem_univ a, ?_⟩
  rintro rfl
  have h1 := (mem_filter.mp ha).2
  have h2 : π y (a₀ + c) ≤ π y a₀ := by
    rw [← h₀]
    exact le_sup' (π y) (mem_univ _)
  have h3 : 0 ≤ logOdds π c y a₀ := Real.log_nonneg ((one_le_div (hπ _ _)).mpr h2)
  linarith

/-- a liar needs some answer with odds of at most `e ^ g` against it -/
theorem liarError_le_oddsLaw [DecidableEq A] {Y : Type*} [Fintype Y] {π : Y → A → ℝ} (hπ : ∀ y a, 0 < π y a) {g : ℝ} {S : Y → Finset A}
    (hS : ∀ y a, a ∈ S y ↔ Accepted π (Real.exp g) y a) : liarError π S ≤ ∑ c ∈ univ.erase (0 : A), oddsLaw π c g := by
  have key : ∀ y a, (if ∃ b ∈ S y, b ≠ a then π y a else 0) ≤ ∑ c ∈ univ.erase (0 : A), if logOdds π c y a ≤ g then π y a else 0 := by
    intro y a
    have h0 : ∀ c ∈ univ.erase (0 : A), 0 ≤ if logOdds π c y a ≤ g then π y a else 0 := by
      intro c _
      split_ifs
      · exact (hπ y a).le
      · exact le_rfl
    by_cases h : ∃ b ∈ S y, b ≠ a
    · rw [ite_eq_left h]
      obtain ⟨b, hb, hne⟩ := h
      have h2 : logOdds π (b - a) y a ≤ g := by
        unfold logOdds
        rw [add_sub_cancel, Real.log_le_iff_le_exp (div_pos (hπ _ _) (hπ _ _)), div_le_iff₀ (hπ _ _)]
        exact (hS y b).mp hb a
      have h3 := single_le_sum h0 (mem_erase.mpr ⟨sub_ne_zero.mpr hne, mem_univ (b - a)⟩)
      rwa [ite_eq_left h2] at h3
    · rw [ite_eq_right h]
      exact sum_nonneg h0
  calc liarError π S = ∑ y, ∑ a, (if ∃ b ∈ S y, b ≠ a then π y a else 0) := by unfold liarError; simp only [sum_filter]
    _ ≤ ∑ y, ∑ a, ∑ c ∈ univ.erase (0 : A), (if logOdds π c y a ≤ g then π y a else 0) :=
        sum_le_sum fun y _ => sum_le_sum fun a _ => key y a
    _ = ∑ y, ∑ c ∈ univ.erase (0 : A), ∑ a, (if logOdds π c y a ≤ g then π y a else 0) := sum_congr rfl fun y _ => sum_comm
    _ = ∑ c ∈ univ.erase (0 : A), ∑ y, ∑ a, (if logOdds π c y a ≤ g then π y a else 0) := sum_comm
    _ = ∑ c ∈ univ.erase (0 : A), oddsLaw π c g := by unfold oddsLaw; simp only [sum_filter]

/-- an answer that is right and not accepted has odds of `e ^ g` or more against it -/
theorem lockedError_le_oddsLaw [DecidableEq A] {Y : Type*} [Fintype Y] {π : Y → A → ℝ} (hπ : ∀ y a, 0 < π y a) {g : ℝ} (hg : 0 ≤ g)
    {S : Y → Finset A} (hS : ∀ y a, a ∈ S y ↔ Accepted π (Real.exp g) y a) :
    lockedError π S ≤ ∑ c ∈ univ.erase (0 : A), oddsLaw π c (-g) := by
  have key : ∀ y a, (if a ∉ S y then π y a else 0) ≤ ∑ c ∈ univ.erase (0 : A), if logOdds π c y a ≤ -g then π y a else 0 := by
    intro y a
    have h0 : ∀ c ∈ univ.erase (0 : A), 0 ≤ if logOdds π c y a ≤ -g then π y a else 0 := by
      intro c _
      split_ifs
      · exact (hπ y a).le
      · exact le_rfl
    by_cases h : a ∉ S y
    · rw [ite_eq_left h]
      have h1 : ¬ Accepted π (Real.exp g) y a := fun h1 => h ((hS y a).mpr h1)
      unfold Accepted at h1
      push Not at h1
      obtain ⟨b, hb⟩ := h1
      have hne : b ≠ a := by
        rintro rfl
        have h2 := mul_le_mul_of_nonneg_right (Real.one_le_exp hg) (hπ y b).le
        linarith
      have h2 : logOdds π (b - a) y a ≤ -g := by
        unfold logOdds
        rw [add_sub_cancel, Real.log_le_iff_le_exp (div_pos (hπ _ _) (hπ _ _)), div_le_iff₀ (hπ _ _), Real.exp_neg, inv_mul_eq_div,
          le_div_iff₀ (Real.exp_pos g), mul_comm]
        exact hb.le
      have h3 := single_le_sum h0 (mem_erase.mpr ⟨sub_ne_zero.mpr hne, mem_univ (b - a)⟩)
      rwa [ite_eq_left h2] at h3
    · rw [ite_eq_right h]
      exact sum_nonneg h0
  calc lockedError π S = ∑ y, ∑ a, (if a ∉ S y then π y a else 0) := by unfold lockedError; simp only [sum_filter]
    _ ≤ ∑ y, ∑ a, ∑ c ∈ univ.erase (0 : A), (if logOdds π c y a ≤ -g then π y a else 0) :=
        sum_le_sum fun y _ => sum_le_sum fun a _ => key y a
    _ = ∑ y, ∑ c ∈ univ.erase (0 : A), ∑ a, (if logOdds π c y a ≤ -g then π y a else 0) := sum_congr rfl fun y _ => sum_comm
    _ = ∑ c ∈ univ.erase (0 : A), ∑ y, ∑ a, (if logOdds π c y a ≤ -g then π y a else 0) := sum_comm
    _ = ∑ c ∈ univ.erase (0 : A), oddsLaw π c (-g) := by unfold oddsLaw; simp only [sum_filter]

/-- `F d = e ^ (-r d + o(d))` -/
def HasRate (F : ℕ → ℝ) (r : ℝ) : Prop :=
  ∀ ε > 0, ∀ᶠ d : ℕ in atTop, Real.exp (-((r + ε) * d)) ≤ F d ∧ F d ≤ Real.exp (-((r - ε) * d))

theorem eventually_lt_exp {η : ℝ} (hη : 0 < η) (K : ℝ) : ∀ᶠ d : ℕ in atTop, K < Real.exp (η * d) :=
  (Real.tendsto_exp_atTop.comp (tendsto_natCast_atTop_atTop.const_mul_atTop hη)).eventually_gt_atTop K

/-- a sum of two exponentials: what is on the left cannot be larger than the larger one on the right -/
theorem HasRate.ge {F G H : ℕ → ℝ} {f g k x : ℝ} (hF : HasRate F f) (hG : HasRate G g) (hH : HasRate H k)
    (h : ∀ d : ℕ, F d ≤ Real.exp (-(x * d)) * G d + H d) (hfk : f < k) : x + g ≤ f := by
  by_contra hlt
  push Not at hlt
  obtain ⟨η, hη, h1, h2⟩ : ∃ η > 0, f + 4 * η ≤ x + g ∧ f + 4 * η ≤ k := by
    refine ⟨min (x + g - f) (k - f) / 4, ?_, ?_, ?_⟩
    · have := lt_min (sub_pos.mpr hlt) (sub_pos.mpr hfk)
      linarith
    · have := min_le_left (x + g - f) (k - f)
      linarith
    · have := min_le_right (x + g - f) (k - f)
      linarith
  obtain ⟨d, hd1, hd2, hd3, hd4⟩ := ((hF η hη).and ((hG η hη).and ((hH η hη).and (eventually_lt_exp (η := 2 * η) (by linarith) 2)))).exists
  have hd0 : (0 : ℝ) ≤ d := Nat.cast_nonneg d
  have h3 : Real.exp (-(x * d)) * G d ≤ Real.exp (-((f + 3 * η) * d)) := by
    refine (mul_le_mul_of_nonneg_left hd2.2 (Real.exp_pos _).le).trans ?_
    rw [← Real.exp_add]
    refine Real.exp_le_exp.mpr ?_
    have := mul_le_mul_of_nonneg_right h1 hd0
    linarith
  have h4 : H d ≤ Real.exp (-((f + 3 * η) * d)) := by
    refine hd3.2.trans (Real.exp_le_exp.mpr ?_)
    have := mul_le_mul_of_nonneg_right h2 hd0
    linarith
  have h5 : Real.exp (-((f + η) * d)) = Real.exp (2 * η * d) * Real.exp (-((f + 3 * η) * d)) := by
    rw [← Real.exp_add]
    congr 1
    ring
  have h6 := mul_lt_mul_of_pos_right hd4 (Real.exp_pos (-((f + 3 * η) * d)))
  have h7 := h d
  have h8 := hd1.1
  rw [h5] at h8
  linarith

/-- **The rates have the symmetry of the mirror, exactly**: `I (-x) = I x + x`.  It is enough that the rate is strictly decreasing on both sides
of zero. -/
theorem rate_symmetric {F : ℕ → ℝ → ℝ} {I : ℝ → ℝ} {x₀ : ℝ} (hU : ∀ d x z, F d (-x) ≤ Real.exp (-x) * F d z + F d (-z))
    (hL : ∀ d x z, F d z ≤ Real.exp z * F d (-x) + F d x) (hrate : ∀ x ∈ Set.Icc (-x₀) x₀, HasRate (fun d => F d (x * d)) (I x))
    (hanti : StrictAntiOn I (Set.Icc (-x₀) x₀)) {x : ℝ} (hx0 : 0 ≤ x) (hx : x < x₀) (hcont : ContinuousAt I x) : I (-x) = I x + x := by
  have key : ∀ z ∈ Set.Ioo x x₀, x + I z ≤ I (-x) ∧ I (-x) ≤ z + I z := by
    rintro z ⟨h1, h2⟩
    have mx : x ∈ Set.Icc (-x₀) x₀ := ⟨by linarith, hx.le⟩
    have mz : z ∈ Set.Icc (-x₀) x₀ := ⟨by linarith, h2.le⟩
    have mx' : -x ∈ Set.Icc (-x₀) x₀ := ⟨by linarith, by linarith⟩
    have mz' : -z ∈ Set.Icc (-x₀) x₀ := ⟨by linarith, by linarith⟩
    constructor
    · refine (hrate _ mx').ge (hrate _ mz) (hrate _ mz') (fun d => ?_) (hanti mz' mx' (by linarith))
      simpa only [neg_mul] using hU d (x * d) (z * d)
    · have h3 : -z + I (-x) ≤ I z := by
        refine (hrate _ mz).ge (hrate _ mx') (hrate _ mx) (fun d => ?_) (hanti mx mz h1)
        simpa only [neg_mul, neg_neg] using hL d (x * d) (z * d)
      linarith
  have hmem : ∀ᶠ z in 𝓝[>] x, z ∈ Set.Ioo x x₀ := Ioo_mem_nhdsGT hx
  have hI : Tendsto I (𝓝[>] x) (𝓝 (I x)) := hcont.tendsto.mono_left nhdsWithin_le_nhds
  have hid : Tendsto (fun z : ℝ => z) (𝓝[>] x) (𝓝 x) := tendsto_id.mono_left nhdsWithin_le_nhds
  have h1 : x + I x ≤ I (-x) := le_of_tendsto (tendsto_const_nhds.add hI) (hmem.mono fun z hz => (key z hz).1)
  have h2 : I (-x) ≤ x + I x := ge_of_tendsto (hid.add hI) (hmem.mono fun z hz => (key z hz).2)
  linarith

/-- the bounds of the square-root law for the rates -/
theorem rate_half {I : ℝ → ℝ} {x₀ x : ℝ} (hconv : ConvexOn ℝ (Set.Icc (-x₀) x₀) I) (hx0 : 0 ≤ x) (hx : x < x₀) (hsymm : I (-x) = I x + x) :
    I 0 - x / 2 ≤ I x ∧ I 0 + x / 2 ≤ I (-x) := by
  have h := hconv.2 (show -x ∈ Set.Icc (-x₀) x₀ from ⟨by linarith, by linarith⟩) (show x ∈ Set.Icc (-x₀) x₀ from ⟨by linarith, hx.le⟩)
    (show (0 : ℝ) ≤ 1 / 2 by norm_num) (show (0 : ℝ) ≤ 1 / 2 by norm_num) (show (1 / 2 : ℝ) + 1 / 2 = 1 by norm_num)
  have h1 : (1 / 2 : ℝ) • (-x) + (1 / 2 : ℝ) • x = 0 := by
    simp only [smul_eq_mul]
    ring
  rw [h1] at h
  simp only [smul_eq_mul] at h
  constructor <;> linarith

/-- the slope at zero -/
theorem rate_slope {I : ℝ → ℝ} {x₀ s : ℝ} (hx₀ : 0 < x₀) (hsymm : ∀ x, 0 ≤ x → x < x₀ → I (-x) = I x + x) (hs : HasDerivAt I s 0) : s = -(1 / 2) := by
  have h1 : HasDerivAt (fun x => I (-x)) (s * -1) 0 := by
    have h2 : HasDerivAt I s (-0) := by rwa [neg_zero]
    exact h2.comp (0 : ℝ) (hasDerivAt_neg 0)
  have h2 : HasDerivAt (fun x => I x + x) (s + 1) 0 := hs.add (hasDerivAt_id 0)
  have h3 : (fun x => I (-x)) =ᶠ[𝓝 0] fun x => I x + x := by
    filter_upwards [Ioo_mem_nhds (neg_lt_zero.mpr hx₀) hx₀] with x hx
    rcases le_total 0 x with h | h
    · exact hsymm x h hx.2
    · have h4 := hsymm (-x) (by linarith) (by linarith [hx.1])
      rw [neg_neg] at h4
      linarith
  have h4 := (h1.congr_of_eventuallyEq h3.symm).unique h2
  linarith

/-- **The square-root law** (every code, every noise, any number of answers).  If the odds of every wrong answer have a rate function that is convex and
strictly decreasing and continuous on `[-x₀, x₀]`, then with the margin `γ d`, `0 ≤ γ < x₀`, a liar errs at most `e ^ (γ d / 2 + o(d))` times as often as the best
decoder, and what nobody can mend is at most `e ^ (-γ d / 2 + o(d))` times as frequent. -/
theorem square_root_law [DecidableEq A] (two : ∀ a : A, a + a = 0) {Y : ℕ → Type*} [∀ d, Fintype (Y d)] {π : ∀ d, Y d → A → ℝ}
    (hπ : ∀ d y a, 0 < π d y a) {I : A → ℝ → ℝ} {x₀ : ℝ}
    (hrate : ∀ c ≠ 0, ∀ x ∈ Set.Icc (-x₀) x₀, HasRate (fun d => oddsLaw (π d) c (x * d)) (I c x))
    (hanti : ∀ c ≠ 0, StrictAntiOn (I c) (Set.Icc (-x₀) x₀)) (hconv : ∀ c ≠ 0, ConvexOn ℝ (Set.Icc (-x₀) x₀) (I c))
    (hcon : ∀ c ≠ 0, ContinuousOn (I c) (Set.Icc (-x₀) x₀))
    {γ : ℝ} (hγ0 : 0 ≤ γ) (hγ : γ < x₀) {S : ∀ d, Y d → Finset A} (hS : ∀ d y a, a ∈ S d y ↔ Accepted (π d) (Real.exp (γ * d)) y a)
    {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ d : ℕ in atTop, liarError (π d) (S d) ≤ Real.exp ((γ / 2 + ε) * d) * optError (π d) ∧
      lockedError (π d) (S d) ≤ Real.exp ((-(γ / 2) + ε) * d) * optError (π d) := by
  have hx₀ : 0 < x₀ := by linarith
  have hcont : ∀ c ≠ 0, ∀ x ∈ Set.Ioo (-x₀) x₀, ContinuousAt (I c) x := by
    intro c hc x hx
    exact (hcon c hc).continuousAt (Icc_mem_nhds hx.1 hx.2)
  have hsymm : ∀ c ≠ 0, ∀ x, 0 ≤ x → x < x₀ → I c (-x) = I c x + x := fun c hc x h0 h1 =>
    rate_symmetric (F := fun d x => oddsLaw (π d) c x) (fun d x z => oddsLaw_window_le two (hπ d) c x z) (fun d x z => oddsLaw_le_window two (hπ d) c x z)
      (hrate c hc) (hanti c hc) h0 h1 (hcont c hc x ⟨by linarith, h1⟩)
  -- one wrong answer at a time
  have hone : ∀ c : A, ∀ᶠ d : ℕ in atTop, c ≠ 0 → oddsLaw (π d) c (γ * d) ≤ Real.exp ((γ / 2 + 3 * (ε / 4)) * d) * optError (π d) ∧
      oddsLaw (π d) c (-(γ * d)) ≤ Real.exp ((-(γ / 2) + 3 * (ε / 4)) * d) * optError (π d) := by
    intro c
    by_cases hc : c = 0
    · exact Eventually.of_forall fun d h => absurd hc h
    have hη : 0 < ε / 4 := by linarith
    obtain ⟨h1, h2⟩ := rate_half (hconv c hc) hγ0 hγ (hsymm c hc γ hγ0 hγ)
    -- a point a little below zero whose rate is nearly that at zero
    obtain ⟨δ, hδ0, hδ1, hδ2⟩ : ∃ δ > 0, δ ≤ x₀ ∧ I c (-δ) ≤ I c 0 + ε / 4 := by
      have h3 : Tendsto (fun z => I c (-z)) (𝓝[>] 0) (𝓝 (I c 0)) := by
        have h4 : ContinuousAt (I c) (-0) := by
          rw [neg_zero]
          exact hcont c hc 0 ⟨by linarith, hx₀⟩
        have h5 := (h4.comp continuous_neg.continuousAt).tendsto
        rw [Function.comp_apply, neg_zero] at h5
        exact h5.mono_left nhdsWithin_le_nhds
      have h4 : ∀ᶠ z in 𝓝[>] (0 : ℝ), I c (-z) < I c 0 + ε / 4 := h3.eventually_lt_const (by linarith)
      have h5 : ∀ᶠ z in 𝓝[>] (0 : ℝ), z ∈ Set.Ioo 0 x₀ := Ioo_mem_nhdsGT hx₀
      obtain ⟨δ, h6, h7⟩ := (h4.and h5).exists
      exact ⟨δ, h7.1, h7.2.le, h6.le⟩
    have r1 := hrate c hc γ ⟨by linarith, hγ.le⟩ (ε / 4) hη
    have r2 := hrate c hc (-γ) ⟨by linarith, by linarith⟩ (ε / 4) hη
    have r3 := hrate c hc (-δ) ⟨by linarith, by linarith⟩ (ε / 4) hη
    filter_upwards [r1, r2, r3, eventually_gt_atTop 0] with d hd1 hd2 hd3 hd4 _
    have hd0 : (0 : ℝ) < d := Nat.cast_pos.mpr hd4
    have h6 : Real.exp (-((I c 0 + ε / 2) * d)) ≤ optError (π d) := by
      refine le_trans (Real.exp_le_exp.mpr ?_) (hd3.1.trans (oddsLaw_le_optError (hπ d) c ?_))
      · have := mul_le_mul_of_nonneg_right hδ2 hd0.le
        linarith
      · have := mul_pos hδ0 hd0
        linarith
    constructor
    · refine hd1.2.trans (le_trans ?_ (mul_le_mul_of_nonneg_left h6 (Real.exp_pos _).le))
      rw [← Real.exp_add]
      refine Real.exp_le_exp.mpr ?_
      have := mul_le_mul_of_nonneg_right h1 hd0.le
      linarith
    · have h7 := hd2.2
      rw [neg_mul] at h7
      refine h7.trans (le_trans ?_ (mul_le_mul_of_nonneg_left h6 (Real.exp_pos _).le))
      rw [← Real.exp_add]
      refine Real.exp_le_exp.mpr ?_
      have := mul_le_mul_of_nonneg_right h2 hd0.le
      linarith
  filter_upwards [eventually_all.mpr hone, eventually_lt_exp (η := ε / 4) (by linarith) (Fintype.card A)] with d hd hcard
  have hopt : 0 ≤ optError (π d) := by
    unfold optError
    refine sum_nonneg fun y _ => ?_
    obtain ⟨a₀, _, h₀⟩ := exists_mem_eq_sup' (univ_nonempty (α := A)) (π d y)
    rw [h₀, sub_nonneg]
    exact single_le_sum (fun a _ => (hπ d y a).le) (mem_univ a₀)
  have hall : ∀ r : ℝ, ((univ.erase (0 : A)).card : ℝ) * (Real.exp ((r + 3 * (ε / 4)) * d) * optError (π d)) ≤ Real.exp ((r + ε) * d) * optError (π d) := by
    intro r
    rw [← mul_assoc]
    refine mul_le_mul_of_nonneg_right ?_ hopt
    have h1 : ((univ.erase (0 : A)).card : ℝ) ≤ Real.exp (ε / 4 * d) := by
      refine le_trans (Nat.cast_le.mpr ?_) hcard.le
      exact card_le_univ _
    refine (mul_le_mul_of_nonneg_right h1 (Real.exp_pos _).le).trans (le_of_eq ?_)
    rw [← Real.exp_add]
    congr 1
    ring
  have hg : 0 ≤ γ * d := mul_nonneg hγ0 (Nat.cast_nonneg d)
  constructor
  · refine (liarError_le_oddsLaw (hπ d) (hS d)).trans ((sum_le_card_nsmul _ _ _ fun c hc => (hd c (mem_erase.mp hc).1).1).trans ?_)
    rw [nsmul_eq_mul]
    exact hall _
  · refine (lockedError_le_oddsLaw (hπ d) hg (hS d)).trans ((sum_le_card_nsmul _ _ _ fun c hc => (hd c (mem_erase.mp hc).1).2).trans ?_)
    rw [nsmul_eq_mul]
    exact hall _

end Root

/-! ### Price, 8. The frontier -/

section Frontier

variable {Y A : Type*} [Fintype Y] [Fintype A] [DecidableEq A]

theorem lockedError_nonneg {π : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) (S : Y → Finset A) : 0 ≤ lockedError π S :=
  sum_nonneg fun y _ => sum_nonneg fun a _ => hπ y a

/-- the least error behind a rule that always accepts something is at most the largest one -/
theorem lockedError_le_liarError {π : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) {S : Y → Finset A} (hS : ∀ y, (S y).Nonempty) :
    lockedError π S ≤ liarError π S := by
  unfold liarError lockedError
  refine sum_le_sum fun y _ => sum_le_sum_of_subset_of_nonneg ?_ fun a _ _ => hπ y a
  intro a ha
  obtain ⟨b, hb⟩ := hS y
  exact mem_filter.mpr ⟨mem_univ a, b, hb, fun h => (mem_filter.mp ha).2 (h ▸ hb)⟩

/-- **The rate of exchange between the two errors is the factor of the check** (two answers): a wider check costs between `Γ` and `Γ'` times what it
mends. -/
theorem exchange [Nonempty A] {π : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) (two : ∀ a b c : A, a ≠ b → c = a ∨ c = b) {Γ Γ' : ℝ} (hΓ : 1 ≤ Γ)
    (hΓ' : 1 ≤ Γ') {S S' : Y → Finset A} (hS : ∀ y a, a ∈ S y ↔ Accepted π Γ y a) (hS' : ∀ y a, a ∈ S' y ↔ Accepted π Γ' y a) :
    Γ * (lockedError π S - lockedError π S') ≤ liarError π S' - liarError π S ∧
      liarError π S' - liarError π S ≤ Γ' * (lockedError π S - lockedError π S') := by
  have hne : ∀ {Δ : ℝ} {T : Y → Finset A}, 1 ≤ Δ → (∀ y a, a ∈ T y ↔ Accepted π Δ y a) → ∀ y, (T y).Nonempty := by
    intro Δ T hΔ hT y
    obtain ⟨a₀, _, h₀⟩ := exists_max_image univ (π y) univ_nonempty
    exact ⟨a₀, (hT y a₀).mpr fun b => (h₀ b (mem_univ b)).trans (le_mul_of_one_le_left (hπ y a₀) hΔ)⟩
  have h1 := check_is_best_rule hπ hΓ two hS (hne hΓ' hS')
  have h2 := check_is_best_rule hπ hΓ' two hS' (hne hΓ hS)
  constructor <;> linarith

/-- **No other rule does better** (two answers, exact, without a limit).  If the check pays at least `2 (1 - η) √Γ` times the error of the best decoder
for all factors up to `K ^ 2`, then for every rule whose liar errs at most `K` times as often as the best decoder the product of the two errors is at
least `(1 - 2 η)` times the square of the error of the best decoder. -/
theorem frontier [Nonempty A] {π : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) (two : ∀ a b c : A, a ≠ b → c = a ∨ c = b) {S₀ : ℝ → Y → Finset A}
    (hS₀ : ∀ Γ y a, a ∈ S₀ Γ y ↔ Accepted π Γ y a) {K η : ℝ} (hK : 1 ≤ K)
    (hlaw : ∀ Γ, 1 ≤ Γ → Γ ≤ K ^ 2 → 2 * (1 - η) * Real.sqrt Γ * optError π ≤ liarError π (S₀ Γ) + Γ * lockedError π (S₀ Γ))
    {S : Y → Finset A} (hS : ∀ y, (S y).Nonempty) (hW : liarError π S ≤ K * optError π) :
    (1 - 2 * η) * optError π ^ 2 ≤ liarError π S * lockedError π S := by
  have key : ∀ Γ, 1 ≤ Γ → Γ ≤ K ^ 2 → 2 * (1 - η) * Real.sqrt Γ * optError π ≤ liarError π S + Γ * lockedError π S := fun Γ h1 h2 =>
    (hlaw Γ h1 h2).trans (check_is_best_rule hπ h1 two (hS₀ Γ) hS)
  have hB0 := lockedError_nonneg hπ S
  have hBW := lockedError_le_liarError hπ hS
  have hK0 : 0 < K := by linarith
  generalize liarError π S = W at *
  generalize lockedError π S = B at *
  generalize optError π = P at *
  have hP0 : 0 ≤ P := by
    by_contra h
    push Not at h
    have := mul_neg_of_pos_of_neg hK0 h
    linarith
  rcases hP0.eq_or_lt with h0 | hP
  · rw [← h0]
    have := mul_nonneg (hB0.trans hBW) hB0
    linarith
  rcases le_or_gt P (K * B) with h | h
  · -- the factor `W / B`
    have hB : 0 < B := by
      by_contra h1
      have h2 : B = 0 := le_antisymm (not_lt.mp h1) hB0
      rw [h2, mul_zero] at h
      linarith
    have hW0 : 0 < W := lt_of_lt_of_le hB hBW
    have h1 : 1 ≤ W / B := (one_le_div hB).mpr hBW
    have h2 : W / B ≤ K ^ 2 := by
      rw [div_le_iff₀ hB]
      have := mul_le_mul_of_nonneg_left h hK0.le
      linarith
    have h3 := key (W / B) h1 h2
    rw [div_mul_cancel₀ _ hB.ne'] at h3
    rcases le_or_gt (1 - η) 0 with h4 | h4
    · have h5 : (1 - 2 * η) * P ^ 2 ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (by linarith) (sq_nonneg P)
      exact h5.trans (mul_nonneg hW0.le hB0)
    · have h5 : (1 - η) * Real.sqrt (W / B) * P ≤ W := by linarith
      have h6 : ((1 - η) * Real.sqrt (W / B) * P) ^ 2 ≤ W ^ 2 :=
        pow_le_pow_left₀ (mul_nonneg (mul_nonneg h4.le (Real.sqrt_nonneg _)) hP.le) h5 2
      have h7 : ((1 - η) * Real.sqrt (W / B) * P) ^ 2 = (1 - η) ^ 2 * P ^ 2 / B * W := by
        rw [mul_pow, mul_pow, Real.sq_sqrt (div_nonneg hW0.le hB.le)]
        ring
      rw [h7, pow_two W] at h6
      have h8 := le_of_mul_le_mul_right h6 hW0
      rw [div_le_iff₀ hB] at h8
      have h9 : (1 - 2 * η) * P ^ 2 ≤ (1 - η) ^ 2 * P ^ 2 := mul_le_mul_of_nonneg_right (by nlinarith [sq_nonneg η]) (sq_nonneg P)
      linarith
  · -- the factor `K ^ 2`
    have h3 := key (K ^ 2) (by nlinarith) le_rfl
    rw [Real.sqrt_sq hK0.le] at h3
    -- in units of `K`
    have h4 : (1 - 2 * η) * P ≤ K * B := by
      have h5 : K * ((1 - 2 * η) * P) ≤ K * (K * B) := by nlinarith
      exact le_of_mul_le_mul_left h5 hK0
    have h6 : 0 ≤ (P - K * B) * (K * B - (1 - 2 * η) * P) := mul_nonneg (by linarith) (by linarith)
    have h7 : (2 * (1 - η) * P - K * B) * (K * B) ≤ W * B := by
      have h8 : (2 * (1 - η) * K * P - K ^ 2 * B) * B ≤ W * B := mul_le_mul_of_nonneg_right (by linarith) hB0
      refine le_trans (le_of_eq ?_) h8
      ring
    nlinarith

end Frontier

end AnyDecoder

/- What stands here:
* `mirror`, `mirror_total`, `mirror_tail`, `mirror_half` (the law of the odds is symmetric after the tilt `e ^ (-D / 2)`);
* `price_of_liar`, `price`, `price_code`, `price_checked` (every decoder behind the check errs at most `1 + Γ` times as often as the best one),
  `check_harmless` (the check does no harm), `price_sharp` (the factor is attained);
* `le_liarError`, `exists_liar`, `lockedError_le`, `exists_honest` (the largest and the least error behind a rule), `check_is_best_rule` (two answers),
  `allOrOne_is_best` (any number of answers), `two_optError_le`;
* `sqrt_law`, `overlap_eq` (the square root for every code and every noise, without a limit);
* `price_estimated`, `check_harmless_estimated` (odds that are known only up to a factor);
* `oddsLaw_window_le`, `oddsLaw_le_window` (two exact inequalities between the tails of the odds), `rate_symmetric` (rates of codes of growing
  distance: `I (-x) = I x + x`), `rate_slope` (the slope at zero is `-1/2`), `square_root_law` (the price of a liar grows like `√Γ`, what nobody can mend
  falls like `1/√Γ`, up to `e ^ o(d)`, for a margin that grows with the distance);
* `exchange` (the rate of exchange between the two errors is `Γ`), `frontier` (no other rule does better, exact, without a limit).

The axioms of the main theorems, as printed by Lean 4.37.1: `[propext, Classical.choice, Quot.sound]` for each of them.
#print axioms AnyDecoder.mirror
#print axioms AnyDecoder.mirror_tail
#print axioms AnyDecoder.mirror_half
#print axioms AnyDecoder.price_of_liar
#print axioms AnyDecoder.price
#print axioms AnyDecoder.price_code
#print axioms AnyDecoder.price_checked
#print axioms AnyDecoder.price_sharp
#print axioms AnyDecoder.check_harmless
#print axioms AnyDecoder.exists_liar
#print axioms AnyDecoder.exists_honest
#print axioms AnyDecoder.check_is_best_rule
#print axioms AnyDecoder.allOrOne_is_best
#print axioms AnyDecoder.two_optError_le
#print axioms AnyDecoder.sqrt_law
#print axioms AnyDecoder.overlap_eq
#print axioms AnyDecoder.price_estimated
#print axioms AnyDecoder.check_harmless_estimated
#print axioms AnyDecoder.oddsLaw_window_le
#print axioms AnyDecoder.oddsLaw_le_window
#print axioms AnyDecoder.liarError_le_oddsLaw
#print axioms AnyDecoder.lockedError_le_oddsLaw
#print axioms AnyDecoder.rate_symmetric
#print axioms AnyDecoder.rate_slope
#print axioms AnyDecoder.square_root_law
#print axioms AnyDecoder.exchange
#print axioms AnyDecoder.frontier
-/
