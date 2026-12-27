/- What the failures of a decoder say about the best possible one.  `p s a` is the probability that the record `s` is seen and the answer `a` is right.  A decoder `f` gets `lost p f s` wrong of the
record `s`; the best possible one gets `least p s` wrong, all but the most probable answer.  So the mean of `least / lost` over the failures of `f`, whatever `f` is, is the error rate of the best possible
decoder over that of `f`: no other run is needed. -/
import AnyDecoder.Probability

open Finset

namespace AnyDecoder

section Limit

variable {S A : Type*} [Fintype S] [Fintype A] [Nonempty A]

/-- the part of the record `s` that the decoder `f` gets wrong -/
noncomputable def lost (p : S → A → ℝ) (f : S → A) (s : S) : ℝ := ∑ a, p s a - p s (f s)

/-- the part of the record `s` that the best possible decoder gets wrong -/
noncomputable def least (p : S → A → ℝ) (s : S) : ℝ := ∑ a, p s a - univ.sup' univ_nonempty (p s)

omit [Fintype S] in
theorem least_le_lost (p : S → A → ℝ) (f : S → A) (s : S) : least p s ≤ lost p f s := by
  have h := le_sup' (p s) (mem_univ (f s))
  unfold least lost
  linarith

omit [Fintype S] in
theorem least_nonneg {p : S → A → ℝ} (h : ∀ s a, 0 ≤ p s a) (s : S) : 0 ≤ least p s := by
  obtain ⟨a, -, ha⟩ := exists_mem_eq_sup' univ_nonempty (p s)
  have h1 := single_le_sum (fun b _ => h s b) (mem_univ a)
  unfold least
  rw [ha]
  linarith

omit [Fintype S] in
/-- the term of the mean lies between 0 and 1, so that `n` failures give it within `1 / (2 √n)` -/
theorem term_between {p : S → A → ℝ} (h : ∀ s a, 0 ≤ p s a) (f : S → A) (s : S) : 0 ≤ least p s / lost p f s ∧ least p s / lost p f s ≤ 1 := by
  have h0 := least_nonneg h s
  have h1 := least_le_lost p f s
  exact ⟨div_nonneg h0 (h0.trans h1), div_le_one_of_le₀ h1 (h0.trans h1)⟩

/-- **The failures of a decoder tell the limit.** -/
theorem failures {p : S → A → ℝ} (h : ∀ s a, 0 ≤ p s a) (f : S → A) : ∑ s, least p s = ∑ s, lost p f s * (least p s / lost p f s) := by
  refine sum_congr rfl fun s _ => ?_
  by_cases h0 : lost p f s = 0
  · have h1 : least p s = 0 := le_antisymm (h0 ▸ least_le_lost p f s) (least_nonneg h s)
    simp [h1]
  · field_simp

/-- the same as a mean over the failures: `lost p f s / P` is the probability of the record `s` among the failures of `f`, which errs with the probability `P` -/
theorem limit_of_failures {p : S → A → ℝ} (h : ∀ s a, 0 ≤ p s a) (f : S → A) : (∑ s, least p s) / (∑ s, lost p f s) = ∑ s, lost p f s / (∑ s, lost p f s) * (least p s / lost p f s) := by
  rw [failures h f, sum_div]
  exact sum_congr rfl fun s _ => by ring

end Limit

/-- two answers: the term is the smaller one of 1 and the odds for the answer of the decoder -/
theorem failures_two {S : Type*} [Fintype S] {p : S → Bool → ℝ} (h : ∀ s a, 0 ≤ p s a) (f : S → Bool) :
    ∑ s, min (p s true) (p s false) = ∑ s, p s (!f s) * min 1 (p s (f s) / p s (!f s)) := by
  refine sum_congr rfl fun s _ => ?_
  rcases (h s (!f s)).eq_or_lt with h0 | h0
  · have h1 := h s (f s)
    rw [← h0, zero_mul]
    cases hf : f s
    · rw [hf] at h0 h1
      simp only [Bool.not_false] at h0
      rw [← h0]; exact min_eq_left h1
    · rw [hf] at h0 h1
      simp only [Bool.not_true] at h0
      rw [← h0]; exact min_eq_right h1
  · rw [mul_min_of_nonneg _ _ h0.le, mul_one, mul_div_cancel₀ _ h0.ne']
    cases f s <;> simp [min_comm]

/-- a dear value `b` that is only found with probability `q`, corrected by a cheap one `a` that is always known: the mean is `b`, whatever `a` and `q` are -/
theorem two_steps {q : ℝ} (hq : q ≠ 0) (a b : ℝ) : q * (a + (b - a) / q) + (1 - q) * a = b := by
  field_simp
  ring

end AnyDecoder
