/- Two checks, one inside the other: what the worst decoder can do behind them, and why it does not matter in the limit whom one asks.  See AnyDecoder.lean for the contents. -/
import AnyDecoder.Price

open Finset Filter Topology

namespace AnyDecoder

/-! ### TwoChecks, 1. Every code, every noise, every decoder -/

/-- a likeliest answer is accepted by every check with a factor of at least one -/
theorem accepted_of_likeliest {Y A : Type*} {π : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) {Γ : ℝ} (hΓ : 1 ≤ Γ) {y : Y} {a : A}
    (h : ∀ b, π y b ≤ π y a) : Accepted π Γ y a := by
  intro b
  have h1 : 1 * π y a ≤ Γ * π y a := mul_le_mul_of_nonneg_right hΓ (hπ y a)
  linarith [h b]

/-- **Two checks.**  An outer check insists on an answer in the runs `shut`.  It may be of any kind, read anything and be wrong.  In the other runs
the answer is one that the inner check accepts, which knows the odds given the events `y ω`.  The decoder may know everything that happens in a run.
Then the final answer is wrong at most as often as the outer check insists on a wrong one, plus `1 + Γ` times as often as that of the best decoder
that sees `y`. -/
theorem two_checks {Ω Y A : Type*} [Fintype Ω] [Fintype Y] [DecidableEq Y] [Fintype A] [DecidableEq A] [Nonempty A] {μ : Ω → ℝ}
    (hμ : ∀ ω, 0 ≤ μ ω) (y : Ω → Y) (l : Ω → A) {Γ : ℝ} (hΓ : 1 ≤ Γ) (shut : Ω → Prop) [DecidablePred shut] (out : Ω → A)
    (hout : ∀ ω, ¬ shut ω → Accepted (joint μ y l) Γ (y ω) (out ω)) :
    ∑ ω with out ω ≠ l ω, μ ω ≤ ∑ ω with shut ω ∧ out ω ≠ l ω, μ ω + (1 + Γ) * optError (joint μ y l) := by
  have hj : ∀ y₀ a, 0 ≤ joint μ y l y₀ a := fun y₀ a => sum_nonneg fun ω _ => hμ ω
  have hbest : ∀ y₀, ∃ a, ∀ b, joint μ y l y₀ b ≤ joint μ y l y₀ a := by
    intro y₀
    obtain ⟨a, _, ha⟩ := exists_max_image univ (joint μ y l y₀) univ_nonempty
    exact ⟨a, fun b => ha b (mem_univ b)⟩
  choose best hb using hbest
  -- a decoder behind the inner check alone: a likeliest answer where the outer check insists, the given one elsewhere
  have hacc : ∀ ω, Accepted (joint μ y l) Γ (y ω) (if shut ω then best (y ω) else out ω) := by
    intro ω
    split_ifs with hs
    · exact accepted_of_likeliest hj hΓ (hb _)
    · exact hout ω hs
  have h := price_of_liar hμ y l (by linarith : (0 : ℝ) ≤ Γ) (fun ω => if shut ω then best (y ω) else out ω) hacc
  have h1 : ∑ ω with out ω ≠ l ω, μ ω ≤ ∑ ω with shut ω ∧ out ω ≠ l ω, μ ω + ∑ ω with (if shut ω then best (y ω) else out ω) ≠ l ω, μ ω := by
    rw [sum_filter, sum_filter, sum_filter, ← sum_add_distrib]
    apply sum_le_sum
    intro ω _
    have h0 := hμ ω
    by_cases hs : shut ω <;> by_cases ho : out ω ≠ l ω <;> by_cases hb' : best (y ω) ≠ l ω <;> simp [hs, ho, hb', h0]
  linarith

/-! ### TwoChecks, 2. The limit -/

/-- If the best decoder that sees all events gains without limit on the reference of the outer check, then in the limit the worst decoder behind both
checks (`W`) errs as often as the all-knowing one (`B`), whatever the margin of the inner check is. -/
theorem two_checks_limit {P Pbest B W : ℕ → ℝ} {Γ b : ℝ} (hP : ∀ n, 0 < P n) (hB : ∀ n, B n ≤ W n)
    (hW : ∀ n, W n ≤ B n + (1 + Γ) * Pbest n) (hbest : Tendsto (fun n => Pbest n / P n) atTop (𝓝 0)) (hb : Tendsto (fun n => B n / P n) atTop (𝓝 b)) :
    Tendsto (fun n => W n / P n) atTop (𝓝 b) := by
  have h1 : Tendsto (fun n => B n / P n + (1 + Γ) * (Pbest n / P n)) atTop (𝓝 b) := by
    have h2 := hb.add (hbest.const_mul (1 + Γ))
    rwa [mul_zero, add_zero] at h2
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le hb h1 ?_ ?_
  · intro n
    exact div_le_div_of_nonneg_right (hB n) (hP n).le
  · intro n
    have h3 : W n / P n ≤ (B n + (1 + Γ) * Pbest n) / P n := div_le_div_of_nonneg_right (hW n) (hP n).le
    have h4 : (B n + (1 + Γ) * Pbest n) / P n = B n / P n + (1 + Γ) * (Pbest n / P n) := by ring
    show W n / P n ≤ B n / P n + (1 + Γ) * (Pbest n / P n)
    rw [← h4]
    exact h3

end AnyDecoder

/- The axioms, as printed by Lean 4.37.1: `[propext, Classical.choice, Quot.sound]` for each of them.
#print axioms AnyDecoder.two_checks
#print axioms AnyDecoder.two_checks_limit
-/
