/- Theorem S1 (iv): the law for a check with any table.  The runs follow `π`; the check believes the table `ρ`, which may be wrong, or may be made of the
weights of lightest explanations.  If the law of the difference that the check computes falls at a rate with the derivative `-s` at the tie, and if its
logarithm is nearly concave, then the worst decoder behind the check errs `Γ ^ s` times as often as the decoder that takes an answer that is likeliest for
the table, an all-knowing one `Γ ^ (-s)` times as often, and the error of the reference is the geometric mean of the other two. -/
import AnyDecoder.Concave

open Finset Filter Topology

namespace AnyDecoder

section AnyTable

variable {A : Type*} [AddCommGroup A] [Fintype A] [DecidableEq A]

/-- the law of the difference that a check with the table `ρ` computes, for runs that follow `π` -/
noncomputable def tableLaw {Y : Type*} [Fintype Y] (π ρ : Y → A → ℝ) (c : A) (x : ℝ) : ℝ := ∑ y, ∑ a with logOdds ρ c y a ≤ x, π y a

/-- the error of a decoder that gives the answer `best y` -/
def refError {Y : Type*} [Fintype Y] (π : Y → A → ℝ) (best : Y → A) : ℝ := ∑ y, ∑ a with best y ≠ a, π y a

theorem tableLaw_mono {Y : Type*} [Fintype Y] {π : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) (ρ : Y → A → ℝ) (c : A) {x z : ℝ} (h : x ≤ z) :
    tableLaw π ρ c x ≤ tableLaw π ρ c z := by
  unfold tableLaw
  refine sum_le_sum fun y _ => sum_le_sum_of_subset_of_nonneg ?_ fun a _ _ => hπ y a
  intro a ha
  rw [mem_filter] at ha ⊢
  exact ⟨ha.1, ha.2.trans h⟩

/-- one bit: the only other answer -/
theorem other_answer {c : A} (hc : c ≠ 0) (hA : ∀ a : A, a = 0 ∨ a = c) (a b : A) : b ≠ a ↔ b = a + c := by
  constructor
  · intro h
    rcases hA (b - a) with h1 | h1
    · exact absurd (sub_eq_zero.mp h1) h
    · rw [← h1]; abel
  · rintro rfl h
    exact hc (by simpa using h)

/-- one bit: the liar errs exactly where the table gives the wrong answer odds of at least `e ^ (-g)` -/
theorem liarError_eq_tableLaw {Y : Type*} [Fintype Y] {π ρ : Y → A → ℝ} (hρ : ∀ y a, 0 < ρ y a) {c : A} (hc : c ≠ 0) (hA : ∀ a : A, a = 0 ∨ a = c)
    {g : ℝ} (hg : 0 ≤ g) {S : Y → Finset A} (hS : ∀ y a, a ∈ S y ↔ Accepted ρ (Real.exp g) y a) :
    liarError π S = tableLaw π ρ c g := by
  unfold liarError tableLaw
  refine sum_congr rfl fun y _ => ?_
  refine sum_congr ?_ fun _ _ => rfl
  ext a
  simp only [mem_filter, mem_univ, true_and]
  constructor
  · rintro ⟨b, hb, hne⟩
    rw [(other_answer hc hA a b).mp hne] at hb
    have h1 := (hS y _).mp hb a
    unfold logOdds
    rw [Real.log_le_iff_le_exp (div_pos (hρ _ _) (hρ _ _)), div_le_iff₀ (hρ _ _)]
    exact h1
  · intro h
    refine ⟨a + c, (hS y _).mpr ?_, fun h' => hc (by simpa using h')⟩
    unfold logOdds at h
    rw [Real.log_le_iff_le_exp (div_pos (hρ _ _) (hρ _ _)), div_le_iff₀ (hρ _ _)] at h
    intro b
    rcases em (b = a) with rfl | hb
    · exact h
    · rw [(other_answer hc hA a b).mp hb]
      have h4 := mul_le_mul_of_nonneg_right (Real.one_le_exp hg) (hρ y (a + c)).le
      linarith

/-- one bit: what nobody can mend lies between two values of the law of the difference -/
theorem lockedError_between_table {Y : Type*} [Fintype Y] {π ρ : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) (hρ : ∀ y a, 0 < ρ y a) {c : A} (hc : c ≠ 0)
    (hA : ∀ a : A, a = 0 ∨ a = c) {g : ℝ} (hg : 0 ≤ g) {S : Y → Finset A} (hS : ∀ y a, a ∈ S y ↔ Accepted ρ (Real.exp g) y a) {x : ℝ} (hx : x < -g) :
    tableLaw π ρ c x ≤ lockedError π S ∧ lockedError π S ≤ tableLaw π ρ c (-g) := by
  constructor
  · unfold tableLaw lockedError
    refine sum_le_sum fun y _ => sum_le_sum_of_subset_of_nonneg ?_ fun a _ _ => hπ y a
    intro a ha
    rw [mem_filter] at ha ⊢
    refine ⟨mem_univ a, fun h => ?_⟩
    have h1 := (hS y a).mp h (a + c)
    have h2 : logOdds ρ c y a < -g := lt_of_le_of_lt ha.2 hx
    unfold logOdds at h2
    rw [Real.log_lt_iff_lt_exp (div_pos (hρ _ _) (hρ _ _)), div_lt_iff₀ (hρ _ _)] at h2
    have h3 := mul_lt_mul_of_pos_left h2 (Real.exp_pos g)
    rw [← mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, one_mul] at h3
    linarith
  · unfold tableLaw lockedError
    refine sum_le_sum fun y _ => sum_le_sum_of_subset_of_nonneg ?_ fun a _ _ => hπ y a
    intro a ha
    rw [mem_filter] at ha ⊢
    refine ⟨mem_univ a, ?_⟩
    have h1 : ¬ Accepted ρ (Real.exp g) y a := fun h => ha.2 ((hS y a).mpr h)
    unfold Accepted at h1
    push Not at h1
    obtain ⟨b, hb⟩ := h1
    have hb' : b = a + c := by
      rcases em (b = a) with rfl | hne
      · have h4 := mul_le_mul_of_nonneg_right (Real.one_le_exp hg) (hρ y b).le
        exfalso
        linarith
      · exact (other_answer hc hA a b).mp hne
    rw [hb'] at hb
    unfold logOdds
    rw [Real.log_le_iff_le_exp (div_pos (hρ _ _) (hρ _ _)), div_le_iff₀ (hρ _ _)]
    have h5 : Real.exp (-g) * (Real.exp g * ρ y a) = ρ y a := by
      rw [← mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, one_mul]
    have h6 := mul_lt_mul_of_pos_left hb (Real.exp_pos (-g))
    rw [h5] at h6
    linarith

/-- one bit: a decoder that takes an answer likeliest for the table errs between two values of the law of the difference -/
theorem refError_between {Y : Type*} [Fintype Y] {π ρ : Y → A → ℝ} (hπ : ∀ y a, 0 ≤ π y a) (hρ : ∀ y a, 0 < ρ y a) {c : A} (hc : c ≠ 0)
    (hA : ∀ a : A, a = 0 ∨ a = c) {best : Y → A} (hbest : ∀ y b, ρ y b ≤ ρ y (best y)) {x : ℝ} (hx : x < 0) :
    tableLaw π ρ c x ≤ refError π best ∧ refError π best ≤ tableLaw π ρ c 0 := by
  constructor
  · unfold tableLaw refError
    refine sum_le_sum fun y _ => sum_le_sum_of_subset_of_nonneg ?_ fun a _ _ => hπ y a
    intro a ha
    rw [mem_filter] at ha ⊢
    refine ⟨mem_univ a, ?_⟩
    intro h
    have h1 : logOdds ρ c y a < 0 := lt_of_le_of_lt ha.2 hx
    unfold logOdds at h1
    rw [Real.log_neg_iff (div_pos (hρ _ _) (hρ _ _)), div_lt_one (hρ _ _)] at h1
    have h2 := hbest y (a + c)
    rw [h] at h2
    linarith
  · unfold tableLaw refError
    refine sum_le_sum fun y _ => sum_le_sum_of_subset_of_nonneg ?_ fun a _ _ => hπ y a
    intro a ha
    rw [mem_filter] at ha ⊢
    refine ⟨mem_univ a, ?_⟩
    have h1 : best y = a + c := (other_answer hc hA a (best y)).mp ha.2
    have h2 := hbest y a
    rw [h1] at h2
    unfold logOdds
    exact Real.log_nonpos (div_pos (hρ _ _) (hρ _ _)).le ((div_le_one (hρ _ _)).mpr h2)

/-- **Theorem S1 (iv)**.  One logical bit, a check with any table `ρ` (a wrong one, or the weights of lightest explanations).  If the law of the
difference that it computes has a rate with the derivative `-s` at zero, and if its logarithm is within `ε d → 0` of a concave function on
`[-x₀ d, x₀ d]`, then for every fixed margin `Γ > 1` the worst decoder behind the check errs `Γ ^ s` times as often as a decoder that takes an answer
likeliest for the table, an all-knowing one `Γ ^ (-s)` times as often, and the error of the reference is the geometric mean of the other two, in the limit. -/
theorem law_of_concave_table {c : A} (hc : c ≠ 0) (hA : ∀ a : A, a = 0 ∨ a = c) {Y : ℕ → Type*} [∀ d, Fintype (Y d)]
    {π ρ : ∀ d, Y d → A → ℝ} (hπ : ∀ d y a, 0 ≤ π d y a) (hρ : ∀ d y a, 0 < ρ d y a) {I : ℝ → ℝ} {x₀ : ℝ} (hx₀ : 0 < x₀)
    (hrate : ∀ x ∈ Set.Icc (-x₀) x₀, HasRate (fun d => tableLaw (π d) (ρ d) c (x * d)) (I x)) {s : ℝ} (hs : HasDerivAt I (-s) 0)
    {C : ℕ → ℝ → ℝ} {ε : ℕ → ℝ} (hε : Tendsto ε atTop (𝓝 0))
    (hC : ∀ d : ℕ, ConcaveOn ℝ (Set.Icc (-(x₀ * d)) (x₀ * d)) (C d))
    (hL : ∀ d : ℕ, ∀ t ∈ Set.Icc (-(x₀ * d)) (x₀ * d), |Real.log (tableLaw (π d) (ρ d) c t) - C d t| ≤ ε d)
    {Γ : ℝ} (hΓ : 1 < Γ) {S : ∀ d, Y d → Finset A} (hS : ∀ d y a, a ∈ S d y ↔ Accepted (ρ d) Γ y a)
    {best : ∀ d, Y d → A} (hbest : ∀ d y b, ρ d y b ≤ ρ d y (best d y)) :
    Tendsto (fun d => liarError (π d) (S d) / refError (π d) (best d)) atTop (𝓝 (Γ ^ s)) ∧
      Tendsto (fun d => lockedError (π d) (S d) / refError (π d) (best d)) atTop (𝓝 (Γ ^ (-s))) ∧
      Tendsto (fun d => liarError (π d) (S d) * lockedError (π d) (S d) / refError (π d) (best d) ^ 2) atTop (𝓝 1) := by
  obtain ⟨g, hg, hgΓ⟩ : ∃ g > 0, Real.exp g = Γ := ⟨Real.log Γ, Real.log_pos hΓ, Real.exp_log (by linarith)⟩
  have hS' : ∀ d y a, a ∈ S d y ↔ Accepted (ρ d) (Real.exp g) y a := by rw [hgΓ]; exact hS
  have hpow : ∀ u : ℝ, Γ ^ u = Real.exp (u * g) := by
    intro u
    rw [← hgΓ, ← Real.exp_mul, mul_comm]
  -- the law is positive on `[-x₀ d, ∞)` in the long run
  have hpos : ∀ᶠ d : ℕ in atTop, 0 < tableLaw (π d) (ρ d) c (-x₀ * d) := by
    filter_upwards [hrate (-x₀) ⟨le_rfl, by linarith⟩ 1 one_pos] with d h
    exact lt_of_lt_of_le (Real.exp_pos _) h.1
  have hlog : ∀ x ∈ Set.Icc (-x₀) x₀, ∀ η > 0, ∀ᶠ d : ℕ in atTop, -((I x + η) * d) ≤ Real.log (tableLaw (π d) (ρ d) c (x * d)) ∧
      Real.log (tableLaw (π d) (ρ d) c (x * d)) ≤ -((I x - η) * d) := by
    intro x hx η hη
    filter_upwards [hrate x hx η hη] with d h
    have h1 : 0 < tableLaw (π d) (ρ d) c (x * d) := lt_of_lt_of_le (Real.exp_pos _) h.1
    exact ⟨(Real.le_log_iff_exp_le h1).mpr h.1, (Real.log_le_iff_le_exp h1).mpr h.2⟩
  have hinc : ∀ l > 0, ∀ τ > 0, ∀ᶠ d : ℕ in atTop, |Real.log (tableLaw (π d) (ρ d) c l) - Real.log (tableLaw (π d) (ρ d) c 0) - s * l| < τ ∧
      |Real.log (tableLaw (π d) (ρ d) c 0) - Real.log (tableLaw (π d) (ρ d) c (-l)) - s * l| < τ := fun l hl τ hτ =>
    increments_of_concave (L := fun d t => Real.log (tableLaw (π d) (ρ d) c t)) hx₀ hlog hs hε hC hL hl hτ
  -- the logarithms of the two quotients
  have key : ∀ τ > 0, ∀ᶠ d : ℕ in atTop, (0 < liarError (π d) (S d) ∧ 0 < refError (π d) (best d) ∧ 0 < lockedError (π d) (S d)) ∧
      |Real.log (liarError (π d) (S d)) - Real.log (refError (π d) (best d)) - s * g| < τ ∧
      |Real.log (lockedError (π d) (S d)) - Real.log (refError (π d) (best d)) - -(s * g)| < τ := by
    intro τ hτ
    have hη : 0 < τ / 4 := by linarith
    obtain ⟨δ, hδ0, hsδ⟩ : ∃ δ > 0, |s| * δ ≤ τ / 4 := by
      refine ⟨τ / (4 * (1 + |s|)), by positivity, ?_⟩
      rw [mul_div_assoc', div_le_div_iff₀ (by positivity) (by norm_num)]
      nlinarith [abs_nonneg s]
    have hs1 : s * δ ≤ τ / 4 := le_trans (mul_le_mul_of_nonneg_right (le_abs_self s) hδ0.le) hsδ
    have hs2 : -(s * δ) ≤ τ / 4 := by
      have := mul_le_mul_of_nonneg_right (neg_le_abs s) hδ0.le
      linarith
    have e3 : s * (g + δ) = s * g + s * δ := by ring
    have hbig : ∀ᶠ d : ℕ in atTop, (g + δ) / x₀ ≤ (d : ℝ) := tendsto_natCast_atTop_atTop.eventually_ge_atTop _
    filter_upwards [hinc g hg _ hη, hinc δ hδ0 _ hη, hinc (g + δ) (by linarith) _ hη, hpos, hbig] with d h1 h2 h3 h4 h5
    have h6 : g + δ ≤ x₀ * d := by rw [div_le_iff₀ hx₀] at h5; linarith
    have mono : ∀ {x z : ℝ}, x ≤ z → tableLaw (π d) (ρ d) c x ≤ tableLaw (π d) (ρ d) c z := fun h => tableLaw_mono (hπ d) (ρ d) c h
    have p3 : 0 < tableLaw (π d) (ρ d) c (-(g + δ)) := lt_of_lt_of_le h4 (mono (by linarith))
    have p2 : 0 < tableLaw (π d) (ρ d) c (-δ) := lt_of_lt_of_le p3 (mono (by linarith))
    have w : liarError (π d) (S d) = tableLaw (π d) (ρ d) c g := liarError_eq_tableLaw (hρ d) hc hA hg.le (hS' d)
    obtain ⟨b1, b2⟩ := lockedError_between_table (hπ d) (hρ d) hc hA hg.le (hS' d) (x := -(g + δ)) (by linarith)
    obtain ⟨q1, q2⟩ := refError_between (hπ d) (hρ d) hc hA (hbest d) (x := -δ) (by linarith)
    have pP : 0 < refError (π d) (best d) := lt_of_lt_of_le p2 q1
    have pB : 0 < lockedError (π d) (S d) := lt_of_lt_of_le p3 b1
    have pW : 0 < liarError (π d) (S d) := by rw [w]; exact lt_of_lt_of_le p2 (mono (by linarith))
    have l1 := Real.log_le_log p2 q1
    have l2 := Real.log_le_log pP q2
    have l3 := Real.log_le_log p3 b1
    have l4 := Real.log_le_log pB b2
    rw [abs_lt, abs_lt] at h1 h2 h3
    refine ⟨⟨pW, pP, pB⟩, ?_, ?_⟩
    · rw [w, abs_lt]
      constructor <;> linarith [h1.1.1, h1.1.2, h2.2.1, h2.2.2]
    · rw [abs_lt]
      constructor <;> linarith [h1.2.1, h1.2.2, h2.2.1, h2.2.2, h3.2.1, h3.2.2]
  have lim : ∀ {u : ℕ → ℝ} {l : ℝ}, (∀ τ > 0, ∀ᶠ d in atTop, |u d - l| < τ) → Tendsto u atTop (𝓝 l) := by
    intro u l h
    rw [Metric.tendsto_nhds]
    intro τ hτ
    filter_upwards [h τ hτ] with d hd
    rwa [Real.dist_eq]
  have positive := (key 1 one_pos).mono fun d h => h.1
  have hW : Tendsto (fun d => liarError (π d) (S d) / refError (π d) (best d)) atTop (𝓝 (Γ ^ s)) := by
    have h := (Real.continuous_exp.tendsto _).comp (lim fun τ hτ => (key τ hτ).mono fun d h => h.2.1)
    rw [hpow s]
    refine h.congr' ?_
    filter_upwards [positive] with d hd
    simp only [Function.comp_apply]
    rw [Real.exp_sub, Real.exp_log hd.1, Real.exp_log hd.2.1]
  have hB : Tendsto (fun d => lockedError (π d) (S d) / refError (π d) (best d)) atTop (𝓝 (Γ ^ (-s))) := by
    have h := (Real.continuous_exp.tendsto _).comp (lim fun τ hτ => (key τ hτ).mono fun d h => h.2.2)
    rw [hpow (-s), neg_mul]
    refine h.congr' ?_
    filter_upwards [positive] with d hd
    simp only [Function.comp_apply]
    rw [Real.exp_sub, Real.exp_log hd.2.2, Real.exp_log hd.2.1]
  refine ⟨hW, hB, ?_⟩
  have h := hW.mul hB
  rw [← Real.rpow_add (by linarith : (0 : ℝ) < Γ), add_neg_cancel, Real.rpow_zero] at h
  refine h.congr' (Eventually.of_forall fun d => ?_)
  simp only
  rw [div_mul_div_comm, sq]

end AnyTable

end AnyDecoder

/- What stands here:
* `tableLaw` (the law of the difference that a check with the table `ρ` computes, for runs that follow `π`), `refError` (the error of a given decoder);
* `liarError_eq_tableLaw`, `lockedError_between_table`, `refError_between` (one bit: the three errors as values of this law, for any table);
* `law_of_concave_table` (Theorem S1 (iv): for any table the two factors tend to `Γ ^ s` and `Γ ^ (-s)`, and `W B / P ^ 2` tends to one). -/
