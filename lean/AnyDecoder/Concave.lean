/- From the exponents to the law: if the logarithm of the law of the doubts is nearly concave and falls at a rate that is smooth at the tie, the square root holds
at every fixed margin (Theorem S1 (iii)). -/
import AnyDecoder.Price

open Finset Filter Topology

namespace AnyDecoder

section Concave

/-- The chords of a concave function get less steep from left to right.  The two of length `g` that meet at zero lie between the two of length `X`. -/
theorem chords {C : ℝ → ℝ} {X g : ℝ} (hC : ConcaveOn ℝ (Set.Icc (-X) X) C) (hg : 0 < g) (hX : g ≤ X) :
    g * (C X - C 0) ≤ X * (C g - C 0) ∧ C g - C 0 ≤ C 0 - C (-g) ∧ X * (C 0 - C (-g)) ≤ g * (C 0 - C (-X)) := by
  have hX0 : 0 < X := lt_of_lt_of_le hg hX
  have h0 : (0 : ℝ) ∈ Set.Icc (-X) X := ⟨by linarith, hX0.le⟩
  have h1 : 0 ≤ 1 - g / X := by rw [sub_nonneg, div_le_one hX0]; exact hX
  have h2 : 0 ≤ g / X := by positivity
  have h3 : X * (g / X) = g := by field_simp
  refine ⟨?_, ?_, ?_⟩
  · have h := hC.2 h0 (⟨by linarith, le_rfl⟩ : X ∈ Set.Icc (-X) X) h1 h2 (by ring)
    simp only [smul_eq_mul, mul_zero, zero_add] at h
    rw [div_mul_cancel₀ _ hX0.ne'] at h
    have h4 := mul_le_mul_of_nonneg_left h hX0.le
    have h5 : X * ((1 - g / X) * C 0 + g / X * C X) = X * C 0 - X * (g / X) * C 0 + X * (g / X) * C X := by ring
    rw [h5, h3] at h4
    linarith
  · have h := hC.2 (⟨by linarith, hX⟩ : g ∈ Set.Icc (-X) X) (⟨by linarith, by linarith⟩ : -g ∈ Set.Icc (-X) X) (by norm_num : (0 : ℝ) ≤ 1 / 2)
      (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
    simp only [smul_eq_mul] at h
    rw [show 1 / 2 * g + 1 / 2 * -g = (0 : ℝ) by ring] at h
    linarith
  · have h := hC.2 h0 (⟨le_rfl, by linarith⟩ : -X ∈ Set.Icc (-X) X) h1 h2 (by ring)
    simp only [smul_eq_mul, mul_zero, zero_add, mul_neg] at h
    rw [div_mul_cancel₀ _ hX0.ne'] at h
    have h4 := mul_le_mul_of_nonneg_left h hX0.le
    have h5 : X * ((1 - g / X) * C 0 + g / X * C (-X)) = X * C 0 - X * (g / X) * C 0 + X * (g / X) * C (-X) := by ring
    rw [h5, h3] at h4
    linarith

/-- `L d t` stands for the logarithm of `Pr (D ≤ t)` at distance `d`.  If it falls like `- I x * d` at `t = x * d`, if `I` has the derivative `- s` at zero, and if `L d` is
within `ε d → 0` of a concave function, then its increments over a fixed length `g` on either side of zero tend to `s * g`. -/
theorem increments_of_concave {L C : ℕ → ℝ → ℝ} {I : ℝ → ℝ} {x₀ s : ℝ} (hx₀ : 0 < x₀)
    (hrate : ∀ x ∈ Set.Icc (-x₀) x₀, ∀ η > 0, ∀ᶠ d : ℕ in atTop, -((I x + η) * d) ≤ L d (x * d) ∧ L d (x * d) ≤ -((I x - η) * d))
    (hs : HasDerivAt I (-s) 0) {ε : ℕ → ℝ} (hε : Tendsto ε atTop (𝓝 0))
    (hC : ∀ d : ℕ, ConcaveOn ℝ (Set.Icc (-(x₀ * d)) (x₀ * d)) (C d))
    (hL : ∀ d : ℕ, ∀ t ∈ Set.Icc (-(x₀ * d)) (x₀ * d), |L d t - C d t| ≤ ε d) {g : ℝ} (hg : 0 < g) {τ : ℝ} (hτ : 0 < τ) :
    ∀ᶠ d : ℕ in atTop, |L d g - L d 0 - s * g| < τ ∧ |L d 0 - L d (-g) - s * g| < τ := by
  obtain ⟨c, hc0, hc⟩ : ∃ c > 0, 8 * (c * g) = τ := ⟨τ / (8 * g), by positivity, by field_simp⟩
  -- a point near zero where the chord of `I` has nearly the slope `- s` on both sides
  obtain ⟨x, hx0, hx1, hx2, hx3⟩ : ∃ x > 0, x ≤ x₀ ∧ |I x - I 0 + s * x| ≤ c * x ∧ |I (-x) - I 0 - s * x| ≤ c * x := by
    have h1 := (hasDerivAt_iff_isLittleO.mp hs).def hc0
    obtain ⟨δ, hδ, h2⟩ := Metric.eventually_nhds_iff.mp h1
    have hm : 0 < min (δ / 2) x₀ := lt_min (by linarith) hx₀
    refine ⟨min (δ / 2) x₀, hm, min_le_right _ _, ?_, ?_⟩
    · have h3 := h2 (y := min (δ / 2) x₀) (by rw [Real.dist_eq, sub_zero, abs_of_pos hm]; linarith [min_le_left (δ / 2) x₀])
      simp only [sub_zero, smul_eq_mul, Real.norm_eq_abs, abs_of_pos hm] at h3
      rwa [show I (min (δ / 2) x₀) - I 0 - min (δ / 2) x₀ * -s = I (min (δ / 2) x₀) - I 0 + s * min (δ / 2) x₀ by ring] at h3
    · have h3 := h2 (y := -min (δ / 2) x₀) (by rw [Real.dist_eq, sub_zero, abs_neg, abs_of_pos hm]; linarith [min_le_left (δ / 2) x₀])
      simp only [sub_zero, smul_eq_mul, Real.norm_eq_abs, abs_neg, abs_of_pos hm] at h3
      rwa [show I (-min (δ / 2) x₀) - I 0 - -min (δ / 2) x₀ * -s = I (-min (δ / 2) x₀) - I 0 - s * min (δ / 2) x₀ by ring] at h3
  have hη : 0 < c * x := by positivity
  have hsmall : ∀ᶠ d : ℕ in atTop, ε d < τ / 16 := hε.eventually_lt_const (by linarith)
  have hbig : ∀ᶠ d : ℕ in atTop, g / x ≤ (d : ℝ) := tendsto_natCast_atTop_atTop.eventually_ge_atTop _
  filter_upwards [hrate x ⟨by linarith, hx1⟩ _ hη, hrate 0 ⟨by linarith, hx₀.le⟩ _ hη, hrate (-x) ⟨by linarith, by linarith⟩ _ hη, hsmall, hbig]
    with d h1 h2 h3 h4 h5
  have hX : g ≤ x * d := by rw [div_le_iff₀ hx0] at h5; linarith
  have hd : (0 : ℝ) ≤ d := Nat.cast_nonneg d
  have hX0 : 0 < x * d := by linarith
  have hXx : x * d ≤ x₀ * d := mul_le_mul_of_nonneg_right hx1 hd
  obtain ⟨k1, k2, k3⟩ := chords ((hC d).subset (Set.Icc_subset_Icc (by linarith) hXx) (convex_Icc _ _)) hg hX
  have near : ∀ t, -(x * d) ≤ t → t ≤ x * d → -ε d ≤ L d t - C d t ∧ L d t - C d t ≤ ε d := fun t a b =>
    abs_le.mp (hL d t ⟨by linarith, by linarith⟩)
  obtain ⟨a1, a2⟩ := near (x * d) (by linarith) le_rfl
  obtain ⟨b1, b2⟩ := near 0 (by linarith) hX0.le
  obtain ⟨c1, c2⟩ := near (-(x * d)) le_rfl (by linarith)
  obtain ⟨e1, e2⟩ := near g (by linarith) hX
  obtain ⟨f1, f2⟩ := near (-g) (by linarith) (by linarith)
  have he : 0 ≤ ε d := by linarith
  rw [zero_mul] at h2
  rw [neg_mul] at h3
  obtain ⟨p1, p2⟩ := abs_le.mp hx2
  obtain ⟨q1, q2⟩ := abs_le.mp hx3
  -- the long chords
  have r1 : (s - 3 * c) * (x * d) - 2 * ε d ≤ C d (x * d) - C d 0 := by
    have : (I 0 - I x - 2 * (c * x)) * d ≤ L d (x * d) - L d 0 := by linarith [h1.1, h2.2]
    have h6 : (s - 3 * c) * x * d ≤ (I 0 - I x - 2 * (c * x)) * d := mul_le_mul_of_nonneg_right (by linarith) hd
    linarith
  have r2 : C d 0 - C d (-(x * d)) ≤ (s + 3 * c) * (x * d) + 2 * ε d := by
    have : L d 0 - L d (-(x * d)) ≤ (I (-x) - I 0 + 2 * (c * x)) * d := by linarith [h3.1, h2.2]
    have h6 : (I (-x) - I 0 + 2 * (c * x)) * d ≤ (s + 3 * c) * x * d := mul_le_mul_of_nonneg_right (by linarith) hd
    linarith
  -- the short ones
  have h7 : g * ε d ≤ x * d * ε d := mul_le_mul_of_nonneg_right hX he
  have t1 : (s - 3 * c) * g - 2 * ε d ≤ C d g - C d 0 := by
    refine le_of_mul_le_mul_left ?_ hX0
    have h8 := mul_le_mul_of_nonneg_left r1 hg.le
    linarith
  have t2 : C d 0 - C d (-g) ≤ (s + 3 * c) * g + 2 * ε d := by
    refine le_of_mul_le_mul_left ?_ hX0
    have h8 := mul_le_mul_of_nonneg_left r2 hg.le
    linarith
  constructor <;> rw [abs_lt] <;> constructor <;> linarith

/-- three values at equal distances form a geometric progression, whatever the slope `s` is: this needs no symmetry and holds for a check with a wrong table as well -/
theorem geometric_of_concave {L C : ℕ → ℝ → ℝ} {I : ℝ → ℝ} {x₀ s : ℝ} (hx₀ : 0 < x₀)
    (hrate : ∀ x ∈ Set.Icc (-x₀) x₀, ∀ η > 0, ∀ᶠ d : ℕ in atTop, -((I x + η) * d) ≤ L d (x * d) ∧ L d (x * d) ≤ -((I x - η) * d))
    (hs : HasDerivAt I (-s) 0) {ε : ℕ → ℝ} (hε : Tendsto ε atTop (𝓝 0))
    (hC : ∀ d : ℕ, ConcaveOn ℝ (Set.Icc (-(x₀ * d)) (x₀ * d)) (C d))
    (hL : ∀ d : ℕ, ∀ t ∈ Set.Icc (-(x₀ * d)) (x₀ * d), |L d t - C d t| ≤ ε d) {g : ℝ} (hg : 0 < g) :
    Tendsto (fun d => L d g + L d (-g) - 2 * L d 0) atTop (𝓝 0) := by
  rw [Metric.tendsto_nhds]
  intro τ hτ
  filter_upwards [increments_of_concave hx₀ hrate hs hε hC hL hg (half_pos hτ)] with d hd
  rw [Real.dist_eq, sub_zero, abs_lt]
  rw [abs_lt, abs_lt] at hd
  constructor <;> linarith [hd.1.1, hd.1.2, hd.2.1, hd.2.2]

variable {A : Type*} [AddCommGroup A] [Fintype A]

theorem oddsLaw_mono {Y : Type*} [Fintype Y] {π : Y → A → ℝ} (hπ : ∀ y a, 0 < π y a) (c : A) {x z : ℝ} (h : x ≤ z) : oddsLaw π c x ≤ oddsLaw π c z := by
  unfold oddsLaw
  refine sum_le_sum fun y _ => sum_le_sum_of_subset_of_nonneg ?_ fun a _ _ => (hπ y a).le
  intro a ha
  rw [mem_filter] at ha ⊢
  exact ⟨ha.1, ha.2.trans h⟩

variable [DecidableEq A]

/-- one bit: the liar errs in every run in which the odds against the right answer are at least `e ^ (-g)` -/
theorem liarError_eq_oddsLaw {Y : Type*} [Fintype Y] {π : Y → A → ℝ} (hπ : ∀ y a, 0 < π y a) {c : A} (hc : c ≠ 0) (hA : ∀ a : A, a = 0 ∨ a = c)
    {g : ℝ} (hg : 0 ≤ g) {S : Y → Finset A} (hS : ∀ y a, a ∈ S y ↔ Accepted π (Real.exp g) y a) :
    liarError π S = oddsLaw π c g := by
  apply le_antisymm
  · have h := liarError_le_oddsLaw hπ hS
    rwa [show univ.erase (0 : A) = {c} by
      ext a; simp only [mem_erase, mem_univ, and_true, mem_singleton]
      exact ⟨fun h => (hA a).resolve_left h, fun h => h ▸ hc⟩, sum_singleton] at h
  · unfold oddsLaw liarError
    refine sum_le_sum fun y _ => sum_le_sum_of_subset_of_nonneg ?_ fun a _ _ => (hπ y a).le
    intro a ha
    rw [mem_filter] at ha ⊢
    refine ⟨mem_univ a, a + c, (hS y _).mpr ?_, fun h => hc (by simpa using h)⟩
    have h1 : π y a ≤ Real.exp g * π y (a + c) := by
      have h2 := ha.2
      unfold logOdds at h2
      rwa [Real.log_le_iff_le_exp (div_pos (hπ _ _) (hπ _ _)), div_le_iff₀ (hπ _ _)] at h2
    intro b
    have h3 : b = a ∨ b = a + c := by
      rcases hA (b - a) with h | h
      · exact Or.inl (sub_eq_zero.mp h)
      · exact Or.inr (by rw [← h]; abel)
    rcases h3 with rfl | rfl
    · exact h1
    · have h4 := mul_le_mul_of_nonneg_right (Real.one_le_exp hg) (hπ y (a + c)).le
      linarith

/-- one bit: what nobody can mend lies between two values of the law of the odds that are as close as one likes -/
theorem lockedError_between {Y : Type*} [Fintype Y] {π : Y → A → ℝ} (hπ : ∀ y a, 0 < π y a) {c : A} (hc : c ≠ 0) (hA : ∀ a : A, a = 0 ∨ a = c)
    {g : ℝ} (hg : 0 ≤ g) {S : Y → Finset A} (hS : ∀ y a, a ∈ S y ↔ Accepted π (Real.exp g) y a) {x : ℝ} (hx : x < -g) :
    oddsLaw π c x ≤ lockedError π S ∧ lockedError π S ≤ oddsLaw π c (-g) := by
  constructor
  · unfold oddsLaw lockedError
    refine sum_le_sum fun y _ => sum_le_sum_of_subset_of_nonneg ?_ fun a _ _ => (hπ y a).le
    intro a ha
    rw [mem_filter] at ha ⊢
    refine ⟨mem_univ a, fun h => ?_⟩
    have h1 := (hS y a).mp h (a + c)
    have h2 : logOdds π c y a < -g := lt_of_le_of_lt ha.2 hx
    unfold logOdds at h2
    rw [Real.log_lt_iff_lt_exp (div_pos (hπ _ _) (hπ _ _)), div_lt_iff₀ (hπ _ _)] at h2
    have h3 := mul_lt_mul_of_pos_left h2 (Real.exp_pos g)
    rw [← mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, one_mul] at h3
    linarith
  · have h := lockedError_le_oddsLaw hπ hg hS
    rwa [show univ.erase (0 : A) = {c} by
      ext a; simp only [mem_erase, mem_univ, and_true, mem_singleton]
      exact ⟨fun h => (hA a).resolve_left h, fun h => h ▸ hc⟩, sum_singleton] at h

/-- one bit: the best decoder errs only where the odds do not favor the right answer -/
theorem optError_le_oddsLaw {Y : Type*} [Fintype Y] {π : Y → A → ℝ} (hπ : ∀ y a, 0 < π y a) {c : A} (hA : ∀ a : A, a = 0 ∨ a = c)
    (two : ∀ a : A, a + a = 0) : optError π ≤ oddsLaw π c 0 := by
  unfold oddsLaw optError
  refine sum_le_sum fun y _ => ?_
  obtain ⟨a₀, _, h₀⟩ := exists_mem_eq_sup' (univ_nonempty (α := A)) (π y)
  rw [h₀, ← sum_ne (π y) a₀]
  refine sum_le_sum_of_subset_of_nonneg ?_ fun a _ _ => (hπ y a).le
  intro a ha
  rw [mem_filter] at ha ⊢
  refine ⟨mem_univ a, ?_⟩
  have h1 : a = a₀ + c := by
    rcases hA (a - a₀) with h | h
    · exact absurd (sub_eq_zero.mp h).symm ha.2
    · rw [← h]; abel
  have h2 : π y (a₀ + c) ≤ π y a₀ := by
    rw [← h₀]
    exact le_sup' (π y) (mem_univ _)
  rw [h1, logOdds_add two]
  have h3 : 0 ≤ logOdds π c y a₀ := Real.log_nonneg ((one_le_div (hπ _ _)).mpr h2)
  linarith

/-- **From the exponents to the law** (Theorem S1 (iii)).  One logical bit.  Let the odds have a rate function as in `square_root_law` that has a derivative at zero, and let the
logarithm of their law be within `ε d → 0` of a concave function on `[-x₀ d, x₀ d]`.  Then for every fixed margin `Γ > 1` the worst decoder errs `√Γ` times as often as the best one that sees
only `y`, and an all-knowing one `1 / √Γ` times as often, in the limit. -/
theorem law_of_concave (two : ∀ a : A, a + a = 0) {c : A} (hc : c ≠ 0) (hA : ∀ a : A, a = 0 ∨ a = c) {Y : ℕ → Type*} [∀ d, Fintype (Y d)]
    {π : ∀ d, Y d → A → ℝ} (hπ : ∀ d y a, 0 < π d y a) {I : ℝ → ℝ} {x₀ : ℝ} (hx₀ : 0 < x₀)
    (hrate : ∀ x ∈ Set.Icc (-x₀) x₀, HasRate (fun d => oddsLaw (π d) c (x * d)) (I x)) (hanti : StrictAntiOn I (Set.Icc (-x₀) x₀))
    (hcon : ContinuousOn I (Set.Icc (-x₀) x₀)) {s : ℝ} (hs : HasDerivAt I s 0) {C : ℕ → ℝ → ℝ} {ε : ℕ → ℝ} (hε : Tendsto ε atTop (𝓝 0))
    (hC : ∀ d : ℕ, ConcaveOn ℝ (Set.Icc (-(x₀ * d)) (x₀ * d)) (C d))
    (hL : ∀ d : ℕ, ∀ t ∈ Set.Icc (-(x₀ * d)) (x₀ * d), |Real.log (oddsLaw (π d) c t) - C d t| ≤ ε d)
    {Γ : ℝ} (hΓ : 1 < Γ) {S : ∀ d, Y d → Finset A} (hS : ∀ d y a, a ∈ S d y ↔ Accepted (π d) Γ y a) :
    Tendsto (fun d => liarError (π d) (S d) / optError (π d)) atTop (𝓝 (Real.sqrt Γ)) ∧
      Tendsto (fun d => lockedError (π d) (S d) / optError (π d)) atTop (𝓝 (Real.sqrt Γ)⁻¹) := by
  -- the slope at zero
  have hsymm : ∀ x, 0 ≤ x → x < x₀ → I (-x) = I x + x := fun x h0 h1 =>
    rate_symmetric (F := fun d x => oddsLaw (π d) c x) (fun d x z => oddsLaw_window_le two (hπ d) c x z) (fun d x z => oddsLaw_le_window two (hπ d) c x z)
      hrate hanti h0 h1 ((hcon x ⟨by linarith, h1.le⟩).continuousAt (Icc_mem_nhds (by linarith) h1))
  have hslope : s = -(1 / 2) := rate_slope hx₀ hsymm hs
  rw [hslope] at hs
  obtain ⟨g, hg, hgΓ⟩ : ∃ g > 0, Real.exp g = Γ := ⟨Real.log Γ, Real.log_pos hΓ, Real.exp_log (by linarith)⟩
  have hS' : ∀ d y a, a ∈ S d y ↔ Accepted (π d) (Real.exp g) y a := by rw [hgΓ]; exact hS
  have hroot : Real.sqrt Γ = Real.exp (g / 2) := by
    rw [← hgΓ, show g = g / 2 + g / 2 by ring, Real.exp_add, Real.sqrt_mul_self (Real.exp_pos _).le]
    congr 1; ring
  -- the law is positive on `[-x₀ d, ∞)` in the long run
  have hpos : ∀ᶠ d : ℕ in atTop, 0 < oddsLaw (π d) c (-x₀ * d) := by
    filter_upwards [hrate (-x₀) ⟨le_rfl, by linarith⟩ 1 one_pos] with d h
    exact lt_of_lt_of_le (Real.exp_pos _) h.1
  have hlog : ∀ x ∈ Set.Icc (-x₀) x₀, ∀ η > 0, ∀ᶠ d : ℕ in atTop, -((I x + η) * d) ≤ Real.log (oddsLaw (π d) c (x * d)) ∧
      Real.log (oddsLaw (π d) c (x * d)) ≤ -((I x - η) * d) := by
    intro x hx η hη
    filter_upwards [hrate x hx η hη] with d h
    have h1 : 0 < oddsLaw (π d) c (x * d) := lt_of_lt_of_le (Real.exp_pos _) h.1
    exact ⟨(Real.le_log_iff_exp_le h1).mpr h.1, (Real.log_le_iff_le_exp h1).mpr h.2⟩
  have hinc : ∀ l > 0, ∀ τ > 0, ∀ᶠ d : ℕ in atTop, |Real.log (oddsLaw (π d) c l) - Real.log (oddsLaw (π d) c 0) - 1 / 2 * l| < τ ∧
      |Real.log (oddsLaw (π d) c 0) - Real.log (oddsLaw (π d) c (-l)) - 1 / 2 * l| < τ := fun l hl τ hτ =>
    increments_of_concave (L := fun d t => Real.log (oddsLaw (π d) c t)) hx₀ hlog hs hε hC hL hl hτ
  -- the logarithms of the two quotients
  have key : ∀ τ > 0, ∀ᶠ d : ℕ in atTop, (0 < liarError (π d) (S d) ∧ 0 < optError (π d) ∧ 0 < lockedError (π d) (S d)) ∧
      |Real.log (liarError (π d) (S d)) - Real.log (optError (π d)) - g / 2| < τ ∧
      |Real.log (lockedError (π d) (S d)) - Real.log (optError (π d)) - -(g / 2)| < τ := by
    intro τ hτ
    have hη : 0 < τ / 4 := by linarith
    have hbig : ∀ᶠ d : ℕ in atTop, (g + τ / 4) / x₀ ≤ (d : ℝ) := tendsto_natCast_atTop_atTop.eventually_ge_atTop _
    filter_upwards [hinc g hg _ hη, hinc (τ / 4) hη _ hη, hinc (g + τ / 4) (by linarith) _ hη, hpos, hbig] with d h1 h2 h3 h4 h5
    have h6 : g + τ / 4 ≤ x₀ * d := by rw [div_le_iff₀ hx₀] at h5; linarith
    have mono : ∀ {x z : ℝ}, x ≤ z → oddsLaw (π d) c x ≤ oddsLaw (π d) c z := fun h => oddsLaw_mono (hπ d) c h
    have p3 : 0 < oddsLaw (π d) c (-(g + τ / 4)) := lt_of_lt_of_le h4 (mono (by linarith))
    have p2 : 0 < oddsLaw (π d) c (-(τ / 4)) := lt_of_lt_of_le p3 (mono (by linarith))
    have w : liarError (π d) (S d) = oddsLaw (π d) c g := liarError_eq_oddsLaw (hπ d) hc hA hg.le (hS' d)
    obtain ⟨b1, b2⟩ := lockedError_between (hπ d) hc hA hg.le (hS' d) (x := -(g + τ / 4)) (by linarith)
    have q1 : oddsLaw (π d) c (-(τ / 4)) ≤ optError (π d) := oddsLaw_le_optError (hπ d) c (by linarith)
    have q2 : optError (π d) ≤ oddsLaw (π d) c 0 := optError_le_oddsLaw (hπ d) hA two
    have pP : 0 < optError (π d) := lt_of_lt_of_le p2 q1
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
  constructor
  · have h := (Real.continuous_exp.tendsto _).comp (lim fun τ hτ => (key τ hτ).mono fun d h => h.2.1)
    rw [hroot]
    refine h.congr' ?_
    filter_upwards [positive] with d hd
    simp only [Function.comp_apply]
    rw [Real.exp_sub, Real.exp_log hd.1, Real.exp_log hd.2.1]
  · have h := (Real.continuous_exp.tendsto _).comp (lim fun τ hτ => (key τ hτ).mono fun d h => h.2.2)
    rw [hroot, ← Real.exp_neg]
    refine h.congr' ?_
    filter_upwards [positive] with d hd
    simp only [Function.comp_apply]
    rw [Real.exp_sub, Real.exp_log hd.2.2, Real.exp_log hd.2.1]

end Concave

end AnyDecoder

/- What stands here:
* `chords` (a large margin controls all smaller ones: the two chords of length `g` that meet at the tie lie between the two of length `X`);
* `increments_of_concave` (rate with a derivative at the tie, nearly concave: the increments over a fixed margin tend to `s * g` on both sides),
  `geometric_of_concave` (so the errors of the worst, the best and the reference decoder form a geometric progression, for every table);
* `liarError_eq_oddsLaw`, `lockedError_between`, `optError_le_oddsLaw` (one bit: the three errors as values of the law of the odds);
* `law_of_concave` (Theorem S1 (iii): for the right table the two factors tend to `√Γ` and `1 / √Γ`). -/
