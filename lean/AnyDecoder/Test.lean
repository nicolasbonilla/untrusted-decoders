/- Theorem 1: what a test can say about a decoder.  A test asks a decoder for its answers to `N` records, one after the other, each chosen in the light of the earlier answers,
of a random seed and of everything that is known about the code and the noise, and then passes or fails it.  If nothing is assumed about the decoder, then for every `M`
there is one that errs more often than the reference by about one in `M` and passes with a probability that is lower by at most `N / M`.  So counting is the best test
of a black box up to a constant: no choice of the records helps. -/
import AnyDecoder.Probability

open Finset

namespace AnyDecoder

section Test

variable {Y A Ω : Type*}

/-- the questions and answers after `n` steps, the last one first: `ask` chooses the next record from what has been said so far -/
def talk (ask : List (Y × A) → Y) (f : Y → A) : ℕ → List (Y × A)
  | 0 => []
  | n + 1 => (ask (talk ask f n), f (ask (talk ask f n))) :: talk ask f n

theorem talk_length (ask : List (Y × A) → Y) (f : Y → A) (n : ℕ) : (talk ask f n).length = n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [talk, ih]

/-- A decoder that answers like the reference to every record that is asked cannot be told from it. -/
theorem talk_eq {ask : List (Y × A) → Y} {f r : Y → A} (n : ℕ) (h : ∀ q ∈ talk ask r n, f q.1 = r q.1) : talk ask f n = talk ask r n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have h1 : talk ask f n = talk ask r n := ih fun q hq => h q (by simp [talk, hq])
    have h2 : f (ask (talk ask r n)) = r (ask (talk ask r n)) := h (ask (talk ask r n), r (ask (talk ask r n))) (by simp [talk])
    simp only [talk, h1, h2]

variable [Fintype Ω]

open Classical in
/-- the probability that the decoder `f` passes a test with the seed `ω` drawn with probability `ν ω` -/
noncomputable def pass (ν : Ω → ℝ) (ask : Ω → List (Y × A) → Y) (good : Ω → List (Y × A) → Prop) (N : ℕ) (f : Y → A) : ℝ :=
  ∑ ω, ν ω * if good ω (talk (ask ω) f N) then 1 else 0

open Classical in
/-- the reference `r`, but with the other answer `s` to the records of the class `i` -/
noncomputable def spoiled {M : ℕ} (r s : Y → A) (c : Y → Option (Fin M)) (i : Fin M) (y : Y) : A := if c y = some i then s y else r y

open Classical in
/-- **A black box.**  Let the records, or some of them, be sorted into `M` classes, and let the `i`-th decoder give a wrong answer to the `i`-th class and that of the reference to all
others.  Whatever the test, one of these decoders passes with a probability that is at most `N / M` below that of the reference. -/
theorem black_box {M : ℕ} (hM : 0 < M) {ν : Ω → ℝ} (hν : ∀ ω, 0 ≤ ν ω) (h1 : ∑ ω, ν ω = 1) (ask : Ω → List (Y × A) → Y) (good : Ω → List (Y × A) → Prop) (N : ℕ)
    (r s : Y → A) (c : Y → Option (Fin M)) : ∃ i, pass ν ask good N r - N / M ≤ pass ν ask good N (spoiled r s c i) := by
  have hM' : (0 : ℝ) < M := by exact_mod_cast hM
  have : Nonempty (Fin M) := ⟨⟨0, hM⟩⟩
  -- for a fixed seed at most `N` classes are touched by the questions that the reference is asked
  have key : ∀ ω, (M : ℝ) * (if good ω (talk (ask ω) r N) then 1 else 0) - N ≤ ∑ i, (if good ω (talk (ask ω) (spoiled r s c i) N) then (1 : ℝ) else 0) := by
    intro ω
    by_cases hg : good ω (talk (ask ω) r N)
    · set touched : Finset (Fin M) := univ.filter fun i => ∃ q ∈ talk (ask ω) r N, c q.1 = some i with ht
      have hcard : (touched.card : ℝ) ≤ N := by
        have h2 : touched ⊆ ((talk (ask ω) r N).filterMap fun q => c q.1).toFinset := by
          intro i hi
          obtain ⟨q, hq, hqi⟩ := (mem_filter.mp hi).2
          exact List.mem_toFinset.mpr (List.mem_filterMap.mpr ⟨q, hq, hqi⟩)
        have h3 : touched.card ≤ N :=
          (card_le_card h2).trans ((List.toFinset_card_le _).trans ((List.length_filterMap_le _ _).trans (talk_length (ask ω) r N).le))
        exact_mod_cast h3
      have hsame : ∀ i ∉ touched, good ω (talk (ask ω) (spoiled r s c i) N) := by
        intro i hi
        rw [talk_eq N]
        · exact hg
        · intro q hq
          have : c q.1 ≠ some i := fun h => hi (mem_filter.mpr ⟨mem_univ i, q, hq, h⟩)
          simp [spoiled, this]
      calc (M : ℝ) * (if good ω (talk (ask ω) r N) then 1 else 0) - N ≤ (M : ℝ) - touched.card := by rw [ite_eq_left hg]; linarith
        _ = ∑ i, (if i ∉ touched then (1 : ℝ) else 0) := by
            rw [sum_boole]
            have h4 : (univ.filter fun i => i ∉ touched) = touchedᶜ := by ext i; simp
            rw [h4, card_compl, Fintype.card_fin, Nat.cast_sub (by simpa using card_le_univ touched)]
        _ ≤ ∑ i, (if good ω (talk (ask ω) (spoiled r s c i) N) then (1 : ℝ) else 0) := by
            apply sum_le_sum
            intro i _
            by_cases hi : i ∈ touched
            · simp only [hi, not_true_eq_false, ite_false]
              split_ifs <;> norm_num
            · rw [ite_eq_left hi, ite_eq_left (hsame i hi)]
    · rw [ite_eq_right hg, mul_zero, zero_sub]
      have h5 : (0 : ℝ) ≤ ∑ i, (if good ω (talk (ask ω) (spoiled r s c i) N) then (1 : ℝ) else 0) := sum_nonneg fun i _ => by split_ifs <;> norm_num
      have h6 : (0 : ℝ) ≤ N := Nat.cast_nonneg N
      linarith
  -- the mean over the classes
  have hsum : (M : ℝ) * pass ν ask good N r - N ≤ ∑ i, pass ν ask good N (spoiled r s c i) := by
    unfold pass
    rw [sum_comm, mul_sum]
    calc (∑ ω, (M : ℝ) * (ν ω * if good ω (talk (ask ω) r N) then 1 else 0)) - N
        = ∑ ω, ν ω * ((M : ℝ) * (if good ω (talk (ask ω) r N) then 1 else 0) - N) := by
          rw [sum_congr rfl fun ω _ => show ν ω * ((M : ℝ) * (if good ω (talk (ask ω) r N) then 1 else 0) - N) = (M : ℝ) * (ν ω * if good ω (talk (ask ω) r N) then 1 else 0) - ν ω * N by ring,
            sum_sub_distrib, ← sum_mul, h1, one_mul]
      _ ≤ ∑ ω, ν ω * ∑ i, (if good ω (talk (ask ω) (spoiled r s c i) N) then (1 : ℝ) else 0) := sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (key ω) (hν ω)
      _ = _ := sum_congr rfl fun ω _ => mul_sum ..
  by_contra hno
  push Not at hno
  have h7 : ∑ i, pass ν ask good N (spoiled r s c i) < ∑ _i : Fin M, (pass ν ask good N r - N / M) := sum_lt_sum_of_nonempty univ_nonempty fun i _ => hno i
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_sub, mul_div_cancel₀ _ hM'.ne'] at h7
  linarith

end Test

section Classes

variable {Y : Type*} [DecidableEq Y]

/-- Weights of at most `m` can be added up to any target within `m`. -/
theorem part_near {w : Y → ℝ} {m : ℝ} (hm0 : 0 ≤ m) (hm : ∀ y, w y ≤ m) (s : Finset Y) (t : ℝ) (ht : 0 ≤ t) (hs : t ≤ ∑ y ∈ s, w y) :
    ∃ u ⊆ s, t - m ≤ ∑ y ∈ u, w y ∧ ∑ y ∈ u, w y ≤ t := by
  induction s using Finset.induction_on with
  | empty =>
    refine ⟨∅, Subset.refl _, ?_, by simpa using ht⟩
    rw [sum_empty] at hs ⊢
    linarith
  | insert a s ha ih =>
    rw [sum_insert ha] at hs
    by_cases h : t ≤ ∑ y ∈ s, w y
    · obtain ⟨u, hu, h1, h2⟩ := ih h
      exact ⟨u, hu.trans (subset_insert a s), h1, h2⟩
    · push Not at h
      by_cases h' : w a + ∑ y ∈ s, w y ≤ t
      · exact ⟨insert a s, Subset.refl _, by rw [sum_insert ha]; linarith, by rw [sum_insert ha]; exact h'⟩
      · push Not at h'
        exact ⟨s, subset_insert a s, by have := hm a; linarith, h.le⟩

/-- Records of small weight can be sorted into `n + 1` classes of nearly the same weight. -/
theorem classes {w : Y → ℝ} {m : ℝ} (hm0 : 0 ≤ m) (h0 : ∀ y, 0 ≤ w y) (hm : ∀ y, w y ≤ m) (n : ℕ) :
    ∀ s : Finset Y, ∃ c : Y → ℕ, ∀ i < n + 1, (∑ y ∈ s, w y) / (n + 1) - m ≤ ∑ y ∈ s with c y = i, w y := by
  induction n with
  | zero =>
    intro s
    refine ⟨fun _ => 0, fun i hi => ?_⟩
    have : i = 0 := by omega
    subst this
    simp only [Nat.cast_zero, zero_add, div_one, filter_true]
    linarith
  | succ n ih =>
    intro s
    have hT : 0 ≤ ∑ y ∈ s, w y := sum_nonneg fun y _ => h0 y
    have hn : (0 : ℝ) < n + 1 := by positivity
    have hn2 : (0 : ℝ) < n + 1 + 1 := by positivity
    obtain ⟨u, hu, h1, h2⟩ := part_near hm0 hm s ((∑ y ∈ s, w y) / (n + 1 + 1)) (div_nonneg hT hn2.le) (div_le_self hT (by linarith))
    obtain ⟨c, hc⟩ := ih (s \ u)
    have h3 : ∑ y ∈ s \ u, w y = ∑ y ∈ s, w y - ∑ y ∈ u, w y := by rw [← sum_sdiff hu]; ring
    have h4 : (∑ y ∈ s, w y) / (n + 1 + 1) ≤ (∑ y ∈ s \ u, w y) / (n + 1) := by
      rw [div_le_iff₀ hn2, h3, div_mul_eq_mul_div, le_div_iff₀ hn]
      have h5 : (∑ y ∈ u, w y) * (n + 1 + 1) ≤ ∑ y ∈ s, w y := by rwa [le_div_iff₀ hn2] at h2
      nlinarith
    refine ⟨fun y => if y ∈ u then n + 1 else c y, fun i hi => ?_⟩
    push_cast
    by_cases hi' : i = n + 1
    · subst hi'
      refine h1.trans (sum_le_sum_of_subset_of_nonneg (fun y hy => mem_filter.mpr ⟨hu hy, by simp [hy]⟩) fun y _ _ => h0 y)
    · have h6 : (s.filter fun y => (if y ∈ u then n + 1 else c y) = i) = (s \ u).filter fun y => c y = i := by
        ext y
        by_cases hy : y ∈ u
        · simp [hy, Ne.symm hi']
        · simp [hy]
      rw [h6]
      have := hc i (by omega)
      linarith

end Classes

section NoTest

variable {Y A Ω : Type*} [Fintype Y] [Fintype Ω]

/-- the error rate of a decoder: `μ y` is the probability of the record `y` and `π y a` that of the answer `a`, given `y` -/
def err (μ : Y → ℝ) (π : Y → A → ℝ) (f : Y → A) : ℝ := ∑ y, μ y * (1 - π y (f y))

open Classical in
/-- what a wrong answer to every record that is no likelier than `m` adds to the error rate of the reference -/
noncomputable def light (μ : Y → ℝ) (π : Y → A → ℝ) (r s : Y → A) (m : ℝ) : ℝ := ∑ y with μ y ≤ m, μ y * (π y (r y) - π y (s y))

/-- **Theorem 1 (i).**  For every test with `N` questions and every `M ≥ 1` there is a decoder that errs by at least `light / M - m` more often than the reference `r` and
passes the test with a probability that is lower by at most `N / M`. -/
theorem no_test {μ : Y → ℝ} {π : Y → A → ℝ} {r s : Y → A} {m : ℝ} (hμ : ∀ y, 0 ≤ μ y) (hm : 0 ≤ m) (h0 : ∀ y, π y (s y) ≤ π y (r y)) (h1 : ∀ y, π y (r y) - π y (s y) ≤ 1)
    {ν : Ω → ℝ} (hν : ∀ ω, 0 ≤ ν ω) (hν1 : ∑ ω, ν ω = 1) (ask : Ω → List (Y × A) → Y) (good : Ω → List (Y × A) → Prop) (N n : ℕ) :
    ∃ f : Y → A, err μ π r + (light μ π r s m / (n + 1) - m) ≤ err μ π f ∧ pass ν ask good N r - N / (n + 1) ≤ pass ν ask good N f := by
  classical
  set w : Y → ℝ := fun y => if μ y ≤ m then μ y * (π y (r y) - π y (s y)) else 0 with hw
  have w0 : ∀ y, 0 ≤ w y := fun y => by
    simp only [hw]; split_ifs
    · exact mul_nonneg (hμ y) (by linarith [h0 y])
    · exact le_rfl
  have wm : ∀ y, w y ≤ m := fun y => by
    simp only [hw]; split_ifs with h
    · exact (mul_le_of_le_one_right (hμ y) (h1 y)).trans h
    · exact hm
  obtain ⟨c, hc⟩ := classes hm w0 wm n univ
  have hT : ∑ y, w y = light μ π r s m := by simp only [hw, light, sum_filter]
  let c' : Y → Option (Fin (n + 1)) := fun y => if μ y ≤ m then (if h : c y < n + 1 then some ⟨c y, h⟩ else none) else none
  obtain ⟨i, hi⟩ := black_box (Nat.succ_pos n) hν hν1 ask good N r s c'
  refine ⟨spoiled r s c' i, ?_, by push_cast at hi; exact hi⟩
  have h2 := hc i i.isLt
  rw [hT] at h2
  have h3 : ∑ y with c y = i, w y ≤ err μ π (spoiled r s c' i) - err μ π r := by
    unfold err
    rw [← sum_sub_distrib, sum_filter]
    apply sum_le_sum
    intro y _
    by_cases hl : μ y ≤ m
    · by_cases hy : c y = i
      · have : c' y = some i := by simp only [c', ite_eq_left hl]; rw [dite_eq_left (by rw [hy]; exact i.isLt)]; congr 1; exact Fin.ext hy
        simp only [spoiled, this, ite_true, hw, ite_eq_left hl, ite_eq_left hy]
        linarith
      · have : c' y ≠ some i := by
          simp only [c', ite_eq_left hl]
          split_ifs with h
          · intro h'; exact hy (by have := Option.some.inj h'; exact congrArg Fin.val this)
          · simp
        simp [spoiled, this, hy]
    · have : c' y ≠ some i := by simp [c', hl]
      simp [spoiled, this, hw, hl]
  linarith

end NoTest

end AnyDecoder
