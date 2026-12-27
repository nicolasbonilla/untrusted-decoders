/- The sum over the minimal logical sets, bounded by a certificate that is checked detector by detector.  No walks: only sets, one element at a time.
See the end for a list. -/
import AnyDecoder.Probability

open Finset
open scoped symmDiff

namespace AnyDecoder

/-! ### Graph, 1. Sums over sets, one element at a time -/

section Steps

variable {E : Type*} [DecidableEq E] {b : E → ℝ}

/-- every set of `F` has an element in `star`: add up over the pairs of a set and such an element -/
theorem sum_prod_le_star (hb : ∀ e, 0 ≤ b e) (F : Finset (Finset E)) (star : Finset E) (start : ∀ R ∈ F, ∃ e ∈ star, e ∈ R) :
    ∑ R ∈ F, ∏ x ∈ R, b x ≤ ∑ e ∈ star, b e * ∑ R ∈ F with e ∈ R, ∏ x ∈ R.erase e, b x := by
  have hp : ∀ R : Finset E, 0 ≤ ∏ x ∈ R, b x := fun R => prod_nonneg fun x _ => hb x
  calc ∑ R ∈ F, ∏ x ∈ R, b x ≤ ∑ R ∈ F, ∑ e ∈ star, (if e ∈ R then ∏ x ∈ R, b x else 0) := by
        apply sum_le_sum
        intro R hR
        obtain ⟨e, he, heR⟩ := start R hR
        have h : (if e ∈ R then ∏ x ∈ R, b x else 0) ≤ ∑ e ∈ star, (if e ∈ R then ∏ x ∈ R, b x else 0) := by
          refine single_le_sum (f := fun e => if e ∈ R then ∏ x ∈ R, b x else 0) (fun y _ => ?_) he
          show 0 ≤ if y ∈ R then ∏ x ∈ R, b x else 0
          split_ifs
          · exact hp R
          · exact le_rfl
        rwa [ite_eq_left heR] at h
    _ = ∑ e ∈ star, ∑ R ∈ F, (if e ∈ R then ∏ x ∈ R, b x else 0) := sum_comm
    _ = ∑ e ∈ star, b e * ∑ R ∈ F with e ∈ R, ∏ x ∈ R.erase e, b x := by
        apply sum_congr rfl
        intro e _
        rw [← sum_filter, mul_sum]
        apply sum_congr rfl
        intro R hR
        exact (mul_prod_erase R b (mem_filter.mp hR).2).symm

/-- if the removal of `e` leads from `F` to `F'`, no set of `F'` is met twice -/
theorem sum_erase_le (hb : ∀ e, 0 ≤ b e) {F F' : Finset (Finset E)} {e : E} (h : ∀ R ∈ F, e ∈ R → R.erase e ∈ F') :
    ∑ R ∈ F with e ∈ R, ∏ x ∈ R.erase e, b x ≤ ∑ R ∈ F', ∏ x ∈ R, b x := by
  have hinj : ∀ R ∈ F.filter (fun R => e ∈ R), ∀ Q ∈ F.filter (fun R => e ∈ R), R.erase e = Q.erase e → R = Q := by
    intro R hR Q hQ h1
    rw [← insert_erase (mem_filter.mp hR).2, h1, insert_erase (mem_filter.mp hQ).2]
  have h1 : ∑ R ∈ (F.filter fun R => e ∈ R).image (fun R => R.erase e), ∏ x ∈ R, b x = ∑ R ∈ F with e ∈ R, ∏ x ∈ R.erase e, b x :=
    sum_image fun R hR Q hQ h2 => hinj R hR Q hQ h2
  rw [← h1]
  apply sum_le_sum_of_subset_of_nonneg
  · intro Q hQ
    obtain ⟨R, hR, hRQ⟩ := mem_image.mp hQ
    rw [← hRQ]
    exact h R (mem_filter.mp hR).1 (mem_filter.mp hR).2
  · intro R _ _
    exact prod_nonneg fun x _ => hb x

/-- **Sums over sets, step by step.**  `T i` are families of sets, `i` is a state.  At every state either nothing is left to remove, or every
set of `T i` has an element in `star`, and the removal of an element `e` of `star` leaves a set of `T j`, for a state `j` that depends on `i` and
`e` only.  Numbers `M i` that satisfy the inequality of one step at every state bound the sums of the products over `T i`.  (A state may be a
detector, a detector with a memory of the last steps, or the set of all that has been removed.) -/
theorem sum_prod_le_of_steps {ι : Type*} (T : ι → Finset (Finset E)) (hb : ∀ e, 0 ≤ b e) (M : ι → ℝ) (hM0 : ∀ i, 0 ≤ M i)
    (h : ∀ i, (T i ⊆ {∅} ∧ (∅ ∈ T i → 1 ≤ M i)) ∨ ∃ (star : Finset E) (N : E → ℝ), (∀ R ∈ T i, ∃ e ∈ star, e ∈ R) ∧
      (∀ e ∈ star, ∃ j, (∀ R ∈ T i, e ∈ R → R.erase e ∈ T j) ∧ M j ≤ N e) ∧ ∑ e ∈ star, b e * N e ≤ M i) (i : ι) :
    ∑ R ∈ T i, ∏ x ∈ R, b x ≤ M i := by
  -- nothing is left to remove
  have last : ∀ i, T i ⊆ {∅} → (∅ ∈ T i → 1 ≤ M i) → ∀ S, S ⊆ T i → ∑ R ∈ S, ∏ x ∈ R, b x ≤ M i := by
    intro i h1 h2 S hS
    rcases subset_singleton_iff.mp (hS.trans h1) with h3 | h3
    · rw [h3, sum_empty]
      exact hM0 i
    · rw [h3, sum_singleton, prod_empty]
      exact h2 (hS (by rw [h3]; exact mem_singleton_self _))
  -- the sets with at most `n` elements
  have key : ∀ n : ℕ, ∀ i, ∑ R ∈ T i with R.card ≤ n, ∏ x ∈ R, b x ≤ M i := by
    intro n
    induction n with
    | zero =>
      intro i
      rcases h i with ⟨h1, h2⟩ | ⟨star, N, start, _, _⟩
      · exact last i h1 h2 _ (filter_subset _ _)
      · refine le_trans (le_of_eq (sum_eq_zero fun R hR => ?_)) (hM0 i)
        exfalso
        obtain ⟨hR, h0⟩ := mem_filter.mp hR
        obtain ⟨e, _, he⟩ := start R hR
        have h1 : 0 < R.card := card_pos.mpr ⟨e, he⟩
        omega
    | succ n ih =>
      intro i
      rcases h i with ⟨h1, h2⟩ | ⟨star, N, start, step, hM⟩
      · exact last i h1 h2 _ (filter_subset _ _)
      · calc ∑ R ∈ T i with R.card ≤ n + 1, ∏ x ∈ R, b x
            ≤ ∑ e ∈ star, b e * ∑ R ∈ (T i).filter (fun R => R.card ≤ n + 1) with e ∈ R, ∏ x ∈ R.erase e, b x :=
              sum_prod_le_star hb ((T i).filter fun R => R.card ≤ n + 1) star fun R hR => start R (mem_filter.mp hR).1
          _ ≤ ∑ e ∈ star, b e * N e := by
              apply sum_le_sum
              intro e he
              obtain ⟨j, h1, h2⟩ := step e he
              have h3 : ∑ R ∈ (T i).filter (fun R => R.card ≤ n + 1) with e ∈ R, ∏ x ∈ R.erase e, b x ≤
                  ∑ R ∈ T j with R.card ≤ n, ∏ x ∈ R, b x := by
                apply sum_erase_le hb
                intro R hR heR
                obtain ⟨hR, hc⟩ := mem_filter.mp hR
                refine mem_filter.mpr ⟨h1 R hR heR, ?_⟩
                rw [card_erase_of_mem heR]
                omega
              exact mul_le_mul_of_nonneg_left ((h3.trans (ih j)).trans h2) (hb e)
          _ ≤ M i := hM
  have h1 : (T i).filter (fun R => R.card ≤ (T i).sup Finset.card) = T i := filter_eq_self.mpr fun R hR => le_sup (f := Finset.card) hR
  have h2 := key ((T i).sup Finset.card) i
  rwa [h1] at h2

end Steps

/-! ### Graph, 2. A minimal logical set has no closed part -/

/-- if everything is its own inverse, a summand may be brought to the other side -/
theorem eq_add_of_add_eq {K : Type*} [AddCommGroup K] (two : ∀ a : K, a + a = 0) {a b c : K} (h : a + b = c) : b = a + c := by
  rw [← h, ← add_assoc, two, zero_add]

theorem self_zmod : ∀ x : ZMod 2, x + x = 0 := by decide

namespace Code

variable {E A B : Type*} [DecidableEq E] [AddCommGroup A] [AddCommGroup B] (C : Code E A B)

/-- no part of `R` is without events, except the empty one -/
def Free (R : Finset E) : Prop := ∀ Q, Q ⊆ R → C.syn Q = 0 → Q = ∅

variable {C}

theorem Free.erase {R : Finset E} (h : C.Free R) (e : E) : C.Free (R.erase e) := fun Q hQ h0 => h Q (hQ.trans (erase_subset _ _)) h0

variable (C)

theorem syn_erase {R : Finset E} {e : E} (he : e ∈ R) : C.syn (R.erase e) = C.H e + C.syn R :=
  eq_add_of_add_eq C.selfA (add_sum_erase R C.H he)

theorem obs_erase {R : Finset E} {e : E} (he : e ∈ R) : C.obs (R.erase e) = C.L e + C.obs R :=
  eq_add_of_add_eq C.selfB (add_sum_erase R C.L he)

/-- **A minimal logical set has no closed part.**  Any code, any number of observables: a part without events is empty or everything. -/
theorem eq_of_closed {P Q : Finset E} (hP : C.Minimal P) (hQ : Q ⊆ P) (h0 : C.syn Q = 0) (hne : Q.Nonempty) : Q = P := by
  by_contra h
  have hss : Q ⊂ P := Finset.ssubset_iff_subset_ne.mpr ⟨hQ, h⟩
  have hs : C.syn (P \ Q) + C.syn Q = C.syn P := sum_sdiff hQ
  have ho : C.obs (P \ Q) + C.obs Q = C.obs P := sum_sdiff hQ
  have hQo : C.obs Q = 0 := by
    by_contra h1
    exact hP.2 Q hss ⟨h0, h1⟩
  rw [h0, add_zero, hP.1.1] at hs
  rw [hQo, add_zero] at ho
  exact hP.2 (P \ Q) (sdiff_ssubset hQ hne) ⟨hs, by rw [ho]; exact hP.1.2⟩

/-- so the two usual definitions of "minimal" say the same -/
theorem minimal_iff {P : Finset E} : C.Minimal P ↔ C.Logical P ∧ ∀ Q, Q ⊆ P → C.syn Q = 0 → Q = ∅ ∨ Q = P := by
  constructor
  · intro hP
    refine ⟨hP.1, fun Q hQ h0 => ?_⟩
    rcases Q.eq_empty_or_nonempty with h | h
    · exact Or.inl h
    · exact Or.inr (C.eq_of_closed hP hQ h0 h)
  · rintro ⟨h1, h2⟩
    refine ⟨h1, fun Q hQ hL => ?_⟩
    rcases h2 Q hQ.subset hL.1 with h | h
    · rw [h] at hL
      exact hL.2 sum_empty
    · exact hQ.ne h

theorem free_erase {P : Finset E} (hP : C.Minimal P) {e : E} (he : e ∈ P) : C.Free (P.erase e) := by
  intro Q hQ h0
  by_contra hne
  have h := C.eq_of_closed hP (hQ.trans (erase_subset _ _)) h0 (ne_empty_iff_nonempty.mp hne)
  rw [h] at hQ
  exact notMem_erase e P (hQ he)

end Code

theorem mem_minimalSets {E A B : Type*} [DecidableEq E] [AddCommGroup A] [AddCommGroup B] [Fintype E] {C : Code E A B} {P : Finset E} :
    P ∈ minimalSets C ↔ C.Minimal P := by
  simp [minimalSets]

/-! ### Graph, 3. Any code: few mechanisms at every detector -/

section AnyCode

variable {E V B : Type*} [DecidableEq E] [AddCommGroup B]

omit [DecidableEq E] in
theorem syn_apply (C : Code E (V → ZMod 2) B) (F : Finset E) (v : V) : C.syn F v = ∑ e ∈ F, C.H e v := by
  unfold Code.syn
  rw [Finset.sum_apply]

omit [DecidableEq E] in
theorem exists_at (C : Code E (V → ZMod 2) B) {F : Finset E} {v : V} (h : C.syn F v ≠ 0) : ∃ e ∈ F, C.H e v ≠ 0 := by
  rw [syn_apply] at h
  exact exists_ne_zero_of_sum_ne_zero h

variable [Fintype E]

open Classical in
/-- **Any code, a certificate of one number.**  `b e` are factors of the mechanisms.  Suppose that at every detector the factors of the mechanisms
that trigger it, one of them left out, add up to at most `q ≤ 1`, and that every minimal logical set has at least `d` elements.  Then the
products over the minimal logical sets add up to at most `q ^ (d - 1)` times the sum of the factors of the mechanisms that change an observable. -/
theorem sum_minimal_le_pow (C : Code E (V → ZMod 2) B) {b : E → ℝ} (hb : ∀ e, 0 ≤ b e) {q : ℝ} (hq0 : 0 ≤ q) (hq1 : q ≤ 1)
    (hq : ∀ v e', C.H e' v ≠ 0 → ∑ e with C.H e v ≠ 0 ∧ e ≠ e', b e ≤ q) {d : ℕ} (hd : ∀ P, C.Minimal P → d ≤ P.card) :
    ∑ P ∈ minimalSets C, ∏ e ∈ P, b e ≤ (∑ e with C.L e ≠ 0, b e) * q ^ (d - 1) := by
  -- the state is the set `U` that has been removed, and the least number `m` of elements that are left
  let T : Finset E × ℕ → Finset (Finset E) := fun i =>
    univ.filter fun R => i.1.Nonempty ∧ Disjoint i.1 R ∧ C.Minimal (i.1 ∪ R) ∧ i.2 ≤ R.card
  have hT : ∀ U m R, R ∈ T (U, m) ↔ U.Nonempty ∧ Disjoint U R ∧ C.Minimal (U ∪ R) ∧ m ≤ R.card := by
    intro U m R
    simp only [T, mem_filter, mem_univ, true_and]
  have h1 : ∀ i, ∑ R ∈ T i, ∏ e ∈ R, b e ≤ q ^ i.2 := by
    refine sum_prod_le_of_steps T hb (fun i => q ^ i.2) (fun i => pow_nonneg hq0 _) ?_
    rintro ⟨U, m⟩
    by_cases hU : U.Nonempty
    swap
    · left
      exact ⟨fun R hR => absurd ((hT U m R).mp hR).1 hU, fun hR => absurd ((hT U m ∅).mp hR).1 hU⟩
    by_cases hs : C.syn U = 0
    · -- `U` is closed, so it is everything
      left
      have h2 : ∀ R, R ∈ T (U, m) → R = ∅ := by
        intro R hR
        obtain ⟨_, h3, h4, _⟩ := (hT U m R).mp hR
        have h5 : U = U ∪ R := C.eq_of_closed h4 subset_union_left hs hU
        have h6 : R ⊆ U := by
          rw [h5]
          exact subset_union_right
        exact (disjoint_self_iff_empty R).mp (disjoint_of_subset_left h6 h3)
      refine ⟨fun R hR => mem_singleton.mpr (h2 R hR), fun hR => ?_⟩
      have h3 : m ≤ (∅ : Finset E).card := ((hT U m ∅).mp hR).2.2.2
      rw [card_empty, Nat.le_zero] at h3
      show (1 : ℝ) ≤ q ^ m
      rw [h3, pow_zero]
    · -- some detector `v` has an event; `e'` is in `U` and triggers it, and an element of what is left must do so, too
      right
      obtain ⟨v, hv⟩ := Function.ne_iff.mp hs
      obtain ⟨e', he', hv'⟩ := exists_at C hv
      refine ⟨univ.filter fun e => C.H e v ≠ 0 ∧ e ≠ e', fun _ => q ^ (m - 1), ?_, ?_, ?_⟩
      · intro R hR
        obtain ⟨_, h3, h4, _⟩ := (hT U m R).mp hR
        have h5 : C.syn U + C.syn R = 0 := (sum_union (f := C.H) h3).symm.trans h4.1.1
        have h6 : C.syn R v ≠ 0 := by
          intro h7
          apply hv
          have h8 : C.syn U v + C.syn R v = 0 := congrFun h5 v
          rw [h7, add_zero] at h8
          exact h8
        obtain ⟨e, he, h7⟩ := exists_at C h6
        refine ⟨e, mem_filter.mpr ⟨mem_univ _, h7, ?_⟩, he⟩
        intro h8
        rw [h8] at he
        exact disjoint_left.mp h3 he' he
      · intro e _
        refine ⟨(insert e U, m - 1), ?_, le_rfl⟩
        intro R hR heR
        obtain ⟨_, h3, h4, h5⟩ := (hT U m R).mp hR
        refine (hT _ _ _).mpr ⟨insert_nonempty _ _, ?_, ?_, ?_⟩
        · rw [disjoint_left]
          intro x hx hx'
          rcases mem_insert.mp hx with h6 | h6
          · exact (mem_erase.mp hx').1 h6
          · exact disjoint_left.mp h3 h6 (mem_erase.mp hx').2
        · have h6 : insert e U ∪ R.erase e = U ∪ R := by
            rw [insert_union, ← union_insert, insert_erase heR]
          rw [h6]
          exact h4
        · rw [card_erase_of_mem heR]
          omega
      · show ∑ e with C.H e v ≠ 0 ∧ e ≠ e', b e * q ^ (m - 1) ≤ q ^ m
        rw [← sum_mul]
        calc (∑ e with C.H e v ≠ 0 ∧ e ≠ e', b e) * q ^ (m - 1) ≤ q * q ^ (m - 1) :=
              mul_le_mul_of_nonneg_right (hq v e' hv') (pow_nonneg hq0 _)
          _ = q ^ (m - 1 + 1) := by ring
          _ ≤ q ^ m := pow_le_pow_of_le_one hq0 hq1 (by omega)
  -- the first element is one that changes an observable
  refine (sum_prod_le_star hb (minimalSets C) (univ.filter fun e => C.L e ≠ 0) ?_).trans ?_
  · intro P hP
    have h2 : ∑ e ∈ P, C.L e ≠ 0 := (mem_minimalSets.mp hP).1.2
    obtain ⟨e, he, hL⟩ := exists_ne_zero_of_sum_ne_zero h2
    exact ⟨e, mem_filter.mpr ⟨mem_univ _, hL⟩, he⟩
  · rw [sum_mul]
    apply sum_le_sum
    intro e _
    have h2 : ∑ P ∈ minimalSets C with e ∈ P, ∏ x ∈ P.erase e, b x ≤ ∑ R ∈ T ({e}, d - 1), ∏ x ∈ R, b x := by
      apply sum_erase_le hb
      intro P hP heP
      have h3 := mem_minimalSets.mp hP
      refine (hT _ _ _).mpr ⟨singleton_nonempty e, ?_, ?_, ?_⟩
      · rw [disjoint_singleton_left]
        exact notMem_erase e P
      · have h4 : {e} ∪ P.erase e = P := by rw [← insert_eq, insert_erase heP]
        rw [h4]
        exact h3
      · rw [card_erase_of_mem heP]
        have h4 := hd P h3
        omega
    exact mul_le_mul_of_nonneg_left (h2.trans (h1 ({e}, d - 1))) (hb e)

open Classical in
/-- **Any code, any decoder, independent faults.**  Mechanism `e` is a fault with probability `q e ≤ p e < 1 / 2`; the weights are those of `p`;
`out` may know the faults and lie, only what it hands out has to pass the margin test.  If at every detector the numbers `2 √(p (1 - p))` of the
mechanisms that trigger it, one of them left out, add up to at most `r ≤ 1`, the error falls like `r ^ d`. -/
theorem any_decoder_bound_degree (C : Code E (V → ZMod 2) B) (p q : E → ℝ) (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1 / 2) (hq0 : ∀ e, 0 ≤ q e)
    (hq : ∀ e, q e ≤ p e) {r : ℝ} (hr0 : 0 ≤ r) (hr1 : r ≤ 1)
    (hr : ∀ v e', C.H e' v ≠ 0 → ∑ e with C.H e v ≠ 0 ∧ e ≠ e', 2 * Real.sqrt (p e * (1 - p e)) ≤ r) {d : ℕ}
    (hd : ∀ P, C.Minimal P → d ≤ P.card) (g : ℝ) (out : Finset E → Finset E) (hout : ∀ F, PassesMargin C (logit p) g F (out F)) :
    ∑ F with C.obs (out F) ≠ C.obs F, indep q F ≤
      Real.exp (g / 2) * ((∑ e with C.L e ≠ 0, 2 * Real.sqrt (p e * (1 - p e))) * r ^ (d - 1)) := by
  have hb : ∀ e, 0 ≤ 2 * Real.sqrt (p e * (1 - p e)) := fun e => mul_nonneg (by norm_num) (Real.sqrt_nonneg _)
  exact (any_decoder_bound C p q hp0 hp1 hq0 hq g out hout).trans
    (mul_le_mul_of_nonneg_left (sum_minimal_le_pow C hb hr0 hr1 hr hd) (Real.exp_pos _).le)

open Classical in
/-- **Any code, any decoder, correlated faults.**  All that is known of the noise is that the mechanisms of a set `S` are all faults with
probability at most `∏ p e`, for every `S`. -/
theorem any_decoder_bound_degree_correlated (C : Code E (V → ZMod 2) B) (p : E → ℝ) (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1)
    (μ : Finset E → ℝ) (hμ0 : ∀ F, 0 ≤ μ F) (hμ : ∀ S, ∑ F with S ⊆ F, μ F ≤ ∏ e ∈ S, p e) {r : ℝ} (hr0 : 0 ≤ r) (hr1 : r ≤ 1)
    (hr : ∀ v e', C.H e' v ≠ 0 → ∑ e with C.H e v ≠ 0 ∧ e ≠ e', (Real.sqrt (p e * (1 - p e)) + Real.sqrt (p e / (1 - p e))) ≤ r) {d : ℕ}
    (hd : ∀ P, C.Minimal P → d ≤ P.card) (g : ℝ) (out : Finset E → Finset E) (hout : ∀ F, PassesMargin C (logit p) g F (out F)) :
    ∑ F with C.obs (out F) ≠ C.obs F, μ F ≤
      Real.exp (g / 2) * ((∑ e with C.L e ≠ 0, (Real.sqrt (p e * (1 - p e)) + Real.sqrt (p e / (1 - p e)))) * r ^ (d - 1)) := by
  have hb : ∀ e, 0 ≤ Real.sqrt (p e * (1 - p e)) + Real.sqrt (p e / (1 - p e)) := fun e =>
    add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  exact (any_decoder_bound_correlated C p hp0 hp1 μ hμ0 hμ g out hout).trans
    (mul_le_mul_of_nonneg_left (sum_minimal_le_pow C hb hr0 hr1 hr hd) (Real.exp_pos _).le)

end AnyCode

/-! ### Graph, 4. Any weights -/

section Weights

variable {E A B : Type*} [DecidableEq E] [AddCommGroup A] [AddCommGroup B]

/-- The factor of a mechanism if the check has the weights `w`, any numbers, and the noise is only known through the bounds `q`.  The number `t` is
free; with `t = 1` and the weights of `q` it is about `2 √q`. -/
noncomputable def mechFactor (q w : E → ℝ) (t : ℝ) (e : E) : ℝ := q e * Real.exp (t * w e / 2) + Real.exp (-(t * w e / 2))

omit [DecidableEq E] in
theorem mechFactor_nonneg {q : E → ℝ} (hq0 : ∀ e, 0 ≤ q e) (w : E → ℝ) (t : ℝ) (e : E) : 0 ≤ mechFactor q w t e :=
  add_nonneg (mul_nonneg (hq0 e) (Real.exp_pos _).le) (Real.exp_pos _).le

omit [DecidableEq E] in
theorem wt_mul (t : ℝ) (w : E → ℝ) (F : Finset E) : wt (fun e => t * w e) F = t * wt w F := by
  unfold wt
  rw [mul_sum]

/-- the product of the factors of the faults `S` and of the rest of `P` -/
theorem prod_eq_tilt (w q : E → ℝ) {P S : Finset E} (hSP : S ⊆ P) :
    (∏ e ∈ S, q e * Real.exp (w e / 2)) * ∏ e ∈ P \ S, Real.exp (-(w e / 2)) = (∏ e ∈ S, q e) * tilt w P S := by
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

variable [Fintype E]

open Classical in
/-- One set `P`: the probability that the faults carry at least half of `w(P) - g` on it.  Add up over the part `S` of `P` that is faulty. -/
theorem heavy_prob_le (w : E → ℝ) {q : E → ℝ} (hq0 : ∀ e, 0 ≤ q e) {μ : Finset E → ℝ} (hμ0 : ∀ F, 0 ≤ μ F)
    (hμ : ∀ S, ∑ F with S ⊆ F, μ F ≤ ∏ e ∈ S, q e) (g : ℝ) (P : Finset E) :
    ∑ F with wt w P ≤ 2 * wt w (F ∩ P) + g, μ F ≤
      Real.exp (g / 2) * ∏ e ∈ P, (q e * Real.exp (w e / 2) + Real.exp (-(w e / 2))) := by
  have h3 : ∑ F with wt w P ≤ 2 * wt w (F ∩ P) + g, μ F ≤
      ∑ S ∈ P.powerset, if wt w P ≤ 2 * wt w S + g then ∏ e ∈ S, q e else 0 := by
    calc ∑ F with wt w P ≤ 2 * wt w (F ∩ P) + g, μ F
        = ∑ S ∈ P.powerset, ∑ F with (wt w P ≤ 2 * wt w (F ∩ P) + g) ∧ F ∩ P = S, μ F := by
          rw [← sum_fiberwise_of_maps_to (s := univ.filter fun F => wt w P ≤ 2 * wt w (F ∩ P) + g)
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
  rw [prod_add, mul_sum]
  apply sum_le_sum
  intro S hS
  have hSP := mem_powerset.mp hS
  have hpos : 0 ≤ ∏ e ∈ S, q e := prod_nonneg fun e _ => hq0 e
  rw [prod_eq_tilt w q hSP]
  split_ifs with hh
  · have h5 : 1 ≤ Real.exp (g / 2) * tilt w P S := tilt_ge _ (by rwa [inter_eq_left.mpr hSP])
    calc ∏ e ∈ S, q e ≤ (∏ e ∈ S, q e) * (Real.exp (g / 2) * tilt w P S) := le_mul_of_one_le_right hpos h5
      _ = _ := by ring
  · exact mul_nonneg (Real.exp_pos _).le (mul_nonneg hpos (tilt_pos _ _ _).le)

open Classical in
/-- **Any decoder, any weights.**  The check has the weights `w`, any numbers.  All that is known of the noise is that the mechanisms of a set `S` are
all faults with probability at most `∏ q e`, for every `S`.  For every `t ≥ 0` the margin costs a factor `exp (t g / 2)`. -/
theorem any_decoder_bound_weights (C : Code E A B) (w : E → ℝ) {q : E → ℝ} (hq0 : ∀ e, 0 ≤ q e) (μ : Finset E → ℝ) (hμ0 : ∀ F, 0 ≤ μ F)
    (hμ : ∀ S, ∑ F with S ⊆ F, μ F ≤ ∏ e ∈ S, q e) {t : ℝ} (ht : 0 ≤ t) (g : ℝ) (out : Finset E → Finset E)
    (hout : ∀ F, PassesMargin C w g F (out F)) :
    ∑ F with C.obs (out F) ≠ C.obs F, μ F ≤ Real.exp (t * g / 2) * ∑ P ∈ minimalSets C, ∏ e ∈ P, mechFactor q w t e := by
  have h1 : ∀ F, C.obs (out F) ≠ C.obs F →
      ∃ P ∈ minimalSets C, wt (fun e => t * w e) P ≤ 2 * wt (fun e => t * w e) (F ∩ P) + t * g := by
    intro F hF
    obtain ⟨P, hP, h⟩ := heavy_of_margin C w (hout F).1 hF (hout F).2
    refine ⟨P, mem_minimalSets.mpr hP, ?_⟩
    rw [wt_mul, wt_mul]
    linarith [mul_le_mul_of_nonneg_left h ht]
  calc ∑ F with C.obs (out F) ≠ C.obs F, μ F
      ≤ ∑ F ∈ (minimalSets C).biUnion fun P => univ.filter fun F =>
          wt (fun e => t * w e) P ≤ 2 * wt (fun e => t * w e) (F ∩ P) + t * g, μ F := by
        apply sum_le_sum_of_subset_of_nonneg
        · intro F hF
          obtain ⟨P, hP, h⟩ := h1 F (mem_filter.mp hF).2
          rw [mem_biUnion]
          exact ⟨P, hP, mem_filter.mpr ⟨mem_univ F, h⟩⟩
        · intro F _ _
          exact hμ0 F
    _ ≤ ∑ P ∈ minimalSets C, ∑ F with wt (fun e => t * w e) P ≤ 2 * wt (fun e => t * w e) (F ∩ P) + t * g, μ F :=
        sum_biUnion_le_sum μ hμ0
    _ ≤ ∑ P ∈ minimalSets C, Real.exp (t * g / 2) * ∏ e ∈ P, mechFactor q w t e :=
        sum_le_sum fun P _ => heavy_prob_le (fun e => t * w e) hq0 hμ0 hμ (t * g) P
    _ = _ := by rw [mul_sum]

open Classical in
/-- **Any code, any decoder, any weights: one number for all detectors.** -/
theorem any_decoder_bound_degree_weights {V : Type*} (C : Code E (V → ZMod 2) B) (w : E → ℝ) {q : E → ℝ} (hq0 : ∀ e, 0 ≤ q e)
    (μ : Finset E → ℝ) (hμ0 : ∀ F, 0 ≤ μ F) (hμ : ∀ S, ∑ F with S ⊆ F, μ F ≤ ∏ e ∈ S, q e) {t : ℝ} (ht : 0 ≤ t) {r : ℝ} (hr0 : 0 ≤ r)
    (hr1 : r ≤ 1) (hr : ∀ v e', C.H e' v ≠ 0 → ∑ e with C.H e v ≠ 0 ∧ e ≠ e', mechFactor q w t e ≤ r) {d : ℕ}
    (hd : ∀ P, C.Minimal P → d ≤ P.card) (g : ℝ) (out : Finset E → Finset E) (hout : ∀ F, PassesMargin C w g F (out F)) :
    ∑ F with C.obs (out F) ≠ C.obs F, μ F ≤
      Real.exp (t * g / 2) * ((∑ e with C.L e ≠ 0, mechFactor q w t e) * r ^ (d - 1)) :=
  (any_decoder_bound_weights C w hq0 μ hμ0 hμ ht g out hout).trans
    (mul_le_mul_of_nonneg_left (sum_minimal_le_pow C (mechFactor_nonneg hq0 w t) hr0 hr1 hr hd) (Real.exp_pos _).le)

end Weights

/-! ### Graph, 5. A decoding graph with two sides: a certificate with a number at every detector -/

/-- A decoding graph with two sides, one observable.  Every mechanism triggers at most two detectors.  One that flips the observable triggers a
single detector: it leads from there to the second side.  The other mechanisms with a single detector lead to the first side. -/
structure Graph (E V : Type*) where
  ends : E → Finset V
  two : ∀ e, (ends e).card ≤ 2
  L : E → ZMod 2
  side : ∀ e, L e ≠ 0 → (ends e).card = 1

/-- no event (`none`), or the event of a single detector -/
def event {V : Type*} [DecidableEq V] : Option V → V → ZMod 2
  | none => 0
  | some v => fun x => if x = v then 1 else 0

/-- the way in which a condition is decided does not change a sum -/
theorem sum_filter_inst {α : Type*} [Fintype α] (P : α → Prop) (i j : DecidablePred P) (f : α → ℝ) :
    ∑ x ∈ @Finset.filter α P i univ, f x = ∑ x ∈ @Finset.filter α P j univ, f x := by
  have h : i = j := Subsingleton.elim i j
  rw [h]

namespace Graph

variable {E V : Type*} [DecidableEq E] [DecidableEq V] (G : Graph E V)

/-- the graph as a code: the events of a mechanism are its ends -/
def code : Code E (V → ZMod 2) (ZMod 2) where
  H := fun e v => if v ∈ G.ends e then 1 else 0
  L := G.L
  selfA := fun a => funext fun v => self_zmod (a v)
  selfB := self_zmod

omit [DecidableEq E] in
/-- a mechanism that triggers `v` leads to a side or to one other detector -/
theorem ends_cases {e : E} {v : V} (hv : v ∈ G.ends e) : G.ends e = {v} ∨ ∃ u, u ≠ v ∧ G.ends e = {v, u} := by
  have h0 : 0 < (G.ends e).card := card_pos.mpr ⟨v, hv⟩
  have h2 := G.two e
  have h3 : (G.ends e).card = 1 ∨ (G.ends e).card = 2 := by omega
  rcases h3 with h | h
  · left
    obtain ⟨x, hx⟩ := card_eq_one.mp h
    rw [hx, mem_singleton] at hv
    rw [hx, hv]
  · right
    obtain ⟨x, y, hxy, hx⟩ := card_eq_two.mp h
    rw [hx, mem_insert, mem_singleton] at hv
    rcases hv with h4 | h4
    · exact ⟨y, by rw [h4]; exact hxy.symm, by rw [hx, h4]⟩
    · exact ⟨x, by rw [h4]; exact hxy, by rw [hx, h4]; exact pair_comm x y⟩

omit [DecidableEq E] in
theorem H_single {e : E} {v : V} (h : G.ends e = {v}) : G.code.H e = event (some v) := by
  funext x
  show (if x ∈ G.ends e then (1 : ZMod 2) else 0) = if x = v then 1 else 0
  rw [h]
  by_cases h1 : x = v
  · have h2 : x ∈ ({v} : Finset V) := mem_singleton.mpr h1
    rw [ite_eq_left h1, ite_eq_left h2]
  · have h2 : x ∉ ({v} : Finset V) := fun h3 => h1 (mem_singleton.mp h3)
    rw [ite_eq_right h1, ite_eq_right h2]

omit [DecidableEq E] in
theorem H_pair {e : E} {v u : V} (huv : u ≠ v) (h : G.ends e = {v, u}) : G.code.H e = event (some v) + event (some u) := by
  funext x
  show (if x ∈ G.ends e then (1 : ZMod 2) else 0) = (if x = v then 1 else 0) + (if x = u then 1 else 0)
  rw [h]
  by_cases h1 : x = v
  · have h2 : x ≠ u := fun h3 => huv (h3.symm.trans h1)
    have h3 : x ∈ ({v, u} : Finset V) := mem_insert.mpr (Or.inl h1)
    rw [ite_eq_left h1, ite_eq_right h2, ite_eq_left h3, add_zero]
  · by_cases h2 : x = u
    · have h3 : x ∈ ({v, u} : Finset V) := mem_insert.mpr (Or.inr (mem_singleton.mpr h2))
      rw [ite_eq_right h1, ite_eq_left h2, ite_eq_left h3, zero_add]
    · have h3 : x ∉ ({v, u} : Finset V) := fun h4 => (mem_insert.mp h4).elim h1 fun h5 => h2 (mem_singleton.mp h5)
      rw [ite_eq_right h1, ite_eq_right h2, ite_eq_right h3, add_zero]

omit [DecidableEq E] in
/-- a mechanism that leads to another detector does not flip the observable -/
theorem L_pair {e : E} {v u : V} (huv : u ≠ v) (h : G.ends e = {v, u}) : G.L e = 0 := by
  by_contra hL
  have h4 := G.side e hL
  rw [h, card_pair huv.symm] at h4
  omega

/-- The tails of a detector `v`: the sets whose only event is at `v`, that have no closed part and do not flip the observable; the simple paths
from `v` to the first side.  (`none`: the path has arrived.) -/
def Tail (o : Option V) (R : Finset E) : Prop := G.code.syn R = event o ∧ G.code.Free R ∧ G.code.obs R = 0

omit [DecidableEq E] in
theorem tail_none {R : Finset E} (h : G.Tail none R) : R = ∅ := h.2.1 R Subset.rfl h.1

omit [DecidableEq E] in
theorem start_of_minimal {P : Finset E} (hP : G.code.Minimal P) : ∃ e ∈ P, G.L e = 1 := by
  have h1 : ∑ e ∈ P, G.L e ≠ 0 := hP.1.2
  obtain ⟨e, he, hL⟩ := exists_ne_zero_of_sum_ne_zero h1
  exact ⟨e, he, one_of_ne_zero _ hL⟩

/-- **How a minimal logical set begins:** with a mechanism that flips the observable; the rest is a tail of the detector of that mechanism. -/
theorem tail_of_minimal {P : Finset E} (hP : G.code.Minimal P) {e : E} (he : e ∈ P) (hL : G.L e = 1) {u : V} (hu : G.ends e = {u}) :
    G.Tail (some u) (P.erase e) := by
  refine ⟨?_, G.code.free_erase hP he, ?_⟩
  · rw [G.code.syn_erase he, hP.1.1, add_zero, G.H_single hu]
  · have h1 : G.code.obs P = 1 := one_of_ne_zero _ hP.1.2
    have h2 : G.code.L e = 1 := hL
    rw [G.code.obs_erase he, h1, h2, self_zmod]

/-- **How a tail begins:** some element of it triggers `v`, and it does not flip the observable. -/
theorem tail_start {v : V} {R : Finset E} (hR : G.Tail (some v) R) : ∃ e ∈ R, v ∈ G.ends e ∧ G.L e = 0 := by
  have h1 : G.code.syn R v ≠ 0 := by
    rw [hR.1]
    show (if v = v then (1 : ZMod 2) else 0) ≠ 0
    rw [ite_eq_left (rfl : v = v)]
    exact one_ne_zero
  obtain ⟨e, he, h2⟩ := exists_at G.code h1
  have hv : v ∈ G.ends e := by
    by_contra h3
    exact h2 (ite_eq_right h3)
  refine ⟨e, he, hv, ?_⟩
  rcases G.ends_cases hv with h3 | ⟨u, huv, h3⟩
  · -- the rest is closed, so there is no rest
    have h4 : R.erase e = ∅ := by
      apply hR.2.1 _ (erase_subset _ _)
      rw [G.code.syn_erase he, hR.1, G.H_single h3, G.code.selfA]
    have h5 : G.code.obs (R.erase e) = G.code.L e + G.code.obs R := G.code.obs_erase he
    have h6 : G.code.obs (∅ : Finset E) = 0 := sum_empty
    rw [h4, h6, hR.2.2, add_zero] at h5
    exact h5.symm
  · exact G.L_pair huv h3

/-- **What is left after the first step:** nothing, or a tail of the other end. -/
theorem tail_step {v : V} {R : Finset E} (hR : G.Tail (some v) R) {e : E} (he : e ∈ R) (hL : G.L e = 0) :
    (G.ends e = {v} → G.Tail none (R.erase e)) ∧ ∀ u, u ≠ v → G.ends e = {v, u} → G.Tail (some u) (R.erase e) := by
  have ho : G.code.obs (R.erase e) = 0 := by
    have h1 : G.code.L e = 0 := hL
    rw [G.code.obs_erase he, hR.2.2, h1, add_zero]
  constructor
  · intro h
    refine ⟨?_, hR.2.1.erase e, ho⟩
    have h1 : event (V := V) none = 0 := rfl
    rw [G.code.syn_erase he, hR.1, G.H_single h, G.code.selfA, h1]
  · intro u huv h
    refine ⟨?_, hR.2.1.erase e, ho⟩
    rw [G.code.syn_erase he, hR.1, G.H_pair huv h, add_comm (event (some v)) (event (some u)), add_assoc, G.code.selfA, add_zero]

variable [Fintype E]

open Classical in
/-- the tails of a detector, as a finite family -/
noncomputable def tails (o : Option V) : Finset (Finset E) := univ.filter fun R => G.Tail o R

omit [DecidableEq E] in
theorem mem_tails {o : Option V} {R : Finset E} : R ∈ G.tails o ↔ G.Tail o R := by
  simp [tails]

/-- the sum over the tails; here the certificate has the product over the other ends of a mechanism, which is `1` if there are none -/
theorem sum_tails_le_prod {b : E → ℝ} (hb : ∀ e, 0 ≤ b e) {M : V → ℝ} (hM0 : ∀ v, 0 ≤ M v)
    (hM : ∀ v, ∑ e with v ∈ G.ends e ∧ G.L e = 0, b e * ∏ u ∈ (G.ends e).erase v, M u ≤ M v) (o : Option V) :
    ∑ R ∈ G.tails o, ∏ e ∈ R, b e ≤ o.elim 1 M := by
  refine sum_prod_le_of_steps G.tails hb (fun o => o.elim 1 M) ?_ ?_ o
  · intro o
    cases o with
    | none => exact zero_le_one
    | some v => exact hM0 v
  · intro o
    cases o with
    | none => exact Or.inl ⟨fun R hR => mem_singleton.mpr (G.tail_none (G.mem_tails.mp hR)), fun _ => le_rfl⟩
    | some v =>
      right
      refine ⟨univ.filter fun e => v ∈ G.ends e ∧ G.L e = 0, fun e => ∏ u ∈ (G.ends e).erase v, M u, ?_, ?_, hM v⟩
      · intro R hR
        obtain ⟨e, he, hv, hL⟩ := G.tail_start (G.mem_tails.mp hR)
        exact ⟨e, mem_filter.mpr ⟨mem_univ _, hv, hL⟩, he⟩
      · intro e he
        obtain ⟨_, hv, hL⟩ := mem_filter.mp he
        rcases G.ends_cases hv with h | ⟨u, huv, h⟩
        · refine ⟨none, fun R hR heR => G.mem_tails.mpr ((G.tail_step (G.mem_tails.mp hR) heR hL).1 h), ?_⟩
          have h1 : ∏ u ∈ (G.ends e).erase v, M u = 1 := by rw [h, erase_singleton, prod_empty]
          show (1 : ℝ) ≤ ∏ u ∈ (G.ends e).erase v, M u
          exact h1.ge
        · refine ⟨some u, fun R hR heR => G.mem_tails.mpr ((G.tail_step (G.mem_tails.mp hR) heR hL).2 u huv h), ?_⟩
          have h1 : ∏ u ∈ (G.ends e).erase v, M u = M u := by
            have h2 : v ∉ ({u} : Finset V) := fun h3 => huv (mem_singleton.mp h3).symm
            rw [h, erase_insert h2, prod_singleton]
          show M u ≤ ∏ u ∈ (G.ends e).erase v, M u
          exact h1.ge

variable [Fintype V]

omit [DecidableEq E] in
/-- the same certificate, written out: the mechanisms from `v` to the first side, and those from `v` to another detector `u` -/
theorem around_eq (b : E → ℝ) (M : V → ℝ) (v : V) :
    ∑ e with v ∈ G.ends e ∧ G.L e = 0, b e * ∏ u ∈ (G.ends e).erase v, M u =
      ∑ e with G.ends e = {v} ∧ G.L e = 0, b e + ∑ u with u ≠ v, ∑ e with G.ends e = {v, u}, b e * M u := by
  have h1 : ∑ u with u ≠ v, ∑ e with G.ends e = {v, u}, b e * M u =
      ∑ e, ∑ u with u ≠ v, (if G.ends e = {v, u} then b e * M u else 0) := by
    rw [sum_comm]
    apply sum_congr rfl
    intro u _
    rw [sum_filter]
  rw [h1, sum_filter, sum_filter, ← sum_add_distrib]
  apply sum_congr rfl
  intro e _
  by_cases hv : v ∈ G.ends e
  · rcases G.ends_cases hv with h | ⟨w, hw, h⟩
    · have h2 : ∀ u, u ≠ v → ¬ G.ends e = {v, u} := by
        intro u hu h3
        have h4 : u ∈ G.ends e := by
          rw [h3]
          exact mem_insert_of_mem (mem_singleton_self u)
        rw [h] at h4
        exact hu (mem_singleton.mp h4)
      have h5 : ∑ u with u ≠ v, (if G.ends e = {v, u} then b e * M u else 0) = 0 :=
        sum_eq_zero fun u hu => ite_eq_right (h2 u (mem_filter.mp hu).2)
      rw [h5, add_zero]
      by_cases hL : G.L e = 0
      · have c1 : v ∈ G.ends e ∧ G.L e = 0 := ⟨hv, hL⟩
        have c2 : G.ends e = {v} ∧ G.L e = 0 := ⟨h, hL⟩
        rw [ite_eq_left c1, ite_eq_left c2, h, erase_singleton, prod_empty, mul_one]
      · have c1 : ¬ (v ∈ G.ends e ∧ G.L e = 0) := fun h3 => hL h3.2
        have c2 : ¬ (G.ends e = {v} ∧ G.L e = 0) := fun h3 => hL h3.2
        rw [ite_eq_right c1, ite_eq_right c2]
    · have h6 : w ∈ G.ends e := by
        rw [h]
        exact mem_insert_of_mem (mem_singleton_self w)
      have c1 : v ∈ G.ends e ∧ G.L e = 0 := ⟨hv, G.L_pair hw h⟩
      have c2 : ¬ (G.ends e = {v} ∧ G.L e = 0) := by
        rintro ⟨h3, _⟩
        rw [h3] at h6
        exact hw (mem_singleton.mp h6)
      have h5 : ∑ u with u ≠ v, (if G.ends e = {v, u} then b e * M u else 0) = b e * M w := by
        rw [sum_eq_single w]
        · exact ite_eq_left h
        · intro u _ huw
          apply ite_eq_right
          intro h3
          rw [h3, mem_insert, mem_singleton] at h6
          rcases h6 with h4 | h4
          · exact hw h4
          · exact huw h4.symm
        · intro h3
          exact (h3 (mem_filter.mpr ⟨mem_univ w, hw⟩)).elim
      have h7 : v ∉ ({w} : Finset V) := fun h3 => hw (mem_singleton.mp h3).symm
      rw [h5, ite_eq_left c1, ite_eq_right c2, zero_add, h, erase_insert h7, prod_singleton]
  · have c1 : ¬ (v ∈ G.ends e ∧ G.L e = 0) := fun h => hv h.1
    have c2 : ¬ (G.ends e = {v} ∧ G.L e = 0) := by
      rintro ⟨h3, _⟩
      exact hv (by rw [h3]; exact mem_singleton_self v)
    have h5 : ∑ u with u ≠ v, (if G.ends e = {v, u} then b e * M u else 0) = 0 := by
      apply sum_eq_zero
      intro u _
      apply ite_eq_right
      intro h3
      exact hv (by rw [h3]; exact mem_insert_self v {u})
    rw [h5, ite_eq_right c1, ite_eq_right c2, add_zero]

/-- **The certificate, checked one detector at a time.**  `b e` is the factor of the mechanism `e`, `M v` a number at the detector `v`.  The
factors of the mechanisms that lead from `v` to the first side, plus those of the mechanisms that lead from `v` to another detector `u`, times
`M u`, add up to at most `M v`. -/
def Checked (b : E → ℝ) (M : V → ℝ) : Prop := (∀ v, 0 ≤ M v) ∧
  ∀ v, ∑ e with G.ends e = {v} ∧ G.L e = 0, b e + ∑ u with u ≠ v, ∑ e with G.ends e = {v, u}, b e * M u ≤ M v

variable {G}

/-- the sum over the tails of a detector is at most the number that stands there -/
theorem Checked.sum_tails_le {b : E → ℝ} {M : V → ℝ} (h : G.Checked b M) (hb : ∀ e, 0 ≤ b e) (v : V) :
    ∑ R ∈ G.tails (some v), ∏ e ∈ R, b e ≤ M v :=
  G.sum_tails_le_prod hb h.1 (fun v => by rw [G.around_eq]; exact h.2 v) (some v)

/-- **The sum over the minimal logical sets.**  (`∑ u ∈ G.ends e, M u` is `M` at the only end of `e`.) -/
theorem Checked.sum_minimal_le {b : E → ℝ} {M : V → ℝ} (h : G.Checked b M) (hb : ∀ e, 0 ≤ b e) :
    ∑ P ∈ minimalSets G.code, ∏ e ∈ P, b e ≤ ∑ e with G.L e = 1, b e * ∑ u ∈ G.ends e, M u := by
  refine (sum_prod_le_star hb (minimalSets G.code) (univ.filter fun e => G.L e = 1) ?_).trans ?_
  · intro P hP
    obtain ⟨e, he, hL⟩ := G.start_of_minimal (mem_minimalSets.mp hP)
    exact ⟨e, mem_filter.mpr ⟨mem_univ _, hL⟩, he⟩
  · apply sum_le_sum
    intro e he
    have hL : G.L e = 1 := (mem_filter.mp he).2
    obtain ⟨u, hu⟩ := card_eq_one.mp (G.side e (by rw [hL]; exact one_ne_zero))
    have h1 : ∑ u ∈ G.ends e, M u = M u := by rw [hu, sum_singleton]
    have h2 : ∑ P ∈ minimalSets G.code with e ∈ P, ∏ x ∈ P.erase e, b x ≤ ∑ R ∈ G.tails (some u), ∏ x ∈ R, b x := by
      apply sum_erase_le hb
      intro P hP heP
      exact G.mem_tails.mpr (G.tail_of_minimal (mem_minimalSets.mp hP) heP hL hu)
    rw [h1]
    exact mul_le_mul_of_nonneg_left (h2.trans (h.sum_tails_le hb u)) (hb e)

omit [DecidableEq E] in
/-- a certificate that counts the mechanisms of both sides is one, too; but its numbers do not fall with the distance from the first side -/
theorem checked_of_both_sides {b : E → ℝ} {M : V → ℝ} (hb : ∀ e, 0 ≤ b e) (hM0 : ∀ v, 0 ≤ M v)
    (hM : ∀ v, ∑ e with G.ends e = {v}, b e + ∑ u with u ≠ v, ∑ e with G.ends e = {v, u}, b e * M u ≤ M v) : G.Checked b M := by
  refine ⟨hM0, fun v => le_trans (add_le_add ?_ le_rfl) (hM v)⟩
  apply sum_le_sum_of_subset_of_nonneg
  · intro e he
    simp only [mem_filter, mem_univ, true_and] at he ⊢
    exact he.1
  · intro e _ _
    exact hb e

/-- **Any decoder on a decoding graph, checked detector by detector.**  Independent faults, `q e ≤ p e < 1 / 2`, weights of `p`; `out` may know the
faults and lie, only what it hands out has to pass the margin test. -/
theorem Checked.any_decoder_bound {p : E → ℝ} {M : V → ℝ} (hM : G.Checked (fun e => 2 * Real.sqrt (p e * (1 - p e))) M) (q : E → ℝ)
    (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1 / 2) (hq0 : ∀ e, 0 ≤ q e) (hq : ∀ e, q e ≤ p e) (g : ℝ) (out : Finset E → Finset E)
    (hout : ∀ F, PassesMargin G.code (logit p) g F (out F)) :
    ∑ F with G.code.obs (out F) ≠ G.code.obs F, indep q F ≤
      Real.exp (g / 2) * ∑ e with G.L e = 1, 2 * Real.sqrt (p e * (1 - p e)) * ∑ u ∈ G.ends e, M u := by
  have hb : ∀ e, 0 ≤ 2 * Real.sqrt (p e * (1 - p e)) := fun e => mul_nonneg (by norm_num) (Real.sqrt_nonneg _)
  exact (le_of_eq (sum_filter_inst _ _ _ _)).trans ((AnyDecoder.any_decoder_bound G.code p q hp0 hp1 hq0 hq g out hout).trans
    (mul_le_mul_of_nonneg_left (hM.sum_minimal_le hb) (Real.exp_pos _).le))

/-- **The same with correlated faults.** -/
theorem Checked.any_decoder_bound_correlated {p : E → ℝ} {M : V → ℝ}
    (hM : G.Checked (fun e => Real.sqrt (p e * (1 - p e)) + Real.sqrt (p e / (1 - p e))) M) (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1)
    (μ : Finset E → ℝ) (hμ0 : ∀ F, 0 ≤ μ F) (hμ : ∀ S, ∑ F with S ⊆ F, μ F ≤ ∏ e ∈ S, p e) (g : ℝ) (out : Finset E → Finset E)
    (hout : ∀ F, PassesMargin G.code (logit p) g F (out F)) :
    ∑ F with G.code.obs (out F) ≠ G.code.obs F, μ F ≤
      Real.exp (g / 2) * ∑ e with G.L e = 1, (Real.sqrt (p e * (1 - p e)) + Real.sqrt (p e / (1 - p e))) * ∑ u ∈ G.ends e, M u := by
  have hb : ∀ e, 0 ≤ Real.sqrt (p e * (1 - p e)) + Real.sqrt (p e / (1 - p e)) := fun e =>
    add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  exact (le_of_eq (sum_filter_inst _ _ _ _)).trans ((AnyDecoder.any_decoder_bound_correlated G.code p hp0 hp1 μ hμ0 hμ g out hout).trans
    (mul_le_mul_of_nonneg_left (hM.sum_minimal_le hb) (Real.exp_pos _).le))

/-- **The same for a check with any weights** `w`; the number `t ≥ 0` is free. -/
theorem Checked.any_decoder_bound_weights {q w : E → ℝ} {t : ℝ} {M : V → ℝ} (hM : G.Checked (mechFactor q w t) M) (hq0 : ∀ e, 0 ≤ q e)
    (μ : Finset E → ℝ) (hμ0 : ∀ F, 0 ≤ μ F) (hμ : ∀ S, ∑ F with S ⊆ F, μ F ≤ ∏ e ∈ S, q e) (ht : 0 ≤ t) (g : ℝ) (out : Finset E → Finset E)
    (hout : ∀ F, PassesMargin G.code w g F (out F)) :
    ∑ F with G.code.obs (out F) ≠ G.code.obs F, μ F ≤ Real.exp (t * g / 2) * ∑ e with G.L e = 1, mechFactor q w t e * ∑ u ∈ G.ends e, M u :=
  (le_of_eq (sum_filter_inst _ _ _ _)).trans ((AnyDecoder.any_decoder_bound_weights G.code w hq0 μ hμ0 hμ ht g out hout).trans
    (mul_le_mul_of_nonneg_left (hM.sum_minimal_le (mechFactor_nonneg hq0 w t)) (Real.exp_pos _).le))

variable (G)

/-- the graph without its observable: all mechanisms with a single detector lead to the same side -/
def forget : Graph E V where
  ends := G.ends
  two := G.two
  L := fun _ => 0
  side := fun _ h => absurd rfl h

open Classical in
/-- **All tails, to whichever side:** the sets whose only event is at `v` and that have no closed part.  Now the certificate has to count the
mechanisms of both sides. -/
theorem sum_all_tails_le {b : E → ℝ} {M : V → ℝ} (hb : ∀ e, 0 ≤ b e) (hM0 : ∀ v, 0 ≤ M v)
    (hM : ∀ v, ∑ e with G.ends e = {v}, b e + ∑ u with u ≠ v, ∑ e with G.ends e = {v, u}, b e * M u ≤ M v) (v : V) :
    ∑ R with (G.code.syn R = event (some v) ∧ G.code.Free R), ∏ e ∈ R, b e ≤ M v := by
  have h1 : G.forget.Checked b M := by
    refine ⟨hM0, fun v => ?_⟩
    have h2 : (univ.filter fun e => G.forget.ends e = {v} ∧ G.forget.L e = 0) = univ.filter fun e => G.ends e = {v} := by
      apply filter_congr
      intro e _
      exact ⟨fun h => h.1, fun h => ⟨h, rfl⟩⟩
    rw [h2]
    exact hM v
  have hsyn : ∀ Q, G.forget.code.syn Q = G.code.syn Q := fun Q => sum_congr rfl fun e _ => rfl
  refine le_trans (sum_le_sum_of_subset_of_nonneg ?_ fun R _ _ => prod_nonneg fun e _ => hb e) (h1.sum_tails_le hb v)
  intro R hR
  obtain ⟨_, h2, h3⟩ := mem_filter.mp hR
  refine G.forget.mem_tails.mpr ⟨?_, ?_, ?_⟩
  · rw [hsyn]
    exact h2
  · intro Q hQ h0
    rw [hsyn] at h0
    exact h3 Q hQ h0
  · exact sum_eq_zero fun e _ => rfl

omit [Fintype V] in
/-- **With the distance.**  If the numbers `2 √(p (1 - p))` of the mechanisms at a detector add up to at most `r < 1` everywhere and every minimal
logical set has at least `d` elements, the error of every decoder behind the margin is at most
`exp (g / 2) (∑ over the second side) r ^ (d - 1) / (1 - r)`.  (`any_decoder_bound_degree` is stronger: no denominator, any code.) -/
theorem any_decoder_bound_distance (p q : E → ℝ) (hp0 : ∀ e, 0 < p e) (hp1 : ∀ e, p e < 1 / 2) (hq0 : ∀ e, 0 ≤ q e) (hq : ∀ e, q e ≤ p e)
    {r : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1) (hr : ∀ v, ∑ e with v ∈ G.ends e, 2 * Real.sqrt (p e * (1 - p e)) ≤ r) {d : ℕ}
    (hd : ∀ P, G.code.Minimal P → d ≤ P.card) (g : ℝ) (out : Finset E → Finset E) (hout : ∀ F, PassesMargin G.code (logit p) g F (out F)) :
    ∑ F with G.code.obs (out F) ≠ G.code.obs F, indep q F ≤
      Real.exp (g / 2) * (∑ e with G.L e = 1, 2 * Real.sqrt (p e * (1 - p e))) * (r ^ (d - 1) / (1 - r)) := by
  have hb : ∀ e, 0 ≤ 2 * Real.sqrt (p e * (1 - p e)) := fun e => mul_nonneg (by norm_num) (Real.sqrt_nonneg _)
  have h1 : ∀ v e', G.code.H e' v ≠ 0 → ∑ e with G.code.H e v ≠ 0 ∧ e ≠ e', 2 * Real.sqrt (p e * (1 - p e)) ≤ r := by
    intro v e' _
    refine le_trans (sum_le_sum_of_subset_of_nonneg ?_ fun e _ _ => hb e) (hr v)
    intro e he
    simp only [mem_filter, mem_univ, true_and] at he ⊢
    by_contra h2
    exact he.1 (ite_eq_right h2)
  have h2 := any_decoder_bound_degree G.code p q hp0 hp1 hq0 hq hr0 hr1.le h1 hd g out hout
  have h3 : ∀ inst : DecidablePred fun e => G.code.L e ≠ 0,
      @Finset.filter E (fun e => G.code.L e ≠ 0) inst univ = univ.filter fun e => G.L e = 1 := by
    intro inst
    ext e
    simp only [mem_filter, mem_univ, true_and]
    constructor
    · exact fun h => one_of_ne_zero _ h
    · intro h
      show G.L e ≠ 0
      rw [h]
      exact one_ne_zero
  rw [h3] at h2
  refine (le_of_eq (sum_filter_inst _ _ _ _)).trans (h2.trans ?_)
  rw [mul_assoc]
  apply mul_le_mul_of_nonneg_left _ (Real.exp_pos _).le
  apply mul_le_mul_of_nonneg_left _ (sum_nonneg fun e _ => hb e)
  rw [le_div_iff₀ (by linarith)]
  nlinarith [mul_nonneg (pow_nonneg hr0 (d - 1)) hr0]

/-! ### Graph, 6. A certificate with a memory

A tail leaves its detector for good.  So a state may remember detectors that have been left, or mechanisms that have been used, and count only
what can still come: the sums become smaller, as for walks that avoid their own last steps. -/

omit [Fintype E] [Fintype V] in
/-- if an element of a tail of `u` triggers another detector `v`, some part of the tail has its events at `u` and at `v` -/
theorem part_between {R : Finset E} : ∀ {u : V}, G.Tail (some u) R → ∀ {x : E} {v : V}, x ∈ R → v ∈ G.ends x → u ≠ v →
    ∃ Q, Q ⊆ R ∧ G.code.syn Q = event (some u) + event (some v) := by
  induction R using Finset.strongInductionOn with
  | _ R ih =>
    intro u hR x v hx hv huv
    obtain ⟨e, he, hue, hL⟩ := G.tail_start hR
    rcases G.ends_cases hue with h | ⟨w, hwu, h⟩
    · -- the tail is `{e}`
      have h1 := G.tail_none ((G.tail_step hR he hL).1 h)
      by_cases hxe : x = e
      · rw [hxe, h] at hv
        exact absurd (mem_singleton.mp hv).symm huv
      · have h2 : x ∈ R.erase e := mem_erase.mpr ⟨hxe, hx⟩
        rw [h1] at h2
        exact absurd h2 (notMem_empty x)
    · by_cases hwv : w = v
      · refine ⟨{e}, singleton_subset_iff.mpr he, ?_⟩
        have h1 : G.code.syn {e} = G.code.H e := sum_singleton _ _
        rw [h1, G.H_pair hwu h, hwv]
      · have h1 := (G.tail_step hR he hL).2 w hwu h
        have hxe : x ≠ e := by
          intro h2
          rw [h2, h, mem_insert, mem_singleton] at hv
          rcases hv with h3 | h3
          · exact huv h3.symm
          · exact hwv h3.symm
        obtain ⟨Q, hQ, hs⟩ := ih (R.erase e) (erase_ssubset he) h1 (mem_erase.mpr ⟨hxe, hx⟩) hv hwv
        have heQ : e ∉ Q := fun h2 => notMem_erase e R (hQ h2)
        refine ⟨insert e Q, insert_subset he (hQ.trans (erase_subset _ _)), ?_⟩
        have h2 : G.code.syn (insert e Q) = G.code.H e + G.code.syn Q := sum_insert heQ
        rw [h2, G.H_pair hwu h, hs, add_assoc, ← add_assoc (event (some w)), G.code.selfA, zero_add]

omit [Fintype E] [Fintype V] in
/-- **A tail leaves its detector for good:** after the first step nothing triggers it again. -/
theorem leaves {v u : V} {R : Finset E} (hR : G.Tail (some v) R) {e : E} (he : e ∈ R) (hL : G.L e = 0) (huv : u ≠ v) (h : G.ends e = {v, u})
    {x : E} (hx : x ∈ R.erase e) : v ∉ G.ends x := by
  intro hv
  obtain ⟨Q, hQ, hs⟩ := G.part_between ((G.tail_step hR he hL).2 u huv h) hx hv huv
  have heQ : e ∉ Q := fun h2 => notMem_erase e R (hQ h2)
  have h2 : G.code.syn (insert e Q) = G.code.H e + G.code.syn Q := sum_insert heQ
  have h3 : G.code.syn (insert e Q) = 0 := by
    rw [h2, G.H_pair huv h, hs, add_comm (event (some u)) (event (some v)), G.code.selfA]
  exact (insert_nonempty e Q).ne_empty (hR.2.1 _ (insert_subset he (hQ.trans (erase_subset _ _))) h3)

/-- **A memory.**  A state `s` stands at the detector `pos s` and knows that the mechanisms of `ban s` do not come any more.  `go s e u` is the next
state if `e` leads to `u`; what is banned there was banned before, or triggers the detector that has just been left. -/
structure Memory (σ : Type*) where
  pos : σ → V
  ban : σ → Finset E
  go : σ → E → V → σ
  pos_go : ∀ s e u, pos (go s e u) = u
  ban_go : ∀ s e u x, G.ends e = {pos s, u} → x ∈ ban (go s e u) → x ∈ ban s ∨ pos s ∈ G.ends x

/-- no memory at all -/
def noMemory : G.Memory V where
  pos := id
  ban := fun _ => ∅
  go := fun _ _ u => u
  pos_go := fun _ _ _ => rfl
  ban_go := fun _ _ _ _ _ h => absurd h (notMem_empty _)

/-- the last detector: nothing that triggers it comes any more -/
def lastDetector : G.Memory (V × Option V) where
  pos := Prod.fst
  ban := fun s => s.2.elim ∅ fun v => univ.filter fun x => v ∈ G.ends x
  go := fun s _ u => (u, some s.1)
  pos_go := fun _ _ _ => rfl
  ban_go := fun _ _ _ _ _ h => Or.inr (mem_filter.mp h).2

variable {G}

/-- **The certificate with a memory.**  The product over the other ends of `e` is `1` if `e` leads to the first side and `M (go s e u)` if it leads
to `u`. -/
def Memory.Checked {σ : Type*} (m : G.Memory σ) (b : E → ℝ) (M : σ → ℝ) : Prop := (∀ s, 0 ≤ M s) ∧
  ∀ s, ∑ e with m.pos s ∈ G.ends e ∧ G.L e = 0 ∧ e ∉ m.ban s, b e * ∏ u ∈ (G.ends e).erase (m.pos s), M (m.go s e u) ≤ M s

omit [Fintype V] in
open Classical in
theorem Memory.Checked.sum_tails_le {σ : Type*} {m : G.Memory σ} {b : E → ℝ} {M : σ → ℝ} (h : m.Checked b M) (hb : ∀ e, 0 ≤ b e) (s : σ) :
    ∑ R with (G.Tail (some (m.pos s)) R ∧ Disjoint (m.ban s) R), ∏ e ∈ R, b e ≤ M s := by
  let T : Option σ → Finset (Finset E) := fun o => o.elim {∅} fun s => univ.filter fun R => G.Tail (some (m.pos s)) R ∧ Disjoint (m.ban s) R
  have hT : ∀ s R, R ∈ T (some s) ↔ G.Tail (some (m.pos s)) R ∧ Disjoint (m.ban s) R := by
    intro s R
    show R ∈ univ.filter (fun R => G.Tail (some (m.pos s)) R ∧ Disjoint (m.ban s) R) ↔ _
    simp only [mem_filter, mem_univ, true_and]
  refine sum_prod_le_of_steps T hb (fun o => o.elim 1 M) ?_ ?_ (some s)
  · intro o
    cases o with
    | none => exact zero_le_one
    | some s => exact h.1 s
  · intro o
    cases o with
    | none => exact Or.inl ⟨Subset.rfl, fun _ => le_rfl⟩
    | some s =>
      right
      refine ⟨univ.filter fun e => m.pos s ∈ G.ends e ∧ G.L e = 0 ∧ e ∉ m.ban s,
        fun e => ∏ u ∈ (G.ends e).erase (m.pos s), M (m.go s e u), ?_, ?_, h.2 s⟩
      · intro R hR
        obtain ⟨hR, hd⟩ := (hT s R).mp hR
        obtain ⟨e, he, hv, hL⟩ := G.tail_start hR
        exact ⟨e, mem_filter.mpr ⟨mem_univ _, hv, hL, fun h1 => disjoint_left.mp hd h1 he⟩, he⟩
      · intro e he
        obtain ⟨_, hv, hL, _⟩ := mem_filter.mp he
        rcases G.ends_cases hv with h1 | ⟨u, huv, h1⟩
        · refine ⟨none, fun R hR heR => ?_, ?_⟩
          · exact mem_singleton.mpr (G.tail_none ((G.tail_step ((hT s R).mp hR).1 heR hL).1 h1))
          · have h2 : ∏ u ∈ (G.ends e).erase (m.pos s), M (m.go s e u) = 1 := by rw [h1, erase_singleton, prod_empty]
            show (1 : ℝ) ≤ ∏ u ∈ (G.ends e).erase (m.pos s), M (m.go s e u)
            exact h2.ge
        · refine ⟨some (m.go s e u), fun R hR heR => ?_, ?_⟩
          · obtain ⟨h2, hd⟩ := (hT s R).mp hR
            refine (hT _ _).mpr ⟨?_, ?_⟩
            · rw [m.pos_go]
              exact (G.tail_step h2 heR hL).2 u huv h1
            · rw [disjoint_left]
              intro x hx hxR
              rcases m.ban_go s e u x h1 hx with h3 | h3
              · exact disjoint_left.mp hd h3 (mem_erase.mp hxR).2
              · exact G.leaves h2 heR hL huv h1 hxR h3
          · have h2 : ∏ u ∈ (G.ends e).erase (m.pos s), M (m.go s e u) = M (m.go s e u) := by
              have h3 : m.pos s ∉ ({u} : Finset V) := fun h4 => huv (mem_singleton.mp h4).symm
              rw [h1, erase_insert h3, prod_singleton]
            show M (m.go s e u) ≤ ∏ u ∈ (G.ends e).erase (m.pos s), M (m.go s e u)
            exact h2.ge

omit [Fintype V] in
/-- **The sum over the minimal logical sets, with a memory.**  `start e` is the state after the first step from the second side; it may ban `e`. -/
theorem Memory.Checked.sum_minimal_le {σ : Type*} {m : G.Memory σ} {b : E → ℝ} {M : σ → ℝ} (h : m.Checked b M) (hb : ∀ e, 0 ≤ b e)
    (start : E → σ) (hstart : ∀ e, G.L e = 1 → G.ends e = {m.pos (start e)} ∧ m.ban (start e) ⊆ {e}) :
    ∑ P ∈ minimalSets G.code, ∏ e ∈ P, b e ≤ ∑ e with G.L e = 1, b e * M (start e) := by
  classical
  refine (sum_prod_le_star hb (minimalSets G.code) (univ.filter fun e => G.L e = 1) ?_).trans ?_
  · intro P hP
    obtain ⟨e, he, hL⟩ := G.start_of_minimal (mem_minimalSets.mp hP)
    exact ⟨e, mem_filter.mpr ⟨mem_univ _, hL⟩, he⟩
  · apply sum_le_sum
    intro e he
    have hL : G.L e = 1 := (mem_filter.mp he).2
    obtain ⟨hu, hban⟩ := hstart e hL
    refine mul_le_mul_of_nonneg_left (le_trans (sum_erase_le hb ?_) (h.sum_tails_le hb (start e))) (hb e)
    intro P hP heP
    refine mem_filter.mpr ⟨mem_univ _, G.tail_of_minimal (mem_minimalSets.mp hP) heP hL hu, ?_⟩
    rw [disjoint_left]
    intro x hx hxP
    exact (mem_erase.mp hxP).1 (mem_singleton.mp (hban hx))

omit [Fintype V] in
/-- **Any decoder, any weights, a certificate with a memory.** -/
theorem Memory.Checked.any_decoder_bound {σ : Type*} {m : G.Memory σ} {q w : E → ℝ} {t : ℝ} {M : σ → ℝ} (h : m.Checked (mechFactor q w t) M)
    (start : E → σ) (hstart : ∀ e, G.L e = 1 → G.ends e = {m.pos (start e)} ∧ m.ban (start e) ⊆ {e}) (hq0 : ∀ e, 0 ≤ q e)
    (μ : Finset E → ℝ) (hμ0 : ∀ F, 0 ≤ μ F) (hμ : ∀ S, ∑ F with S ⊆ F, μ F ≤ ∏ e ∈ S, q e) (ht : 0 ≤ t) (g : ℝ) (out : Finset E → Finset E)
    (hout : ∀ F, PassesMargin G.code w g F (out F)) :
    ∑ F with G.code.obs (out F) ≠ G.code.obs F, μ F ≤ Real.exp (t * g / 2) * ∑ e with G.L e = 1, mechFactor q w t e * M (start e) :=
  (le_of_eq (sum_filter_inst _ _ _ _)).trans ((AnyDecoder.any_decoder_bound_weights G.code w hq0 μ hμ0 hμ ht g out hout).trans
    (mul_le_mul_of_nonneg_left (h.sum_minimal_le (mechFactor_nonneg hq0 w t) start hstart) (Real.exp_pos _).le))

end Graph

/-! ### Graph, 7. Shortcuts

Among the minimal logical sets on which the faults are heavy take one with the fewest elements.  No part of it, with two elements or more, can be
replaced by a single mechanism that has the same effect and costs no more. -/

section Shortcuts

variable {E A B : Type*} [DecidableEq E] [AddCommGroup A] [AddCommGroup B]

/-- Some part `R` of `P`, with two elements or more, has the effect of a single mechanism `h`, and `h` costs no more than `R` does.  `F` are the
faults: an element of `R` that is a fault costs `- w`, the others cost `w`. -/
def Shortcut (C : Code E A B) (w : E → ℝ) (F P : Finset E) : Prop :=
  ∃ R, R ⊆ P ∧ 2 ≤ R.card ∧ ∃ h, C.H h = C.syn R ∧ C.L h = C.obs R ∧ w h ≤ wt w (R \ F) - wt w (R ∩ F)

variable {C : Code E A B} {w : E → ℝ}

/-- only the faults on `P` matter, and a part of a set without shortcuts has none -/
theorem Shortcut.mono {F F' P P' : Finset E} (h : Shortcut C w F P) (hP : P ⊆ P') (hF : F ∩ P = F' ∩ P) : Shortcut C w F' P' := by
  obtain ⟨R, hR, hc, x, h1, h2, h3⟩ := h
  have h4 : R ∩ F = R ∩ F' := by
    ext e
    simp only [mem_inter]
    constructor
    · rintro ⟨he, heF⟩
      have h5 : e ∈ F' ∩ P := by
        rw [← hF]
        exact mem_inter.mpr ⟨heF, hR he⟩
      exact ⟨he, (mem_inter.mp h5).1⟩
    · rintro ⟨he, heF⟩
      have h5 : e ∈ F ∩ P := by
        rw [hF]
        exact mem_inter.mpr ⟨heF, hR he⟩
      exact ⟨he, (mem_inter.mp h5).1⟩
  have h5 : R \ F = R \ F' := by rw [← sdiff_inter_self_left R F, h4, sdiff_inter_self_left]
  exact ⟨R, hR.trans hP, hc, x, h1, h2, by rw [← h5, ← h4]; exact h3⟩

/-- a mechanism with the effect of a part of a minimal logical set, a part of two elements or more, is not in that set -/
theorem notMem_of_effect {P R : Finset E} (hP : C.Minimal P) (hR : R ⊆ P) (hc : 2 ≤ R.card) {h : E} (h1 : C.H h = C.syn R)
    (h2 : C.L h = C.obs R) : h ∉ P := by
  intro hh
  by_cases hhR : h ∈ R
  · have h3 : C.syn (R.erase h) = 0 := by rw [C.syn_erase hhR, h1, C.selfA]
    have h4 : (R.erase h).Nonempty := by
      rw [← card_pos, card_erase_of_mem hhR]
      omega
    have h5 := C.eq_of_closed hP ((erase_subset h R).trans hR) h3 h4
    rw [← h5] at hh
    exact notMem_erase h R hh
  · have h3 : C.syn (insert h R) = 0 := by
      have h4 : C.syn (insert h R) = C.H h + C.syn R := sum_insert hhR
      rw [h4, h1, C.selfA]
    have h5 := C.eq_of_closed hP (insert_subset hh hR) h3 (insert_nonempty h R)
    apply hP.1.2
    rw [← h5]
    have h4 : C.obs (insert h R) = C.L h + C.obs R := sum_insert hhR
    rw [h4, h2, C.selfB]

/-- the shorter set is minimal, too -/
theorem replace_minimal {P R : Finset E} (hP : C.Minimal P) (hR : R ⊆ P) (hne : R.Nonempty) {h : E} (hh : h ∉ P) (h1 : C.H h = C.syn R)
    (h2 : C.L h = C.obs R) : C.Minimal (insert h (P \ R)) := by
  have h3 : h ∉ P \ R := fun h4 => hh (mem_sdiff.mp h4).1
  have hs : C.syn (insert h (P \ R)) = 0 := by
    have h4 : C.syn (insert h (P \ R)) = C.H h + C.syn (P \ R) := sum_insert h3
    have h5 : C.syn (P \ R) + C.syn R = C.syn P := sum_sdiff hR
    rw [h4, h1, add_comm, h5]
    exact hP.1.1
  have ho : C.obs (insert h (P \ R)) = C.obs P := by
    have h4 : C.obs (insert h (P \ R)) = C.L h + C.obs (P \ R) := sum_insert h3
    have h5 : C.obs (P \ R) + C.obs R = C.obs P := sum_sdiff hR
    rw [h4, h2, add_comm, h5]
  refine C.minimal_iff.mpr ⟨⟨hs, by rw [ho]; exact hP.1.2⟩, fun Q hQ h0 => ?_⟩
  have hQ1 : Q.erase h ⊆ P \ R := subset_insert_iff.mp hQ
  by_cases hhQ : h ∈ Q
  · right
    have h4 : Disjoint (Q.erase h) R := disjoint_of_subset_left hQ1 sdiff_disjoint
    have h5 : C.syn (Q.erase h ∪ R) = 0 := by
      have h6 : C.syn (Q.erase h ∪ R) = C.syn (Q.erase h) + C.syn R := sum_union h4
      rw [h6, C.syn_erase hhQ, h0, add_zero, h1, C.selfA]
    have h6 := C.eq_of_closed hP (union_subset (hQ1.trans sdiff_subset) hR) h5 (hne.mono subset_union_right)
    rw [← insert_erase hhQ, ← h6, union_sdiff_cancel_right h4]
  · left
    rw [erase_eq_of_notMem hhQ] at hQ1
    by_contra h4
    have h5 := C.eq_of_closed hP (hQ1.trans sdiff_subset) h0 (ne_empty_iff_nonempty.mp h4)
    obtain ⟨r, hr⟩ := hne
    have h6 : r ∈ Q := by
      rw [h5]
      exact hR hr
    exact (mem_sdiff.mp (hQ1 h6)).2 hr

/-- and the faults are heavy on it, too -/
theorem replace_heavy (hw : ∀ e, 0 ≤ w e) {F P R : Finset E} {g : ℝ} (hR : R ⊆ P) {h : E} (hh : h ∉ P)
    (hc : w h ≤ wt w (R \ F) - wt w (R ∩ F)) (hP : wt w P ≤ 2 * wt w (F ∩ P) + g) :
    wt w (insert h (P \ R)) ≤ 2 * wt w (F ∩ insert h (P \ R)) + g := by
  have h1 : wt w (insert h (P \ R)) = w h + wt w (P \ R) := sum_insert fun h4 => hh (mem_sdiff.mp h4).1
  have h2 : wt w P = wt w R + wt w (P \ R) := by
    have h3 := wt_split w P R
    rwa [inter_eq_right.mpr hR] at h3
  have h3 := wt_split w R F
  have h4 : wt w (F ∩ P) = wt w (R ∩ F) + wt w (F ∩ (P \ R)) := by
    have h5 := wt_split w (F ∩ P) R
    have h6 : F ∩ P ∩ R = R ∩ F := by rw [inter_assoc, inter_eq_right.mpr hR, inter_comm]
    have h7 : (F ∩ P) \ R = F ∩ (P \ R) := by
      ext e
      simp only [mem_inter, mem_sdiff]
      tauto
    rwa [h6, h7] at h5
  have h5 : wt w (F ∩ (P \ R)) ≤ wt w (F ∩ insert h (P \ R)) :=
    sum_le_sum_of_subset_of_nonneg (inter_subset_inter Subset.rfl (subset_insert _ _)) fun e _ _ => hw e
  linarith

variable [Fintype E]

/-- **A margin, without shortcuts.**  As `heavy_of_margin`; the weights are not negative. -/
theorem heavy_no_shortcut (C : Code E A B) {w : E → ℝ} (hw : ∀ e, 0 ≤ w e) {F R : Finset E} {g : ℝ} (hs : C.syn R = C.syn F)
    (ho : C.obs R ≠ C.obs F) (hm : ∀ Q, C.syn Q = C.syn R → C.obs Q ≠ C.obs R → wt w R ≤ wt w Q + g) :
    ∃ P, C.Minimal P ∧ wt w P ≤ 2 * wt w (F ∩ P) + g ∧ ¬ Shortcut C w F P := by
  classical
  obtain ⟨P₀, h1, h2⟩ := heavy_of_margin C w hs ho hm
  have hne : ((minimalSets C).filter fun P => wt w P ≤ 2 * wt w (F ∩ P) + g).Nonempty :=
    ⟨P₀, mem_filter.mpr ⟨mem_minimalSets.mpr h1, h2⟩⟩
  obtain ⟨P, hP, hmin⟩ := exists_min_image _ Finset.card hne
  obtain ⟨h3, h4⟩ := mem_filter.mp hP
  have h3 := mem_minimalSets.mp h3
  refine ⟨P, h3, h4, ?_⟩
  rintro ⟨Q, hQ, hc, h, h5, h6, h7⟩
  have hh := notMem_of_effect h3 hQ hc h5 h6
  have hQne : Q.Nonempty := card_pos.mp (by omega)
  have h8 := hmin (insert h (P \ Q))
    (mem_filter.mpr ⟨mem_minimalSets.mpr (replace_minimal h3 hQ hQne hh h5 h6), replace_heavy hw hQ hh h7 h4⟩)
  have h9 : (insert h (P \ Q)).card ≤ (P \ Q).card + 1 := card_insert_le _ _
  have h10 : (P \ Q).card + Q.card = P.card := card_sdiff_add_card_eq_card hQ
  omega

open Classical in
/-- whatever the noise `μ` is: add up over the minimal logical sets `P` and over the parts `S` of `P` that may be the faults on `P` -/
theorem star_sum_le (C : Code E A B) {w : E → ℝ} (hw : ∀ e, 0 ≤ w e) (μ : Finset E → ℝ) (hμ0 : ∀ F, 0 ≤ μ F) (g : ℝ) (out : Finset E → Finset E)
    (hout : ∀ F, PassesMargin C w g F (out F)) :
    ∑ F with C.obs (out F) ≠ C.obs F, μ F ≤
      ∑ P ∈ minimalSets C, ∑ S ∈ P.powerset with (wt w P ≤ 2 * wt w S + g ∧ ¬ Shortcut C w S P), ∑ F with F ∩ P = S, μ F := by
  have hcut : ∀ F P, Shortcut C w (F ∩ P) P → Shortcut C w F P := fun F P h => h.mono Subset.rfl (by rw [inter_assoc, inter_self])
  calc ∑ F with C.obs (out F) ≠ C.obs F, μ F
      ≤ ∑ F ∈ (minimalSets C).biUnion fun P => univ.filter fun F => wt w P ≤ 2 * wt w (F ∩ P) + g ∧ ¬ Shortcut C w (F ∩ P) P, μ F := by
        apply sum_le_sum_of_subset_of_nonneg
        · intro F hF
          obtain ⟨P, hP, h1, h2⟩ := heavy_no_shortcut C hw (hout F).1 (mem_filter.mp hF).2 (hout F).2
          rw [mem_biUnion]
          exact ⟨P, mem_minimalSets.mpr hP, mem_filter.mpr ⟨mem_univ F, h1, fun h3 => h2 (hcut F P h3)⟩⟩
        · intro F _ _
          exact hμ0 F
    _ ≤ ∑ P ∈ minimalSets C, ∑ F with (wt w P ≤ 2 * wt w (F ∩ P) + g ∧ ¬ Shortcut C w (F ∩ P) P), μ F := sum_biUnion_le_sum μ hμ0
    _ ≤ _ := by
        apply sum_le_sum
        intro P _
        rw [← sum_fiberwise_of_maps_to (s := univ.filter fun F => wt w P ≤ 2 * wt w (F ∩ P) + g ∧ ¬ Shortcut C w (F ∩ P) P)
          (t := P.powerset.filter fun S => wt w P ≤ 2 * wt w S + g ∧ ¬ Shortcut C w S P) (g := fun F => F ∩ P)
          (fun F hF => mem_filter.mpr ⟨mem_powerset.mpr inter_subset_right, (mem_filter.mp hF).2⟩)]
        apply sum_le_sum
        intro S _
        apply sum_le_sum_of_subset_of_nonneg
        · intro F hF
          exact mem_filter.mpr ⟨mem_univ F, (mem_filter.mp hF).2⟩
        · intro F _ _
          exact hμ0 F

open Classical in
/-- **Any code, any decoder, without shortcuts.**  `P` runs over the minimal logical sets and `S` over the parts of `P` that may be faulty: `S` is
heavy on `P`, and there is no shortcut.  (`wt w P ≤ 2 * wt w S + g` says that to add `P` costs at most `g`.)  All that is known of the noise is that
the mechanisms of a set `S` are all faults with probability at most `∏ q e`. -/
theorem any_decoder_bound_star (C : Code E A B) {w : E → ℝ} (hw : ∀ e, 0 ≤ w e) {q : E → ℝ} (μ : Finset E → ℝ) (hμ0 : ∀ F, 0 ≤ μ F)
    (hμ : ∀ S, ∑ F with S ⊆ F, μ F ≤ ∏ e ∈ S, q e) (g : ℝ) (out : Finset E → Finset E) (hout : ∀ F, PassesMargin C w g F (out F)) :
    ∑ F with C.obs (out F) ≠ C.obs F, μ F ≤
      ∑ P ∈ minimalSets C, ∑ S ∈ P.powerset with (wt w P ≤ 2 * wt w S + g ∧ ¬ Shortcut C w S P), ∏ e ∈ S, q e := by
  refine (star_sum_le C hw μ hμ0 g out hout).trans ?_
  apply sum_le_sum
  intro P _
  apply sum_le_sum
  intro S _
  refine (sum_le_sum_of_subset_of_nonneg ?_ fun F _ _ => hμ0 F).trans (hμ S)
  intro F hF
  refine mem_filter.mpr ⟨mem_univ F, ?_⟩
  rw [← (mem_filter.mp hF).2]
  exact inter_subset_left

open Classical in
/-- independent faults: the probability that the faults on `P` are exactly `S` -/
theorem indep_marginal (q : E → ℝ) {P S : Finset E} (hSP : S ⊆ P) :
    ∑ F with F ∩ P = S, indep q F = (∏ e ∈ S, q e) * ∏ e ∈ P \ S, (1 - q e) := by
  let f : E → ℝ := fun e => if e ∈ P ∧ e ∉ S then 0 else q e
  let k : E → ℝ := fun e => if e ∈ S then 0 else 1 - q e
  have h1 : ∀ F : Finset E, (if F ∩ P = S then indep q F else 0) = (∏ e ∈ F, f e) * ∏ e ∈ Fᶜ, k e := by
    intro F
    by_cases h : F ∩ P = S
    · rw [ite_eq_left h]
      unfold indep
      congr 1
      · apply prod_congr rfl
        intro e he
        refine (ite_eq_right ?_).symm
        rintro ⟨h2, h3⟩
        rw [← h] at h3
        exact h3 (mem_inter.mpr ⟨he, h2⟩)
      · apply prod_congr rfl
        intro e he
        refine (ite_eq_right fun h2 => ?_).symm
        rw [← h] at h2
        exact (mem_compl.mp he) (mem_inter.mp h2).1
    · rw [ite_eq_right h]
      symm
      by_cases h2 : F ∩ P ⊆ S
      · -- some element of `S` is not in `F`
        have h3 : ¬ S ⊆ F := fun h4 => h (Subset.antisymm h2 (subset_inter h4 hSP))
        obtain ⟨e, he, heF⟩ := not_subset.mp h3
        have h4 : ∏ e ∈ Fᶜ, k e = 0 := prod_eq_zero (mem_compl.mpr heF) (ite_eq_left he)
        rw [h4, mul_zero]
      · obtain ⟨e, he, heS⟩ := not_subset.mp h2
        have h4 : ∏ e ∈ F, f e = 0 := prod_eq_zero (mem_inter.mp he).1 (ite_eq_left ⟨(mem_inter.mp he).2, heS⟩)
        rw [h4, zero_mul]
  have h2 : ∀ e, f e + k e = if e ∈ P then (if e ∈ S then q e else 1 - q e) else 1 := by
    intro e
    by_cases hS : e ∈ S
    · have hP := hSP hS
      have h3 : ¬ (e ∈ P ∧ e ∉ S) := fun h4 => h4.2 hS
      show (if e ∈ P ∧ e ∉ S then 0 else q e) + (if e ∈ S then 0 else 1 - q e) = _
      rw [ite_eq_right h3, ite_eq_left hS, ite_eq_left hP, ite_eq_left hS, add_zero]
    · by_cases hP : e ∈ P
      · show (if e ∈ P ∧ e ∉ S then 0 else q e) + (if e ∈ S then 0 else 1 - q e) = _
        have h3 : e ∈ P ∧ e ∉ S := ⟨hP, hS⟩
        rw [ite_eq_left h3, ite_eq_right hS, ite_eq_left hP, ite_eq_right hS, zero_add]
      · show (if e ∈ P ∧ e ∉ S then 0 else q e) + (if e ∈ S then 0 else 1 - q e) = _
        have h3 : ¬ (e ∈ P ∧ e ∉ S) := fun h4 => hP h4.1
        rw [ite_eq_right h3, ite_eq_right hS, ite_eq_right hP]
        ring
  calc ∑ F with F ∩ P = S, indep q F = ∑ F, (if F ∩ P = S then indep q F else 0) := sum_filter _ _
    _ = ∑ F : Finset E, (∏ e ∈ F, f e) * ∏ e ∈ Fᶜ, k e := sum_congr rfl fun F _ => h1 F
    _ = ∏ e, (f e + k e) := (Fintype.prod_add f k).symm
    _ = ∏ e, (if e ∈ P then (if e ∈ S then q e else 1 - q e) else 1) := prod_congr rfl fun e _ => h2 e
    _ = ∏ e ∈ P, (if e ∈ S then q e else 1 - q e) := Finset.prod_ite_mem_eq P _
    _ = (∏ e ∈ S, q e) * ∏ e ∈ P \ S, (1 - q e) := by
        rw [← prod_sdiff hSP, mul_comm]
        congr 1
        · exact prod_congr rfl fun e he => ite_eq_left he
        · exact prod_congr rfl fun e he => ite_eq_right (mem_sdiff.mp he).2

open Classical in
/-- **The same with independent faults:** now also the elements of `P` that are not faulty count. -/
theorem any_decoder_bound_star_indep (C : Code E A B) {w : E → ℝ} (hw : ∀ e, 0 ≤ w e) {q : E → ℝ} (hq0 : ∀ e, 0 ≤ q e) (hq1 : ∀ e, q e ≤ 1) (g : ℝ)
    (out : Finset E → Finset E) (hout : ∀ F, PassesMargin C w g F (out F)) :
    ∑ F with C.obs (out F) ≠ C.obs F, indep q F ≤ ∑ P ∈ minimalSets C, ∑ S ∈ P.powerset with (wt w P ≤ 2 * wt w S + g ∧ ¬ Shortcut C w S P),
      (∏ e ∈ S, q e) * ∏ e ∈ P \ S, (1 - q e) :=
  (star_sum_le C hw (indep q) (indep_nonneg hq0 hq1) g out hout).trans
    (sum_le_sum fun _ _ => sum_le_sum fun _ hS => (indep_marginal q (mem_powerset.mp (mem_filter.mp hS).1)).le)

open Classical in
/-- **The factor of the margin.**  For every `t ≥ 0` the sum is at most `exp (t g / 2)` times one that does not depend on the margin. -/
theorem any_decoder_bound_star_weights (C : Code E A B) {w : E → ℝ} (hw : ∀ e, 0 ≤ w e) {q : E → ℝ} (hq0 : ∀ e, 0 ≤ q e) (μ : Finset E → ℝ)
    (hμ0 : ∀ F, 0 ≤ μ F) (hμ : ∀ S, ∑ F with S ⊆ F, μ F ≤ ∏ e ∈ S, q e) {t : ℝ} (ht : 0 ≤ t) (g : ℝ) (out : Finset E → Finset E)
    (hout : ∀ F, PassesMargin C w g F (out F)) :
    ∑ F with C.obs (out F) ≠ C.obs F, μ F ≤ Real.exp (t * g / 2) * ∑ P ∈ minimalSets C, ∑ S ∈ P.powerset with ¬ Shortcut C w S P,
      (∏ e ∈ S, q e * Real.exp (t * w e / 2)) * ∏ e ∈ P \ S, Real.exp (-(t * w e / 2)) := by
  refine (any_decoder_bound_star C hw μ hμ0 hμ g out hout).trans ?_
  rw [mul_sum]
  apply sum_le_sum
  intro P _
  rw [mul_sum]
  have h1 : ∀ S ∈ P.powerset.filter (fun S => wt w P ≤ 2 * wt w S + g ∧ ¬ Shortcut C w S P), ∏ e ∈ S, q e ≤
      Real.exp (t * g / 2) * ((∏ e ∈ S, q e * Real.exp (t * w e / 2)) * ∏ e ∈ P \ S, Real.exp (-(t * w e / 2))) := by
    intro S hS
    obtain ⟨h2, h3, _⟩ := mem_filter.mp hS
    have hSP := mem_powerset.mp h2
    have h4 : 1 ≤ Real.exp (t * g / 2) * tilt (fun e => t * w e) P S := by
      apply tilt_ge
      rw [inter_eq_left.mpr hSP, wt_mul, wt_mul]
      linarith [mul_le_mul_of_nonneg_left h3 ht]
    rw [prod_eq_tilt (fun e => t * w e) q hSP]
    calc ∏ e ∈ S, q e ≤ (∏ e ∈ S, q e) * (Real.exp (t * g / 2) * tilt (fun e => t * w e) P S) :=
          le_mul_of_one_le_right (prod_nonneg fun e _ => hq0 e) h4
      _ = _ := by ring
  refine (sum_le_sum h1).trans ?_
  apply sum_le_sum_of_subset_of_nonneg
  · intro S hS
    have h2 := mem_filter.mp hS
    exact mem_filter.mpr ⟨h2.1, h2.2.2⟩
  · intro S _ _
    exact mul_nonneg (Real.exp_pos _).le (mul_nonneg (prod_nonneg fun e _ => mul_nonneg (hq0 e) (Real.exp_pos _).le)
      (prod_nonneg fun e _ => (Real.exp_pos _).le))

end Shortcuts

/-! ### Graph, 8. A walker that sees shortcuts

Every mechanism of a logical set now carries a mark: is it a fault or not.  A walker takes one marked mechanism at a time, remembers some of the
last ones, and does not make a step that closes a shortcut. -/

section Marks

variable {E : Type*} [DecidableEq E]

/-- the mechanisms of a marked set -/
def support (Y : Finset (E × Bool)) : Finset E := Y.image Prod.fst

/-- those among them that are faults -/
def faulty (Y : Finset (E × Bool)) : Finset E := (Y.filter fun x => x.2 = true).image Prod.fst

/-- the set `P`, with marks on the faults `S` -/
def mark (P S : Finset E) : Finset (E × Bool) := P.image fun e => (e, decide (e ∈ S))

theorem mem_support {Y : Finset (E × Bool)} {e : E} : e ∈ support Y ↔ ∃ b, (e, b) ∈ Y := by
  unfold support
  rw [mem_image]
  constructor
  · rintro ⟨⟨a, b⟩, h, h1⟩
    have h2 : a = e := h1
    rw [h2] at h
    exact ⟨b, h⟩
  · rintro ⟨b, h⟩
    exact ⟨(e, b), h, rfl⟩

theorem mem_faulty {Y : Finset (E × Bool)} {e : E} : e ∈ faulty Y ↔ (e, true) ∈ Y := by
  unfold faulty
  rw [mem_image]
  constructor
  · rintro ⟨⟨a, b⟩, h, h1⟩
    obtain ⟨h2, h3⟩ := mem_filter.mp h
    have h4 : a = e := h1
    have h5 : b = true := h3
    rw [h4, h5] at h2
    exact h2
  · intro h
    exact ⟨(e, true), mem_filter.mpr ⟨h, rfl⟩, rfl⟩

theorem mem_mark {P S : Finset E} {x : E × Bool} : x ∈ mark P S ↔ x.1 ∈ P ∧ x.2 = decide (x.1 ∈ S) := by
  unfold mark
  rw [mem_image]
  constructor
  · rintro ⟨e, he, rfl⟩
    exact ⟨he, rfl⟩
  · rintro ⟨h1, h2⟩
    exact ⟨x.1, h1, Prod.ext rfl h2.symm⟩

theorem support_mark (P S : Finset E) : support (mark P S) = P := by
  ext e
  rw [mem_support]
  constructor
  · rintro ⟨b, h⟩
    exact (mem_mark.mp h).1
  · intro h
    exact ⟨decide (e ∈ S), mem_mark.mpr ⟨h, rfl⟩⟩

theorem faulty_mark {P S : Finset E} (h : S ⊆ P) : faulty (mark P S) = S := by
  ext e
  rw [mem_faulty, mem_mark]
  constructor
  · rintro ⟨_, h1⟩
    exact of_decide_eq_true h1.symm
  · intro h1
    exact ⟨h h1, (decide_eq_true h1).symm⟩

/-- no mechanism carries two marks -/
def OneMark (Y : Finset (E × Bool)) : Prop := ∀ x ∈ Y, ∀ y ∈ Y, x.1 = y.1 → x = y

theorem oneMark_mark (P S : Finset E) : OneMark (mark P S) := by
  intro x hx y hy h
  refine Prod.ext h ?_
  rw [(mem_mark.mp hx).2, (mem_mark.mp hy).2, h]

omit [DecidableEq E] in
theorem OneMark.mono {Y Y' : Finset (E × Bool)} (h : OneMark Y') (hY : Y ⊆ Y') : OneMark Y := fun x hx y hy => h x (hY hx) y (hY hy)

theorem support_mono {Y Y' : Finset (E × Bool)} (h : Y ⊆ Y') : support Y ⊆ support Y' := image_subset_image h

theorem support_erase {Y : Finset (E × Bool)} (h : OneMark Y) {x : E × Bool} (hx : x ∈ Y) : support (Y.erase x) = (support Y).erase x.1 := by
  ext e
  rw [mem_support, mem_erase, mem_support]
  constructor
  · rintro ⟨b, hb⟩
    obtain ⟨h1, h2⟩ := mem_erase.mp hb
    exact ⟨fun h3 => h1 (h (e, b) h2 x hx h3), b, h2⟩
  · rintro ⟨h1, b, hb⟩
    exact ⟨b, mem_erase.mpr ⟨fun h2 => h1 (congrArg Prod.fst h2), hb⟩⟩

/-- the factor of a marked mechanism -/
noncomputable def letter (q w : E → ℝ) (t : ℝ) (x : E × Bool) : ℝ :=
  if x.2 = true then q x.1 * Real.exp (t * w x.1 / 2) else Real.exp (-(t * w x.1 / 2))

omit [DecidableEq E] in
theorem letter_nonneg {q : E → ℝ} (hq0 : ∀ e, 0 ≤ q e) (w : E → ℝ) (t : ℝ) (x : E × Bool) : 0 ≤ letter q w t x := by
  unfold letter
  split_ifs
  · exact mul_nonneg (hq0 _) (Real.exp_pos _).le
  · exact (Real.exp_pos _).le

theorem prod_mark (q w : E → ℝ) (t : ℝ) {P S : Finset E} (h : S ⊆ P) :
    ∏ x ∈ mark P S, letter q w t x = (∏ e ∈ S, q e * Real.exp (t * w e / 2)) * ∏ e ∈ P \ S, Real.exp (-(t * w e / 2)) := by
  have hinj : ∀ a ∈ P, ∀ b ∈ P, (a, decide (a ∈ S)) = (b, decide (b ∈ S)) → a = b := fun a _ b _ h1 => congrArg Prod.fst h1
  have h2 : ∏ x ∈ mark P S, letter q w t x = ∏ e ∈ P, letter q w t (e, decide (e ∈ S)) :=
    prod_image fun a ha b hb h1 => hinj a ha b hb h1
  rw [h2, ← prod_sdiff h, mul_comm]
  congr 1
  · apply prod_congr rfl
    intro e he
    exact ite_eq_left (decide_eq_true he)
  · apply prod_congr rfl
    intro e he
    have h1 : ¬ decide (e ∈ S) = true := fun h2 => (mem_sdiff.mp he).2 (of_decide_eq_true h2)
    exact ite_eq_right h1

variable {A B : Type*} [AddCommGroup A] [AddCommGroup B]

/-- what the marked parts of a minimal logical set without shortcuts look like: one mark for each mechanism, no part without any effect, and no
shortcut -/
def Clean (C : Code E A B) (w : E → ℝ) (Y : Finset (E × Bool)) : Prop :=
  OneMark Y ∧ (∀ Q, Q ⊆ support Y → C.syn Q = 0 → C.obs Q = 0 → Q = ∅) ∧ ¬ Shortcut C w (faulty Y) (support Y)

variable {C : Code E A B} {w : E → ℝ}

theorem Clean.mono {Y Y' : Finset (E × Bool)} (h : Clean C w Y') (hY : Y ⊆ Y') : Clean C w Y := by
  obtain ⟨h1, h2, h3⟩ := h
  refine ⟨h1.mono hY, fun Q hQ => h2 Q (hQ.trans (support_mono hY)), fun h4 => h3 (h4.mono (support_mono hY) ?_)⟩
  ext e
  rw [mem_inter, mem_inter, mem_faulty, mem_faulty]
  constructor
  · rintro ⟨h5, h6⟩
    exact ⟨hY h5, h6⟩
  · rintro ⟨h5, h6⟩
    obtain ⟨b, hb⟩ := mem_support.mp h6
    have h7 : (e, b) = (e, true) := h1 (e, b) (hY hb) (e, true) h5 rfl
    rw [h7] at hb
    exact ⟨hb, h6⟩

theorem clean_mark {P S : Finset E} (hP : C.Minimal P) (hS : S ⊆ P) (h : ¬ Shortcut C w S P) : Clean C w (mark P S) := by
  refine ⟨oneMark_mark P S, fun Q hQ h0 ho => ?_, by rw [faulty_mark hS, support_mark]; exact h⟩
  rw [support_mark] at hQ
  by_contra hne
  have h1 := C.eq_of_closed hP hQ h0 (ne_empty_iff_nonempty.mp hne)
  rw [h1] at ho
  exact hP.1.2 ho

end Marks

/-- **A walker.**  A state `s` stands at the detector `pos s` and knows the marked mechanisms `known s`, some of those that it has taken.  `go s x u`
is the next state if the marked mechanism `x` leads to `u`; what is known there was known before, or is `x`.  (Example: the list of the last
steps.) -/
structure Walker (E V σ : Type*) [DecidableEq E] where
  pos : σ → V
  known : σ → Finset (E × Bool)
  go : σ → E × Bool → V → σ
  pos_go : ∀ s x u, pos (go s x u) = u
  known_go : ∀ s x u, known (go s x u) ⊆ insert x (known s)

/-- the states of a computed certificate: a detector, and the list of the last `n` marked steps, the newest first -/
def Walker.lastSteps (E V : Type*) [DecidableEq E] (n : ℕ) : Walker E V (V × List (E × Bool)) where
  pos := Prod.fst
  known := fun s => s.2.toFinset
  go := fun s x u => (u, (x :: s.2).take n)
  pos_go := fun _ _ _ => rfl
  known_go := by
    intro s x u y hy
    have h1 : y ∈ (x :: s.2).take n := List.mem_toFinset.mp hy
    rcases List.mem_cons.mp (List.mem_of_mem_take h1) with h2 | h2
    · exact mem_insert.mpr (Or.inl h2)
    · exact mem_insert_of_mem (List.mem_toFinset.mpr h2)

namespace Walker

variable {E V σ : Type*} [DecidableEq E] [DecidableEq V] [Fintype E]

open Classical in
/-- **The certificate of a walker.**  At every state the sum over the steps that are clean together with what is known, of the factor of the step
times the number of the next state (`1` if the step leads to the first side), is at most the number of the state. -/
def Checked (m : Walker E V σ) (G : Graph E V) (w : E → ℝ) (l : E × Bool → ℝ) (M : σ → ℝ) : Prop := (∀ s, 0 ≤ M s) ∧
  ∀ s, ∑ x with (m.pos s ∈ G.ends x.1 ∧ G.L x.1 = 0 ∧ Clean G.code w (insert x (m.known s))),
    l x * ∏ u ∈ (G.ends x.1).erase (m.pos s), M (m.go s x u) ≤ M s

variable {m : Walker E V σ} {G : Graph E V} {w : E → ℝ} {M : σ → ℝ}

open Classical in
/-- a computed certificate may count more steps than the clean ones: `steps s` is a list that contains them -/
theorem checked_of_more {l : E × Bool → ℝ} (hl : ∀ x, 0 ≤ l x) (hM0 : ∀ s, 0 ≤ M s) (steps : σ → Finset (E × Bool))
    (hsteps : ∀ s x, m.pos s ∈ G.ends x.1 → G.L x.1 = 0 → Clean G.code w (insert x (m.known s)) → x ∈ steps s)
    (h : ∀ s, ∑ x ∈ steps s, l x * ∏ u ∈ (G.ends x.1).erase (m.pos s), M (m.go s x u) ≤ M s) : m.Checked G w l M := by
  refine ⟨hM0, fun s => le_trans (sum_le_sum_of_subset_of_nonneg ?_ ?_) (h s)⟩
  · intro x hx
    obtain ⟨_, h1, h2, h3⟩ := mem_filter.mp hx
    exact hsteps s x h1 h2 h3
  · intro x _ _
    exact mul_nonneg (hl x) (prod_nonneg fun u _ => hM0 _)

open Classical in
theorem Checked.sum_tails_le {l : E × Bool → ℝ} (h : m.Checked G w l M) (hl : ∀ x, 0 ≤ l x) (s : σ) :
    ∑ R with (G.Tail (some (m.pos s)) (support R) ∧ Clean G.code w (m.known s ∪ R)), ∏ x ∈ R, l x ≤ M s := by
  let T : Option σ → Finset (Finset (E × Bool)) := fun o =>
    o.elim {∅} fun s => univ.filter fun R => G.Tail (some (m.pos s)) (support R) ∧ Clean G.code w (m.known s ∪ R)
  have hT : ∀ s R, R ∈ T (some s) ↔ G.Tail (some (m.pos s)) (support R) ∧ Clean G.code w (m.known s ∪ R) := by
    intro s R
    show R ∈ univ.filter (fun R => G.Tail (some (m.pos s)) (support R) ∧ Clean G.code w (m.known s ∪ R)) ↔ _
    simp only [mem_filter, mem_univ, true_and]
  refine sum_prod_le_of_steps T hl (fun o => o.elim 1 M) ?_ ?_ (some s)
  · intro o
    cases o with
    | none => exact zero_le_one
    | some s => exact h.1 s
  · intro o
    cases o with
    | none => exact Or.inl ⟨Subset.rfl, fun _ => le_rfl⟩
    | some s =>
      right
      refine ⟨univ.filter fun x => m.pos s ∈ G.ends x.1 ∧ G.L x.1 = 0 ∧ Clean G.code w (insert x (m.known s)),
        fun x => ∏ u ∈ (G.ends x.1).erase (m.pos s), M (m.go s x u), ?_, ?_, h.2 s⟩
      · intro R hR
        obtain ⟨hR, hc⟩ := (hT s R).mp hR
        obtain ⟨e, he, hv, hL⟩ := G.tail_start hR
        obtain ⟨b, hb⟩ := mem_support.mp he
        refine ⟨(e, b), mem_filter.mpr ⟨mem_univ _, hv, hL, hc.mono ?_⟩, hb⟩
        exact insert_subset (mem_union_right _ hb) subset_union_left
      · intro x hx
        obtain ⟨_, hv, hL, _⟩ := mem_filter.mp hx
        rcases G.ends_cases hv with h1 | ⟨u, huv, h1⟩
        · refine ⟨none, fun R hR hxR => ?_, ?_⟩
          · obtain ⟨h2, hc⟩ := (hT s R).mp hR
            have h3 : OneMark R := hc.1.mono subset_union_right
            have h4 := G.tail_none ((G.tail_step h2 (mem_support.mpr ⟨x.2, hxR⟩) hL).1 h1)
            rw [← support_erase h3 hxR] at h4
            exact mem_singleton.mpr (image_eq_empty.mp h4)
          · have h2 : ∏ u ∈ (G.ends x.1).erase (m.pos s), M (m.go s x u) = 1 := by rw [h1, erase_singleton, prod_empty]
            show (1 : ℝ) ≤ ∏ u ∈ (G.ends x.1).erase (m.pos s), M (m.go s x u)
            exact h2.ge
        · refine ⟨some (m.go s x u), fun R hR hxR => ?_, ?_⟩
          · obtain ⟨h2, hc⟩ := (hT s R).mp hR
            have h3 : OneMark R := hc.1.mono subset_union_right
            refine (hT _ _).mpr ⟨?_, hc.mono ?_⟩
            · rw [m.pos_go, support_erase h3 hxR]
              exact (G.tail_step h2 (mem_support.mpr ⟨x.2, hxR⟩) hL).2 u huv h1
            · exact union_subset ((m.known_go s x u).trans (insert_subset (mem_union_right _ hxR) subset_union_left))
                ((erase_subset x R).trans subset_union_right)
          · have h2 : ∏ u ∈ (G.ends x.1).erase (m.pos s), M (m.go s x u) = M (m.go s x u) := by
              have h3 : m.pos s ∉ ({u} : Finset V) := fun h4 => huv (mem_singleton.mp h4).symm
              rw [h1, erase_insert h3, prod_singleton]
            show M (m.go s x u) ≤ ∏ u ∈ (G.ends x.1).erase (m.pos s), M (m.go s x u)
            exact h2.ge

open Classical in
/-- **The sum over the minimal logical sets and their faulty parts, without shortcuts.**  `start x` is the state after the first step, from the
second side; it may know `x`. -/
theorem Checked.sum_minimal_le {q : E → ℝ} {t : ℝ} (h : m.Checked G w (letter q w t) M) (hq0 : ∀ e, 0 ≤ q e) (start : E × Bool → σ)
    (hstart : ∀ x, G.L x.1 = 1 → G.ends x.1 = {m.pos (start x)} ∧ m.known (start x) ⊆ {x}) :
    ∑ P ∈ minimalSets G.code, ∑ S ∈ P.powerset with ¬ Shortcut G.code w S P,
      (∏ e ∈ S, q e * Real.exp (t * w e / 2)) * ∏ e ∈ P \ S, Real.exp (-(t * w e / 2)) ≤
      ∑ x with G.L x.1 = 1, letter q w t x * M (start x) := by
  have hl := letter_nonneg hq0 w t
  let fam : Finset (Finset (E × Bool)) := univ.filter fun Y => G.code.Minimal (support Y) ∧ Clean G.code w Y
  have h1 : ∀ P ∈ minimalSets G.code, ∑ S ∈ P.powerset with ¬ Shortcut G.code w S P,
      (∏ e ∈ S, q e * Real.exp (t * w e / 2)) * ∏ e ∈ P \ S, Real.exp (-(t * w e / 2)) ≤ ∑ Y ∈ fam with support Y = P, ∏ x ∈ Y, letter q w t x := by
    intro P hP
    have hP' := mem_minimalSets.mp hP
    have hinj : ∀ S ∈ P.powerset.filter (fun S => ¬ Shortcut G.code w S P), ∀ S' ∈ P.powerset.filter (fun S => ¬ Shortcut G.code w S P),
        mark P S = mark P S' → S = S' := by
      intro S hS S' hS' h2
      rw [← faulty_mark (mem_powerset.mp (mem_filter.mp hS).1), h2, faulty_mark (mem_powerset.mp (mem_filter.mp hS').1)]
    have h2 : ∑ Y ∈ (P.powerset.filter fun S => ¬ Shortcut G.code w S P).image (mark P), ∏ x ∈ Y, letter q w t x =
        ∑ S ∈ P.powerset with ¬ Shortcut G.code w S P, ∏ x ∈ mark P S, letter q w t x :=
      sum_image fun S hS S' hS' h3 => hinj S hS S' hS' h3
    have h3 : ∑ S ∈ P.powerset with ¬ Shortcut G.code w S P,
        (∏ e ∈ S, q e * Real.exp (t * w e / 2)) * ∏ e ∈ P \ S, Real.exp (-(t * w e / 2)) =
        ∑ S ∈ P.powerset with ¬ Shortcut G.code w S P, ∏ x ∈ mark P S, letter q w t x :=
      sum_congr rfl fun S hS => (prod_mark q w t (mem_powerset.mp (mem_filter.mp hS).1)).symm
    rw [h3, ← h2]
    apply sum_le_sum_of_subset_of_nonneg
    · intro Y hY
      obtain ⟨S, hS, hSY⟩ := mem_image.mp hY
      obtain ⟨hS1, hS2⟩ := mem_filter.mp hS
      rw [← hSY]
      refine mem_filter.mpr ⟨mem_filter.mpr ⟨mem_univ _, ?_, clean_mark hP' (mem_powerset.mp hS1) hS2⟩, support_mark P S⟩
      rw [support_mark]
      exact hP'
    · intro Y _ _
      exact prod_nonneg fun x _ => hl x
  have h2 : ∑ P ∈ minimalSets G.code, ∑ Y ∈ fam with support Y = P, ∏ x ∈ Y, letter q w t x = ∑ Y ∈ fam, ∏ x ∈ Y, letter q w t x :=
    sum_fiberwise_of_maps_to (fun Y hY => mem_minimalSets.mpr (mem_filter.mp hY).2.1) _
  refine ((sum_le_sum h1).trans h2.le).trans ((sum_prod_le_star hl fam (univ.filter fun x => G.L x.1 = 1) ?_).trans ?_)
  · intro Y hY
    obtain ⟨e, he, hL⟩ := G.start_of_minimal (mem_filter.mp hY).2.1
    obtain ⟨b, hb⟩ := mem_support.mp he
    exact ⟨(e, b), mem_filter.mpr ⟨mem_univ _, hL⟩, hb⟩
  · apply sum_le_sum
    intro x hx
    have hL : G.L x.1 = 1 := (mem_filter.mp hx).2
    obtain ⟨hu, hk⟩ := hstart x hL
    refine mul_le_mul_of_nonneg_left (le_trans (sum_erase_le hl ?_) (h.sum_tails_le hl (start x))) (hl x)
    intro Y hY hxY
    obtain ⟨_, hP, hc⟩ := mem_filter.mp hY
    refine mem_filter.mpr ⟨mem_univ _, ?_, hc.mono ?_⟩
    · rw [support_erase hc.1 hxY]
      exact G.tail_of_minimal hP (mem_support.mpr ⟨x.2, hxY⟩) hL hu
    · exact union_subset (hk.trans (singleton_subset_iff.mpr hxY)) (erase_subset x Y)

/-- **Any decoder, any weights, a certificate that uses shortcuts.**  A graph with two sides; weights `w ≥ 0`; of the noise only the numbers `q` are
known.  Whatever the decoder is told and whatever it hands out behind the margin `g`, it errs with probability at most `exp (t g / 2)` times the
sum over the first steps. -/
theorem Checked.any_decoder_bound {q : E → ℝ} {t : ℝ} (h : m.Checked G w (letter q w t) M) (hw : ∀ e, 0 ≤ w e) (hq0 : ∀ e, 0 ≤ q e)
    (start : E × Bool → σ) (hstart : ∀ x, G.L x.1 = 1 → G.ends x.1 = {m.pos (start x)} ∧ m.known (start x) ⊆ {x}) (μ : Finset E → ℝ)
    (hμ0 : ∀ F, 0 ≤ μ F) (hμ : ∀ S, ∑ F with S ⊆ F, μ F ≤ ∏ e ∈ S, q e) (ht : 0 ≤ t) (g : ℝ) (out : Finset E → Finset E)
    (hout : ∀ F, PassesMargin G.code w g F (out F)) :
    ∑ F with G.code.obs (out F) ≠ G.code.obs F, μ F ≤ Real.exp (t * g / 2) * ∑ x with G.L x.1 = 1, letter q w t x * M (start x) :=
  (le_of_eq (sum_filter_inst _ _ _ _)).trans ((any_decoder_bound_star_weights G.code hw hq0 μ hμ0 hμ ht g out hout).trans
    (mul_le_mul_of_nonneg_left (h.sum_minimal_le hq0 start hstart) (Real.exp_pos _).le))

end Walker

/-! ### Graph, 9. The noise of a circuit

A circuit has places `i`, independent of each other, and at each of them at most one error.  The mechanisms are the different effects of single
errors.  No independence of the mechanisms is needed: the bound on the noise that all theorems above ask for holds with `q e` the sum, over all
places, of the probabilities of the errors with the effect `e`. -/

section Circuit

variable {I E : Type*} [Fintype I] [DecidableEq I] [Fintype E] [DecidableEq E]

open Classical in
/-- `r i (some e)` is the probability of an error with the effect `e` at the place `i`, and `r i none` that of no error (or of one without any effect).
The probability that every effect of `A` occurs somewhere is at most the product of the sums over the places. -/
theorem all_occur_le {r : I → Option E → ℝ} (hr0 : ∀ i x, 0 ≤ r i x) (hr1 : ∀ i, ∑ x, r i x = 1) (A : Finset E) :
    ∑ φ : I → Option E with (∀ e ∈ A, ∃ i, φ i = some e), ∏ i, r i (φ i) ≤ ∏ e ∈ A, ∑ i, r i (some e) := by
  have hnn : ∀ φ : I → Option E, 0 ≤ ∏ i, r i (φ i) := fun φ => prod_nonneg fun i _ => hr0 i _
  -- `j e` is a place where `e` occurs
  have h1 : (univ.filter fun φ : I → Option E => ∀ e ∈ A, ∃ i, φ i = some e) ⊆
      (univ : Finset (A → I)).biUnion fun j => univ.filter fun φ : I → Option E => ∀ e : A, φ (j e) = some e.1 := by
    intro φ hφ
    have h2 : ∀ e : A, ∃ i, φ i = some e.1 := fun e => (mem_filter.mp hφ).2 e.1 e.2
    choose j hj using h2
    exact mem_biUnion.mpr ⟨j, mem_univ _, mem_filter.mpr ⟨mem_univ _, hj⟩⟩
  have h2 : ∀ j : A → I, ∑ φ : I → Option E with (∀ e : A, φ (j e) = some e.1), ∏ i, r i (φ i) ≤ ∏ e : A, r (j e) (some e.1) := by
    intro j
    let t : I → Finset (Option E) := fun i => univ.filter fun x => ∀ e : A, j e = i → x = some e.1
    have ht : ∀ i x, x ∈ t i ↔ ∀ e : A, j e = i → x = some e.1 := by
      intro i x
      simp only [t, mem_filter, mem_univ, true_and]
    have h3 : (univ.filter fun φ : I → Option E => ∀ e : A, φ (j e) = some e.1) = Fintype.piFinset t := by
      ext φ
      rw [Fintype.mem_piFinset, mem_filter]
      constructor
      · rintro ⟨_, h⟩ i
        rw [ht]
        intro e he
        rw [← he]
        exact h e
      · intro h
        exact ⟨mem_univ _, fun e => (ht _ _).mp (h (j e)) e rfl⟩
    rw [h3, ← prod_univ_sum]
    by_cases hj : Function.Injective j
    · have hg0 : ∀ i, 0 ≤ ∑ x ∈ t i, r i x := fun i => sum_nonneg fun x _ => hr0 i x
      have hg1 : ∀ i, ∑ x ∈ t i, r i x ≤ 1 := by
        intro i
        rw [← hr1 i]
        exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun x _ _ => hr0 i x
      have h4 : ∏ i ∈ (univ : Finset A).image j, ∑ x ∈ t i, r i x = ∏ e : A, ∑ x ∈ t (j e), r (j e) x :=
        prod_image fun a _ b _ h => hj h
      rw [← prod_sdiff (subset_univ ((univ : Finset A).image j)), h4]
      have h5 : ∏ i ∈ univ \ (univ : Finset A).image j, ∑ x ∈ t i, r i x ≤ 1 :=
        (prod_le_prod₀ (fun i _ => hg0 i) fun i _ => hg1 i).trans (le_of_eq prod_const_one)
      refine (mul_le_of_le_one_left (prod_nonneg fun e _ => hg0 _) h5).trans ?_
      apply prod_le_prod₀
      · intro e _
        exact hg0 _
      · intro e _
        have h5 : t (j e) ⊆ {some e.1} := by
          intro x hx
          exact mem_singleton.mpr ((ht _ _).mp hx e rfl)
        refine (sum_le_sum_of_subset_of_nonneg h5 fun x _ _ => hr0 _ x).trans ?_
        rw [sum_singleton]
    · -- two effects at the same place: impossible
      have h4 : ∃ e e' : A, j e = j e' ∧ e ≠ e' := by
        by_contra h5
        apply hj
        intro e e' h6
        by_contra h7
        exact h5 ⟨e, e', h6, h7⟩
      obtain ⟨e, e', h5, hne⟩ := h4
      have h6 : t (j e) = ∅ := by
        apply eq_empty_of_forall_notMem
        intro x hx
        have h7 := (ht _ _).mp hx e rfl
        have h8 := (ht _ _).mp hx e' h5.symm
        rw [h7] at h8
        exact hne (Subtype.ext (Option.some.inj h8))
      have h7 : ∏ i, ∑ x ∈ t i, r i x = 0 := prod_eq_zero (mem_univ (j e)) (by rw [h6, sum_empty])
      rw [h7]
      exact prod_nonneg fun e _ => hr0 _ _
  calc ∑ φ : I → Option E with (∀ e ∈ A, ∃ i, φ i = some e), ∏ i, r i (φ i)
      ≤ ∑ φ ∈ (univ : Finset (A → I)).biUnion (fun j => univ.filter fun φ : I → Option E => ∀ e : A, φ (j e) = some e.1), ∏ i, r i (φ i) :=
        sum_le_sum_of_subset_of_nonneg h1 fun φ _ _ => hnn φ
    _ ≤ ∑ j : A → I, ∑ φ : I → Option E with (∀ e : A, φ (j e) = some e.1), ∏ i, r i (φ i) := sum_biUnion_le_sum _ hnn
    _ ≤ ∑ j : A → I, ∏ e : A, r (j e) (some e.1) := sum_le_sum fun j _ => h2 j
    _ = ∏ e : A, ∑ i, r i (some e.1) := by
        rw [prod_univ_sum, Fintype.piFinset_univ]
    _ = ∏ e ∈ A, ∑ i, r i (some e) := prod_coe_sort A fun e => ∑ i, r i (some e)

/-- the faults of a shot: the effects that occur at an odd number of places -/
def faultsOf (φ : I → Option E) : Finset E := univ.filter fun e => (univ.filter fun i => φ i = some e).card % 2 = 1

/-- **the noise of a circuit**, as a law of the set of faults -/
def circuitNoise (r : I → Option E → ℝ) (F : Finset E) : ℝ := ∑ φ : I → Option E with faultsOf φ = F, ∏ i, r i (φ i)

theorem circuitNoise_nonneg {r : I → Option E → ℝ} (hr0 : ∀ i x, 0 ≤ r i x) (F : Finset E) : 0 ≤ circuitNoise r F :=
  sum_nonneg fun _ _ => prod_nonneg fun i _ => hr0 i _

/-- **the noise of a circuit satisfies the condition of the theorems** `any_decoder_bound_correlated`, `any_decoder_bound_star`,
`Walker.Checked.any_decoder_bound` and the others -/
theorem circuitNoise_le {r : I → Option E → ℝ} (hr0 : ∀ i x, 0 ≤ r i x) (hr1 : ∀ i, ∑ x, r i x = 1) (S : Finset E) :
    ∑ F with S ⊆ F, circuitNoise r F ≤ ∏ e ∈ S, ∑ i, r i (some e) := by
  classical
  have h1 : ∑ F with S ⊆ F, circuitNoise r F = ∑ φ : I → Option E with S ⊆ faultsOf φ, ∏ i, r i (φ i) := by
    rw [← sum_fiberwise_of_maps_to (s := univ.filter fun φ : I → Option E => S ⊆ faultsOf φ) (t := univ.filter fun F => S ⊆ F)
      (g := faultsOf) (fun _ hφ => mem_filter.mpr ⟨mem_univ _, (mem_filter.mp hφ).2⟩)]
    apply sum_congr rfl
    intro F hF
    unfold circuitNoise
    apply sum_congr _ fun _ _ => rfl
    ext φ
    simp only [mem_filter, mem_univ, true_and]
    constructor
    · intro h
      exact ⟨by rw [h]; exact (mem_filter.mp hF).2, h⟩
    · exact fun h => h.2
  rw [h1]
  refine le_trans ?_ (all_occur_le hr0 hr1 S)
  apply sum_le_sum_of_subset_of_nonneg
  · intro φ hφ
    refine mem_filter.mpr ⟨mem_univ _, fun e he => ?_⟩
    have h2 := (mem_filter.mp ((mem_filter.mp hφ).2 he)).2
    have h3 : 0 < (univ.filter fun i => φ i = some e).card := by omega
    obtain ⟨i, hi⟩ := card_pos.mp h3
    exact ⟨i, (mem_filter.mp hi).2⟩
  · intro _ _ _
    exact prod_nonneg fun i _ => hr0 i _

omit [DecidableEq I] in
/-- the events of a shot are those of its faults, and so are the changes of the observables: what occurs twice cancels -/
theorem sum_faultsOf {K : Type*} [AddCommGroup K] (two : ∀ a : K, a + a = 0) (f : E → K) (φ : I → Option E) :
    ∑ e ∈ faultsOf φ, f e = ∑ i, (φ i).elim 0 f := by
  have h1 : ∀ i, (φ i).elim 0 f = ∑ e, if φ i = some e then f e else 0 := by
    intro i
    cases h : φ i with
    | none => simp
    | some x => simp
  have h2 : ∀ n : ℕ, ∀ a : K, n • a = if n % 2 = 1 then a else 0 := by
    intro n a
    have h3 : (2 : ℕ) • a = 0 := by rw [two_nsmul, two]
    conv_lhs => rw [← Nat.div_add_mod n 2, add_nsmul, mul_nsmul, h3, nsmul_zero, zero_add]
    rcases Nat.mod_two_eq_zero_or_one n with h4 | h4
    · rw [h4]
      simp
    · rw [h4]
      simp
  rw [sum_congr rfl fun i _ => h1 i, sum_comm]
  unfold faultsOf
  rw [sum_filter]
  apply sum_congr rfl
  intro e _
  rw [← sum_filter, sum_const, h2]

end Circuit

section KnowsMore

variable {E A B : Type*} [DecidableEq E] [AddCommGroup A] [AddCommGroup B]

omit [DecidableEq E] in
/-- a lightest explanation passes every margin: this is what the check puts in the place of an answer that does not pass -/
theorem lightest_passes (C : Code E A B) {w : E → ℝ} {g : ℝ} (hg : 0 ≤ g) {F R : Finset E} (hs : C.syn R = C.syn F) (hR : Lightest C w R) :
    PassesMargin C w g F R := ⟨hs, fun Q hQ _ => (hR Q hQ).trans (le_add_of_nonneg_right hg)⟩

open Classical in
/-- **A decoder that knows more than the set of faults does no more harm.**  `ω` is all that happens in a shot, `F ω` the set of faults. -/
theorem knows_more [Fintype E] {Ω : Type*} [Fintype Ω] (C : Code E A B) (w : E → ℝ) {g : ℝ} (hg : 0 ≤ g) {ν : Ω → ℝ} (hν : ∀ ω, 0 ≤ ν ω)
    (F out : Ω → Finset E) (hout : ∀ ω, PassesMargin C w g (F ω) (out ω)) :
    ∃ out' : Finset E → Finset E, (∀ F', PassesMargin C w g F' (out' F')) ∧
      ∑ ω with C.obs (out ω) ≠ C.obs (F ω), ν ω ≤ ∑ F' with C.obs (out' F') ≠ C.obs F', ∑ ω with F ω = F', ν ω := by
  have h1 : ∀ F', ∃ R, PassesMargin C w g F' R ∧ ((∃ R', PassesMargin C w g F' R' ∧ C.obs R' ≠ C.obs F') → C.obs R ≠ C.obs F') := by
    intro F'
    by_cases h : ∃ R', PassesMargin C w g F' R' ∧ C.obs R' ≠ C.obs F'
    · obtain ⟨R', h2, h3⟩ := h
      exact ⟨R', h2, fun _ => h3⟩
    · have hne : (univ.filter fun R => C.syn R = C.syn F').Nonempty := ⟨F', mem_filter.mpr ⟨mem_univ _, rfl⟩⟩
      obtain ⟨R, hR, hmin⟩ := exists_min_image _ (wt w) hne
      have hs := (mem_filter.mp hR).2
      exact ⟨R, lightest_passes C hg hs fun Q hQ => hmin Q (mem_filter.mpr ⟨mem_univ _, hQ.trans hs⟩), fun h2 => absurd h2 h⟩
  choose out' h2 h3 using h1
  refine ⟨out', h2, ?_⟩
  rw [← sum_fiberwise_of_maps_to (s := univ.filter fun ω => C.obs (out ω) ≠ C.obs (F ω)) (t := univ.filter fun F' => C.obs (out' F') ≠ C.obs F')
    (g := F) (fun ω hω => mem_filter.mpr ⟨mem_univ _, h3 (F ω) ⟨out ω, hout ω, (mem_filter.mp hω).2⟩⟩)]
  apply sum_le_sum
  intro F' _
  apply sum_le_sum_of_subset_of_nonneg
  · intro ω hω
    exact mem_filter.mpr ⟨mem_univ _, (mem_filter.mp hω).2⟩
  · intro ω _ _
    exact hν ω

end KnowsMore

section FromCircuit

variable {E A B V I : Type*} [DecidableEq E] [Fintype E] [AddCommGroup A] [AddCommGroup B] [Fintype I] [DecidableEq I]

open Classical in
/-- **From the places of a circuit to the set of faults.**  A circuit with independent places, at most one error at each of them; `r i (some e)` is
the probability of an error with the effect `e` at the place `i`.  `out` may know the errors at all places, and lie; what it hands out explains the
events of the shot (those of `faultsOf φ`, see `sum_faultsOf`) and passes the margin.  Whatever number `K` bounds the error of every decoder that
knows the set of faults bounds the probability that the answer is not the change of the observables that all errors make together. -/
theorem circuit_le (C : Code E A B) (w : E → ℝ) {g : ℝ} (hg : 0 ≤ g) {r : I → Option E → ℝ} (hr0 : ∀ i x, 0 ≤ r i x) (out : (I → Option E) → Finset E)
    (hout : ∀ φ, PassesMargin C w g (faultsOf φ) (out φ)) {K : ℝ} (h : ∀ out' : Finset E → Finset E, (∀ F, PassesMargin C w g F (out' F)) →
      ∑ F with C.obs (out' F) ≠ C.obs F, circuitNoise r F ≤ K) :
    ∑ φ with C.obs (out φ) ≠ ∑ i, (φ i).elim 0 C.L, ∏ i, r i (φ i) ≤ K := by
  have h0 : (univ.filter fun φ : I → Option E => C.obs (out φ) ≠ ∑ i, (φ i).elim 0 C.L) =
      univ.filter fun φ => C.obs (out φ) ≠ C.obs (faultsOf φ) := by
    apply filter_congr
    intro φ _
    have h1 : C.obs (faultsOf φ) = ∑ i, (φ i).elim 0 C.L := sum_faultsOf C.selfB C.L φ
    rw [h1]
  obtain ⟨out', h1, h2⟩ := knows_more C w hg (ν := fun φ : I → Option E => ∏ i, r i (φ i)) (fun φ => prod_nonneg fun i _ => hr0 i _) faultsOf out hout
  rw [h0]
  refine h2.trans (le_trans (le_of_eq ?_) (h out' h1))
  exact sum_congr rfl fun F' _ => sum_filter_inst _ _ _ _

open Classical in
/-- **Any code, any circuit, any decoder.**  If at every detector the factors of the mechanisms that trigger it, one of them left out, add up to at
most `ρ ≤ 1`, with `q e = ∑ i, r i (some e)`, the error of every decoder behind the margin falls like `ρ ^ d`. -/
theorem circuit_bound_degree (C : Code E (V → ZMod 2) B) (w : E → ℝ) {r : I → Option E → ℝ} (hr0 : ∀ i x, 0 ≤ r i x) (hr1 : ∀ i, ∑ x, r i x = 1)
    {t : ℝ} (ht : 0 ≤ t) {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1)
    (hρ : ∀ v e', C.H e' v ≠ 0 → ∑ e with C.H e v ≠ 0 ∧ e ≠ e', mechFactor (fun e => ∑ i, r i (some e)) w t e ≤ ρ) {d : ℕ}
    (hd : ∀ P, C.Minimal P → d ≤ P.card) {g : ℝ} (hg : 0 ≤ g) (out : (I → Option E) → Finset E)
    (hout : ∀ φ, PassesMargin C w g (faultsOf φ) (out φ)) :
    ∑ φ with C.obs (out φ) ≠ ∑ i, (φ i).elim 0 C.L, ∏ i, r i (φ i) ≤
      Real.exp (t * g / 2) * ((∑ e with C.L e ≠ 0, mechFactor (fun e => ∑ i, r i (some e)) w t e) * ρ ^ (d - 1)) :=
  circuit_le C w hg hr0 out hout fun out' h => any_decoder_bound_degree_weights C w (fun _ => sum_nonneg fun i _ => hr0 i _) (circuitNoise r)
    (circuitNoise_nonneg hr0) (circuitNoise_le hr0 hr1) ht hρ0 hρ1 hρ hd g out' h

open Classical in
/-- **A threshold for every code and every decoder, in closed form.**  Every detector is triggered by at most `Δ + 1` mechanisms, each of them has a
total probability of at most `p`, the check counts mechanisms (all weights are `logit p`), and every minimal logical set has at least `d` elements.
With `f = √(p (1 - p)) + √(p / (1 - p))`, about `2 √p`, and `Δ f ≤ 1` the error of every decoder behind the margin is at most
`exp (g / 2) N f (Δ f) ^ (d - 1)`, where `N` is the number of mechanisms that change an observable. -/
theorem circuit_threshold (C : Code E (V → ZMod 2) B) {r : I → Option E → ℝ} (hr0 : ∀ i x, 0 ≤ r i x) (hr1 : ∀ i, ∑ x, r i x = 1)
    {p : ℝ} (hp0 : 0 < p) (hp1 : p < 1) (hp : ∀ e, ∑ i, r i (some e) ≤ p) {Δ : ℕ} (hΔ : ∀ v, (univ.filter fun e => C.H e v ≠ 0).card ≤ Δ + 1)
    (hf : Δ * (Real.sqrt (p * (1 - p)) + Real.sqrt (p / (1 - p))) ≤ 1) {d : ℕ} (hd : ∀ P, C.Minimal P → d ≤ P.card) {g : ℝ} (hg : 0 ≤ g)
    (out : (I → Option E) → Finset E) (hout : ∀ φ, PassesMargin C (logit fun _ => p) g (faultsOf φ) (out φ)) :
    ∑ φ with C.obs (out φ) ≠ ∑ i, (φ i).elim 0 C.L, ∏ i, r i (φ i) ≤ Real.exp (g / 2) *
      ((univ.filter fun e => C.L e ≠ 0).card * (Real.sqrt (p * (1 - p)) + Real.sqrt (p / (1 - p))) *
        (Δ * (Real.sqrt (p * (1 - p)) + Real.sqrt (p / (1 - p)))) ^ (d - 1)) := by
  have hf0 : 0 ≤ Real.sqrt (p * (1 - p)) + Real.sqrt (p / (1 - p)) := add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  -- the factor of one mechanism
  have h1 : ∀ e : E, mechFactor (fun e => ∑ i, r i (some e)) (logit fun _ => p) 1 e ≤ Real.sqrt (p * (1 - p)) + Real.sqrt (p / (1 - p)) := by
    intro e
    have h2 := exp_half_logit (p := fun _ : E => p) (e := e) hp0 hp1
    have h3 := exp_neg_half_logit (p := fun _ : E => p) (e := e) hp0 hp1
    have ha : 0 < Real.sqrt p := Real.sqrt_pos.mpr hp0
    have ha2 : Real.sqrt p * Real.sqrt p = p := Real.mul_self_sqrt hp0.le
    have h4 : p * (Real.sqrt (1 - p) / Real.sqrt p) = Real.sqrt (p * (1 - p)) := by
      rw [Real.sqrt_mul hp0.le, mul_div_assoc', div_eq_iff ha.ne']
      linear_combination (-Real.sqrt (1 - p)) * ha2
    unfold mechFactor
    rw [one_mul, h2, h3, ← Real.sqrt_div hp0.le, ← h4]
    exact add_le_add (mul_le_mul_of_nonneg_right (hp e) (div_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))) le_rfl
  have h2 : ∀ v e', C.H e' v ≠ 0 → ∑ e with C.H e v ≠ 0 ∧ e ≠ e', mechFactor (fun e => ∑ i, r i (some e)) (logit fun _ => p) 1 e ≤
      Δ * (Real.sqrt (p * (1 - p)) + Real.sqrt (p / (1 - p))) := by
    intro v e' he'
    have h3 : (univ.filter fun e => C.H e v ≠ 0 ∧ e ≠ e').card ≤ Δ := by
      have h4 : (univ.filter fun e => C.H e v ≠ 0 ∧ e ≠ e') ⊆ (univ.filter fun e => C.H e v ≠ 0).erase e' := by
        intro e he
        obtain ⟨_, h5, h6⟩ := mem_filter.mp he
        exact mem_erase.mpr ⟨h6, mem_filter.mpr ⟨mem_univ _, h5⟩⟩
      have h5 := card_le_card h4
      have h7 : e' ∈ univ.filter fun e => C.H e v ≠ 0 := mem_filter.mpr ⟨mem_univ _, he'⟩
      rw [card_erase_of_mem h7] at h5
      have h6 := hΔ v
      omega
    refine (sum_le_card_nsmul _ _ _ fun e _ => h1 e).trans ?_
    rw [nsmul_eq_mul]
    exact mul_le_mul_of_nonneg_right (Nat.cast_le.mpr h3) hf0
  have h3 := circuit_bound_degree C (logit fun _ => p) hr0 hr1 zero_le_one (mul_nonneg (Nat.cast_nonneg Δ) hf0) hf h2 hd hg out hout
  rw [one_mul] at h3
  refine h3.trans (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right ?_ (pow_nonneg (mul_nonneg (Nat.cast_nonneg Δ) hf0) _)) (Real.exp_pos _).le)
  refine (sum_le_card_nsmul _ _ _ fun e _ => h1 e).trans (le_of_eq ?_)
  rw [nsmul_eq_mul]

end FromCircuit

/-- **From the circuit to the error of every decoder, with the certificate of a walker.**  The effects of the errors are the mechanisms of a graph with
two sides; the check has the weights `w ≥ 0` and the margin `g ≥ 0`; the certificate holds for the numbers `q e = ∑ i, r i (some e)`. -/
theorem Walker.Checked.circuit_bound {E V σ I : Type*} [DecidableEq E] [DecidableEq V] [Fintype E] [Fintype I] [DecidableEq I] {m : Walker E V σ}
    {G : Graph E V} {w : E → ℝ} {M : σ → ℝ} {r : I → Option E → ℝ} {t g : ℝ} (h : m.Checked G w (letter (fun e => ∑ i, r i (some e)) w t) M)
    (hr0 : ∀ i x, 0 ≤ r i x) (hr1 : ∀ i, ∑ x, r i x = 1) (hw : ∀ e, 0 ≤ w e) (start : E × Bool → σ)
    (hstart : ∀ x, G.L x.1 = 1 → G.ends x.1 = {m.pos (start x)} ∧ m.known (start x) ⊆ {x}) (ht : 0 ≤ t) (hg : 0 ≤ g)
    (out : (I → Option E) → Finset E) (hout : ∀ φ, PassesMargin G.code w g (faultsOf φ) (out φ)) :
    ∑ φ with G.code.obs (out φ) ≠ ∑ i, (φ i).elim 0 G.L, ∏ i, r i (φ i) ≤
      Real.exp (t * g / 2) * ∑ x with G.L x.1 = 1, letter (fun e => ∑ i, r i (some e)) w t x * M (start x) :=
  (le_of_eq (sum_filter_inst _ _ _ _)).trans (circuit_le G.code w hg hr0 out hout fun out' h1 => (le_of_eq (sum_filter_inst _ _ _ _)).trans
    (h.any_decoder_bound hw (fun _ => sum_nonneg fun i _ => hr0 i _) start hstart (circuitNoise r) (circuitNoise_nonneg hr0)
      (circuitNoise_le hr0 hr1) ht g out' h1))

end AnyDecoder

/- What stands here:
* section 1: `sum_prod_le_of_steps`, sums over families of sets, one element at a time;
* section 2: `Code.minimal_iff`, a minimal logical set has no closed part (any code, any number of observables);
* section 3: `sum_minimal_le_pow`, `any_decoder_bound_degree`, `any_decoder_bound_degree_correlated`: any code, one number for all detectors;
* section 4: `any_decoder_bound_weights`: a check with any weights, and a free factor `t` of the margin;
* section 5: `Graph.Checked` and what follows from it: a certificate with one number at every detector of a graph with two sides, and
  `Graph.any_decoder_bound_distance`, the bound with the distance;
* section 6: `Graph.Memory`: a certificate whose states remember what has been left;
* section 7: `any_decoder_bound_star`, `any_decoder_bound_star_indep`, `any_decoder_bound_star_weights`: only sets without shortcuts count;
* section 8: `Walker`, `Walker.lastSteps`, `Walker.Checked.any_decoder_bound`: a certificate whose states remember the last steps, with a mark for
  "fault", and skip shortcuts;
* section 9: `circuitNoise_le`, `circuit_le`: the noise of a circuit, from its places to the set of faults; `circuit_bound_degree` and
  `circuit_threshold` (a threshold in closed form for every code and every decoder); `Walker.Checked.circuit_bound` (with the certificate of a walker).
What is not here: the graph of a definite code, the numbers of a certificate, and that a certificate for the inside of a code holds for all sizes.

The axioms of the main theorems, as printed by Lean 4.37.1: `[propext, Classical.choice, Quot.sound]` for each of them.
#print axioms AnyDecoder.sum_prod_le_of_steps
#print axioms AnyDecoder.Code.minimal_iff
#print axioms AnyDecoder.sum_minimal_le_pow
#print axioms AnyDecoder.any_decoder_bound_degree
#print axioms AnyDecoder.any_decoder_bound_degree_correlated
#print axioms AnyDecoder.any_decoder_bound_weights
#print axioms AnyDecoder.any_decoder_bound_degree_weights
#print axioms AnyDecoder.Graph.Checked.sum_tails_le
#print axioms AnyDecoder.Graph.Checked.sum_minimal_le
#print axioms AnyDecoder.Graph.Checked.any_decoder_bound
#print axioms AnyDecoder.Graph.Checked.any_decoder_bound_correlated
#print axioms AnyDecoder.Graph.Checked.any_decoder_bound_weights
#print axioms AnyDecoder.Graph.sum_all_tails_le
#print axioms AnyDecoder.Graph.any_decoder_bound_distance
#print axioms AnyDecoder.Graph.leaves
#print axioms AnyDecoder.Graph.Memory.Checked.sum_minimal_le
#print axioms AnyDecoder.Graph.Memory.Checked.any_decoder_bound
#print axioms AnyDecoder.heavy_no_shortcut
#print axioms AnyDecoder.any_decoder_bound_star
#print axioms AnyDecoder.any_decoder_bound_star_indep
#print axioms AnyDecoder.any_decoder_bound_star_weights
#print axioms AnyDecoder.Walker.Checked.sum_minimal_le
#print axioms AnyDecoder.Walker.Checked.any_decoder_bound
#print axioms AnyDecoder.all_occur_le
#print axioms AnyDecoder.circuitNoise_le
#print axioms AnyDecoder.sum_faultsOf
#print axioms AnyDecoder.knows_more
#print axioms AnyDecoder.Walker.checked_of_more
#print axioms AnyDecoder.circuit_le
#print axioms AnyDecoder.circuit_bound_degree
#print axioms AnyDecoder.circuit_threshold
#print axioms AnyDecoder.Walker.Checked.circuit_bound
-/
