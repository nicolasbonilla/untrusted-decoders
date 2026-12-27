/- What a committing local step erases, and what trust in a list gives and costs. -/
import AnyDecoder.Sets

open Finset
open scoped symmDiff

namespace AnyDecoder

variable {E A B : Type*} [DecidableEq E] [AddCommGroup A] [AddCommGroup B]

/-! ### 8. What a local step that commits its corrections erases -/

section Commit

variable {D X : Type*} [Fintype X]

/-- a local step: decision `x` reads the events on its view `V x` only, and returns mechanisms to apply; where it sees nothing it does nothing -/
structure Step (E D X : Type*) where
  V : X → Set D
  c : X → (D → ZMod 2) → Finset E
  isLocal : ∀ x s s', (∀ d ∈ V x, s d = s' d) → c x s = c x s'
  quiet : ∀ x, c x 0 = ∅

variable (C : Code E (D → ZMod 2) (ZMod 2)) (S : Step E D X)

/-- the events of all that the step applies -/
def Step.outSyn (s : D → ZMod 2) : D → ZMod 2 := ∑ x, C.syn (S.c x s)

/-- what all that the step applies does to the observable -/
def Step.outObs (s : D → ZMod 2) : ZMod 2 := ∑ x, C.obs (S.c x s)

/-- the events that are left for the second decoder -/
def Step.residual (s : D → ZMod 2) : D → ZMod 2 := s + S.outSyn C s

theorem Step.split (s1 s2 : D → ZMod 2) (h : ∀ x, (∀ d ∈ S.V x, s1 d = 0) ∨ ∀ d ∈ S.V x, s2 d = 0) :
    S.outSyn C (s1 + s2) = S.outSyn C s1 + S.outSyn C s2 ∧ S.outObs C (s1 + s2) = S.outObs C s1 + S.outObs C s2 := by
  have key : ∀ x, (S.c x (s1 + s2) = S.c x s1 ∧ S.c x s2 = ∅) ∨ (S.c x (s1 + s2) = S.c x s2 ∧ S.c x s1 = ∅) := by
    intro x
    rcases h x with h1 | h2
    · right
      refine ⟨S.isLocal x _ _ fun d hd => by simp [h1 d hd], ?_⟩
      rw [← S.quiet x]
      exact S.isLocal x _ _ fun d hd => by simp [h1 d hd]
    · left
      refine ⟨S.isLocal x _ _ fun d hd => by simp [h2 d hd], ?_⟩
      rw [← S.quiet x]
      exact S.isLocal x _ _ fun d hd => by simp [h2 d hd]
  constructor
  · unfold Step.outSyn
    rw [← sum_add_distrib]
    apply sum_congr rfl
    intro x _
    rcases key x with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> rw [h1, h2] <;> simp [Code.syn]
  · unfold Step.outObs
    rw [← sum_add_distrib]
    apply sum_congr rfl
    intro x _
    rcases key x with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> rw [h1, h2] <;> simp [Code.obs]

/-- **Committing erases.**  A logical set is split into `A1`, `B1` and `E1`; no view meets events of `E1` and events of `B1`; and the step clears `E1`
when it is alone.  Then whatever decoder `g` comes second, it is wrong on `A1` or on `B1`. -/
theorem twins_of_commit (A1 B1 E1 : Finset E) (hAB : Disjoint A1 B1) (hAE : Disjoint A1 E1) (hBE : Disjoint B1 E1)
    (hP : C.Logical (A1 ∪ B1 ∪ E1)) (hview : ∀ x, (∀ d ∈ S.V x, C.syn E1 d = 0) ∨ ∀ d ∈ S.V x, C.syn B1 d = 0)
    (hclear : S.outSyn C (C.syn E1) = C.syn E1 ∧ S.outObs C (C.syn E1) = C.obs E1) (g : (D → ZMod 2) → ZMod 2) :
    ¬ (S.outObs C (C.syn A1) + g (S.residual C (C.syn A1)) = C.obs A1 ∧
       S.outObs C (C.syn B1) + g (S.residual C (C.syn B1)) = C.obs B1) := by
  have hU : Disjoint (A1 ∪ B1) E1 := disjoint_union_left.mpr ⟨hAE, hBE⟩
  have hsyn : C.syn A1 + C.syn B1 + C.syn E1 = 0 := by
    have := hP.1
    unfold Code.syn at this ⊢
    rwa [sum_union hU, sum_union hAB] at this
  have hobs : C.obs A1 + C.obs B1 + C.obs E1 = 1 := by
    have := one_of_ne_zero _ hP.2
    unfold Code.obs at this ⊢
    rwa [sum_union hU, sum_union hAB] at this
  have hA : C.syn A1 = C.syn E1 + C.syn B1 := by
    have h1 : C.syn A1 = C.syn A1 + C.syn B1 + C.syn E1 + (C.syn E1 + C.syn B1) := by
      have h2 := C.selfA (C.syn B1)
      have h3 := C.selfA (C.syn E1)
      calc C.syn A1 = C.syn A1 + (C.syn B1 + C.syn B1) + (C.syn E1 + C.syn E1) := by rw [h2, h3]; simp
        _ = _ := by abel
    rw [h1, hsyn, zero_add]
  obtain ⟨hs, ho⟩ := S.split C (C.syn E1) (C.syn B1) hview
  rw [← hA] at hs ho
  have hres : S.residual C (C.syn A1) = S.residual C (C.syn B1) := by
    unfold Step.residual
    rw [hs, hclear.1, hA]
    have h3 := C.selfA (C.syn E1)
    calc C.syn E1 + C.syn B1 + (C.syn E1 + S.outSyn C (C.syn B1))
        = (C.syn E1 + C.syn E1) + (C.syn B1 + S.outSyn C (C.syn B1)) := by abel
      _ = _ := by rw [h3, zero_add]
  rintro ⟨h1, h2⟩
  rw [hres, ho, hclear.2] at h1
  have h4 : ∀ a b e o r : ZMod 2, e + o + r = a → o + r = b → a + b + e = 1 → False := by decide
  exact h4 _ _ _ _ _ h1 h2 hobs

end Commit

/-! ### 9. What trust in a list gives and what it costs -/

/-- **Trust.**  `R` explains the events of `F` at the least cost `w(Z) - τ w(Z ∩ L)`: listed mechanisms are cheaper by `τ`.  If its answer is wrong,
some minimal logical set `P` has `w(P) ≤ (2 - τ) w(F ∩ P) + τ w((F ∆ L) ∩ P)`. -/
theorem trust_sound (C : Code E A B) (w : E → ℝ) (τ : ℝ) (L : Finset E) {F R : Finset E} (hs : C.syn R = C.syn F) (ho : C.obs R ≠ C.obs F)
    (hR : ∀ Q, C.syn Q = C.syn R → wt w R - τ * wt w (R ∩ L) ≤ wt w Q - τ * wt w (Q ∩ L)) :
    ∃ P, C.Minimal P ∧ wt w P ≤ (2 - τ) * wt w (F ∩ P) + τ * wt w ((F ∆ L) ∩ P) := by
  classical
  obtain ⟨P, hP, hmin⟩ := C.exists_minimal (C.logical_of_wrong hs ho)
  refine ⟨P, hmin, ?_⟩
  have h1 := hR (R ∆ P) (by rw [C.syn_symmDiff, hmin.1.1, add_zero])
  -- the cost is itself a weight
  let u : E → ℝ := fun e => w e - τ * (if e ∈ L then w e else 0)
  have hu : ∀ Z : Finset E, wt w Z - τ * wt w (Z ∩ L) = wt u Z := by
    intro Z
    unfold wt
    rw [sum_sub_distrib, ← mul_sum, ← sum_filter, filter_mem_eq_inter]
  rw [hu, hu, wt_symmDiff, sdiff_eq_inter_of_subset hP] at h1
  have h2 := wt_split u P R
  rw [sdiff_eq_inter_of_subset hP] at h2
  have h3 := wt_split w P F
  have h4 : P \ F = P ∩ R := by
    ext e
    simp only [mem_sdiff, mem_inter]
    constructor
    · rintro ⟨hp, hf⟩
      have := hP hp
      rw [mem_symmDiff] at this
      tauto
    · rintro ⟨hp, hr⟩
      have := hP hp
      rw [mem_symmDiff] at this
      tauto
  rw [h4, inter_comm P F] at h3
  have h5 : wt u (P ∩ R) = wt w (P ∩ R) - τ * wt w (P ∩ R ∩ L) := (hu _).symm
  have h6 : wt u (F ∩ P) = wt w (F ∩ P) - τ * wt w (F ∩ P ∩ L) := (hu _).symm
  have h7 : wt w ((F ∆ L) ∩ P) = wt w (F ∩ P) - wt w (F ∩ P ∩ L) + wt w (P ∩ R ∩ L) := by
    have h8 : (F ∆ L) ∩ P = ((F ∩ P) \ L) ∪ (P ∩ R ∩ L) := by
      rw [← h4]
      ext e
      simp only [mem_inter, mem_symmDiff, mem_union, mem_sdiff]
      tauto
    have h9 : Disjoint ((F ∩ P) \ L) (P ∩ R ∩ L) := by
      rw [disjoint_left]
      intro e he he2
      simp only [mem_sdiff, mem_inter] at he he2
      exact he.2 he2.2
    have h10 : wt w ((F ∆ L) ∩ P) = wt w ((F ∩ P) \ L) + wt w (P ∩ R ∩ L) := by
      rw [h8]
      unfold wt
      rw [sum_union h9]
    have h11 := wt_split w (F ∩ P) L
    rw [h10]
    linarith
  rw [h7]
  linarith

/-- **The line of trust.**  A decoder is shown the events and a list.  If it is right for every set of at most `c` faults when the list is right, and
for every set of at most `r` faults whatever the list says, then `c + r` is smaller than the size of every logical set. -/
theorem trust_line (C : Code E A B) (dec : A → Finset E → B) (c r : ℕ) (hc : ∀ F : Finset E, F.card ≤ c → dec (C.syn F) F = C.obs F)
    (hr : ∀ F L : Finset E, F.card ≤ r → dec (C.syn F) L = C.obs F) {P : Finset E} (hP : C.Logical P) : c + r < P.card := by
  by_contra hcon
  push Not at hcon
  obtain ⟨F, hF, hcard⟩ := exists_subset_card_eq (s := P) (n := min c P.card) (min_le_right _ _)
  have h1 : (P \ F).card ≤ r := by
    rw [card_sdiff_of_subset hF, hcard]
    omega
  have h2 : C.syn (P \ F) = C.syn F := by
    have h3 : C.syn P = C.syn (P \ F) + C.syn F := by
      unfold Code.syn
      rw [sum_sdiff hF]
    rw [hP.1] at h3
    calc C.syn (P \ F) = C.syn (P \ F) + (C.syn F + C.syn F) := by rw [C.selfA, add_zero]
      _ = (C.syn (P \ F) + C.syn F) + C.syn F := by abel
      _ = C.syn F := by rw [← h3, zero_add]
  have h4 := hc F (by rw [hcard]; exact min_le_left _ _)
  have h5 := hr (P \ F) F h1
  rw [h2, h4] at h5
  apply hP.2
  have h6 : C.obs P = C.obs (P \ F) + C.obs F := by
    unfold Code.obs
    rw [sum_sdiff hF]
  rw [h6, ← h5, C.selfB]

end AnyDecoder
