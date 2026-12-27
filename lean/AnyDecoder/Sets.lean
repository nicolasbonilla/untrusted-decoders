/- Sums of sets, margins, certificates, the guarded decoder.  See AnyDecoder.lean for the contents. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.CharP.Two
import Mathlib.Data.Finset.SymmDiff
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.ZMod.Basic
import Mathlib.Tactic

open Finset
open scoped symmDiff

namespace AnyDecoder

/-- Mechanisms, the detectors that they trigger and what they do to the observables. -/
structure Code (E A B : Type*) [AddCommGroup A] [AddCommGroup B] where
  H : E → A
  L : E → B
  selfA : ∀ a : A, a + a = 0
  selfB : ∀ b : B, b + b = 0

variable {E A B : Type*} [DecidableEq E] [AddCommGroup A] [AddCommGroup B]

/-! ### 1. Sums of sets -/

theorem sum_symmDiff_self {G : Type*} [AddCommGroup G] (two : ∀ a : G, a + a = 0) (f : E → G) (F R : Finset E) :
    ∑ e ∈ F ∆ R, f e = ∑ e ∈ F, f e + ∑ e ∈ R, f e := by
  have h1 : ∑ e ∈ F ∆ R, f e = ∑ e ∈ F \ R, f e + ∑ e ∈ R \ F, f e := by
    rw [symmDiff_def, Finset.sup_eq_union, sum_union]
    exact disjoint_sdiff_sdiff
  have h2 : ∑ e ∈ F, f e = ∑ e ∈ F \ R, f e + ∑ e ∈ F ∩ R, f e := by
    rw [add_comm, sum_inter_add_sum_sdiff]
  have h3 : ∑ e ∈ R, f e = ∑ e ∈ R \ F, f e + ∑ e ∈ F ∩ R, f e := by
    rw [inter_comm, add_comm, sum_inter_add_sum_sdiff]
  rw [h1, h2, h3]
  have := two (∑ e ∈ F ∩ R, f e)
  calc ∑ e ∈ F \ R, f e + ∑ e ∈ R \ F, f e
      = ∑ e ∈ F \ R, f e + ∑ e ∈ R \ F, f e + 0 := by rw [add_zero]
    _ = ∑ e ∈ F \ R, f e + ∑ e ∈ R \ F, f e + (∑ e ∈ F ∩ R, f e + ∑ e ∈ F ∩ R, f e) := by rw [this]
    _ = _ := by abel

namespace Code

variable (C : Code E A B)

/-- the events of a set of faults -/
def syn (F : Finset E) : A := ∑ e ∈ F, C.H e

/-- what a set of faults does to the observables -/
def obs (F : Finset E) : B := ∑ e ∈ F, C.L e

theorem syn_symmDiff (F R : Finset E) : C.syn (F ∆ R) = C.syn F + C.syn R := sum_symmDiff_self C.selfA _ _ _

theorem obs_symmDiff (F R : Finset E) : C.obs (F ∆ R) = C.obs F + C.obs R := sum_symmDiff_self C.selfB _ _ _

/-- no event, and the observables are changed -/
def Logical (P : Finset E) : Prop := C.syn P = 0 ∧ C.obs P ≠ 0

/-- a logical set no part of which is logical; on a decoding graph with two sides, a simple path between the sides -/
def Minimal (P : Finset E) : Prop := C.Logical P ∧ ∀ Q, Q ⊂ P → ¬ C.Logical Q

theorem exists_minimal {Z : Finset E} (hZ : C.Logical Z) : ∃ P, P ⊆ Z ∧ C.Minimal P := by
  classical
  induction Z using Finset.strongInductionOn with
  | _ Z ih =>
    by_cases h : ∃ Q, Q ⊂ Z ∧ C.Logical Q
    · obtain ⟨Q, hQ, hL⟩ := h
      obtain ⟨P, hP, hm⟩ := ih Q hQ hL
      exact ⟨P, hP.trans hQ.subset, hm⟩
    · refine ⟨Z, Subset.rfl, hZ, ?_⟩
      intro Q hQ hL
      exact h ⟨Q, hQ, hL⟩

/-- two explanations of the same events with different answers differ by a logical set -/
theorem logical_of_wrong {F R : Finset E} (hs : C.syn R = C.syn F) (ho : C.obs R ≠ C.obs F) : C.Logical (F ∆ R) := by
  constructor
  · rw [C.syn_symmDiff, hs, C.selfA]
  · rw [C.obs_symmDiff]
    intro h
    apply ho
    have : C.obs F + C.obs R + C.obs R = C.obs R := by rw [h, zero_add]
    rw [add_assoc, C.selfB, add_zero] at this
    exact this.symm

end Code

/-! ### 2. A margin turns a wrong answer into many faults on one minimal logical set -/

/-- the weight of a set -/
def wt (w : E → ℝ) (F : Finset E) : ℝ := ∑ e ∈ F, w e

theorem wt_split (w : E → ℝ) (P R : Finset E) : wt w P = wt w (P ∩ R) + wt w (P \ R) := by
  unfold wt; rw [sum_inter_add_sum_sdiff]

theorem wt_symmDiff (w : E → ℝ) (R P : Finset E) : wt w (R ∆ P) = wt w R - wt w (P ∩ R) + wt w (P \ R) := by
  have h1 : wt w (R ∆ P) = wt w (R \ P) + wt w (P \ R) := by
    unfold wt
    rw [symmDiff_def, Finset.sup_eq_union, sum_union]
    exact disjoint_sdiff_sdiff
  have h2 := wt_split w R P
  rw [inter_comm] at h2
  linarith

/-- what lies on `P ⊆ F ∆ R` and not in `R` is a fault -/
theorem sdiff_eq_inter_of_subset {F R P : Finset E} (h : P ⊆ F ∆ R) : P \ R = F ∩ P := by
  ext e
  simp only [mem_sdiff, mem_inter]
  constructor
  · rintro ⟨hP, hR⟩
    have := h hP
    rw [mem_symmDiff] at this
    tauto
  · rintro ⟨hF, hP⟩
    have := h hP
    rw [mem_symmDiff] at this
    tauto

/-- **A margin.**  `R` explains the events of the faults `F`, and no explanation with another answer is lighter by more than `g`.  If the answer
of `R` is wrong, the faults carry at least half of `w(P) - g` on some minimal logical set `P`. -/
theorem heavy_of_margin (C : Code E A B) (w : E → ℝ) {F R : Finset E} {g : ℝ} (hs : C.syn R = C.syn F) (ho : C.obs R ≠ C.obs F)
    (hm : ∀ Q, C.syn Q = C.syn R → C.obs Q ≠ C.obs R → wt w R ≤ wt w Q + g) :
    ∃ P, C.Minimal P ∧ wt w P ≤ 2 * wt w (F ∩ P) + g := by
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

/-! ### 3. A certificate made of bits, checked one mechanism at a time -/

/-- **The local certificate** (any code, one observable).  `v e i` is the sum of bit `i` over the detectors that `e` triggers, plus one if `e` flips
the observable; here it is given as a function that is additive over sets of mechanisms and that is `1` on every logical set.  If it vanishes on
the mechanisms of `R` and has at most `w e` ones elsewhere, every fault set with the events of `R` and the other answer weighs at least `m`
outside `R`. -/
theorem ones_of_logical {m : ℕ} (v : E → Fin m → ZMod 2) (w : E → ℕ) {F R : Finset E} (hZ : ∀ i, ∑ e ∈ F ∆ R, v e i = 1)
    (hR : ∀ e ∈ R, ∀ i, v e i = 0) (hw : ∀ e, e ∉ R → (univ.filter fun i => v e i ≠ 0).card ≤ w e) :
    m ≤ ∑ e ∈ F \ R, w e := by
  classical
  have h1 : ∀ i : Fin m, ∃ e ∈ F \ R, v e i ≠ 0 := by
    intro i
    by_contra hcon
    push Not at hcon
    have : ∑ e ∈ F ∆ R, v e i = 0 := by
      apply sum_eq_zero
      intro e he
      by_cases heR : e ∈ R
      · exact hR e heR i
      · rw [mem_symmDiff] at he
        exact hcon e (by rw [mem_sdiff]; tauto)
    rw [hZ i] at this
    exact one_ne_zero this
  have h2 : (univ : Finset (Fin m)) ⊆ (F \ R).biUnion fun e => univ.filter fun i => v e i ≠ 0 := by
    intro i _
    obtain ⟨e, he, hv⟩ := h1 i
    rw [mem_biUnion]
    exact ⟨e, he, by simp [hv]⟩
  calc m = (univ : Finset (Fin m)).card := by simp
    _ ≤ ((F \ R).biUnion fun e => univ.filter fun i => v e i ≠ 0).card := card_le_card h2
    _ ≤ ∑ e ∈ F \ R, (univ.filter fun i => v e i ≠ 0).card := card_biUnion_le
    _ ≤ ∑ e ∈ F \ R, w e := sum_le_sum fun e he => hw e (by rw [mem_sdiff] at he; exact he.2)

section Bits

variable {D : Type*} [Fintype D]

/-- bit `i` of mechanism `e`: its effect on the observable plus the bits of the detectors that it triggers -/
def bit {m : ℕ} (C : Code E (D → ZMod 2) (ZMod 2)) (b : D → Fin m → ZMod 2) (e : E) (i : Fin m) : ZMod 2 :=
  C.L e + ∑ c, C.H e c * b c i

theorem sum_bit {m : ℕ} (C : Code E (D → ZMod 2) (ZMod 2)) (b : D → Fin m → ZMod 2) (Z : Finset E) (i : Fin m) :
    ∑ e ∈ Z, bit C b e i = C.obs Z + ∑ c, C.syn Z c * b c i := by
  unfold bit
  rw [sum_add_distrib, sum_comm]
  congr 1
  apply sum_congr rfl
  intro c _
  rw [Code.syn, Finset.sum_apply, sum_mul]

theorem one_of_ne_zero : ∀ x : ZMod 2, x ≠ 0 → x = 1 := by decide

/-- **The local certificate.**  Bits on the detectors, from anywhere.  If every mechanism of the correction `R` has only zeros and every other
mechanism `e` at most `w e` ones, then a fault set with the same events and the other answer weighs at least `m`, already on the part of a
single minimal logical set `P`. -/
theorem certificate_sound {m : ℕ} (C : Code E (D → ZMod 2) (ZMod 2)) (b : D → Fin m → ZMod 2) (w : E → ℕ) {F R : Finset E}
    (hs : C.syn R = C.syn F) (ho : C.obs R ≠ C.obs F) (hR : ∀ e ∈ R, ∀ i, bit C b e i = 0)
    (hw : ∀ e, e ∉ R → (univ.filter fun i => bit C b e i ≠ 0).card ≤ w e) :
    ∃ P, C.Minimal P ∧ m ≤ ∑ e ∈ F ∩ P, w e := by
  obtain ⟨P, hP, hmin⟩ := C.exists_minimal (C.logical_of_wrong hs ho)
  refine ⟨P, hmin, ?_⟩
  have hrec : (R ∆ P) ∆ R = P := by rw [symmDiff_comm R P, symmDiff_symmDiff_cancel_right]
  have h := ones_of_logical (F := R ∆ P) (R := R) (fun e i => bit C b e i) w (by
    intro i
    rw [hrec, sum_bit, hmin.1.1, one_of_ne_zero _ hmin.1.2]
    simp) hR hw
  have h2 : (R ∆ P) \ R = F ∩ P := by
    rw [← sdiff_eq_inter_of_subset hP]
    ext e
    simp only [mem_sdiff, mem_symmDiff]
    tauto
  rwa [h2] at h

/-- With `k` ones allowed on a mechanism, a certified answer is right for every set of fewer than `m / k` faults. -/
theorem right_of_certificate {m k : ℕ} (C : Code E (D → ZMod 2) (ZMod 2)) (b : D → Fin m → ZMod 2) {F R : Finset E}
    (hs : C.syn R = C.syn F) (hR : ∀ e ∈ R, ∀ i, bit C b e i = 0)
    (hw : ∀ e, e ∉ R → (univ.filter fun i => bit C b e i ≠ 0).card ≤ k) (hF : k * F.card < m) : C.obs R = C.obs F := by
  by_contra ho
  obtain ⟨P, _, h⟩ := certificate_sound C b (fun _ => k) hs ho hR hw
  rw [sum_const, smul_eq_mul] at h
  have : (F ∩ P).card ≤ F.card := card_le_card inter_subset_left
  nlinarith

end Bits

/-! ### 4. A lightest explanation is certified -/

/-- `R` is a lightest explanation of its events -/
def Lightest (C : Code E A B) (w : E → ℝ) (R : Finset E) : Prop := ∀ Q, C.syn Q = C.syn R → wt w R ≤ wt w Q

/-- what a certificate says: every logical set has at least the weight `D / 2` outside `R` -/
def Certified (C : Code E A B) (w : E → ℝ) (D : ℝ) (R : Finset E) : Prop := ∀ P, C.Logical P → D ≤ 2 * wt w (P \ R)

theorem lightest_half (C : Code E A B) (w : E → ℝ) {R P : Finset E} (hR : Lightest C w R) (hP : C.syn P = 0) :
    wt w P ≤ 2 * wt w (P \ R) := by
  have h := hR (R ∆ P) (by rw [C.syn_symmDiff, hP, add_zero])
  rw [wt_symmDiff] at h
  have := wt_split w P R
  linarith

/-- if every logical set weighs at least `D`, a lightest explanation is certified -/
theorem lightest_certified (C : Code E A B) (w : E → ℝ) {D : ℝ} (hD : ∀ P, C.Logical P → D ≤ wt w P) {R : Finset E}
    (hR : Lightest C w R) : Certified C w D R := fun P hP => (hD P hP).trans (lightest_half C w hR hP.1)

/-- a certified answer is wrong only if the faults weigh at least `D / 2` on a single minimal logical set -/
theorem certified_sound (C : Code E A B) (w : E → ℝ) {D : ℝ} {F R : Finset E} (hc : Certified C w D R) (hs : C.syn R = C.syn F)
    (ho : C.obs R ≠ C.obs F) : ∃ P, C.Minimal P ∧ D ≤ 2 * wt w (F ∩ P) := by
  obtain ⟨P, hP, hmin⟩ := C.exists_minimal (C.logical_of_wrong hs ho)
  refine ⟨P, hmin, ?_⟩
  rw [← sdiff_eq_inter_of_subset hP]
  exact hc P hmin.1

/-! ### 5. Whatever the decoder: every set of fewer than d/2 faults is corrected -/

/-- the guarded decoder: the correction of `X` if it explains the events and is certified, otherwise that of `M` -/
noncomputable def guarded (C : Code E A B) (w : E → ℝ) (D : ℝ) (X M : Finset E → Finset E) (F : Finset E) : Finset E := by
  classical
  exact if C.syn (X F) = C.syn F ∧ Certified C w D (X F) then X F else M F

/-- **Every set of fewer than `d / 2` faults is corrected, whatever the decoder `X`.**  `X` is any function, even one that is told the faults;
`M` returns a lightest explanation of the events (matching, on a graph); `d` is the least number of mechanisms in a logical set. -/
theorem guarded_corrects (C : Code E A B) (d : ℕ) (hd : ∀ P, C.Logical P → d ≤ P.card) (X M : Finset E → Finset E)
    (hM : ∀ F, C.syn (M F) = C.syn F ∧ Lightest C (fun _ => 1) (M F)) (F : Finset E) (hF : 2 * F.card < d) :
    C.obs (guarded C (fun _ => 1) d X M F) = C.obs F := by
  classical
  have key : ∀ R : Finset E, C.syn R = C.syn F → Certified C (fun _ => 1) d R → C.obs R = C.obs F := by
    intro R hs hc
    by_contra ho
    obtain ⟨P, _, h⟩ := certified_sound C _ hc hs ho
    have h1 : wt (fun _ : E => (1 : ℝ)) (F ∩ P) = ((F ∩ P).card : ℝ) := by simp [wt]
    rw [h1] at h
    have h2 : (F ∩ P).card ≤ F.card := card_le_card inter_subset_left
    have h3 : d ≤ 2 * (F ∩ P).card := by exact_mod_cast h
    omega
  unfold guarded
  split_ifs with h
  · exact key _ h.1 h.2
  · refine key _ (hM F).1 (lightest_certified C _ ?_ (hM F).2)
    intro P hP
    have h1 : wt (fun _ : E => (1 : ℝ)) P = (P.card : ℝ) := by simp [wt]
    rw [h1]
    exact_mod_cast hd P hP

end AnyDecoder
