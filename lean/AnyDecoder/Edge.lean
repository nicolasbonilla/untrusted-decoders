/- The untrusted decoder as a part of the code: one more edge (its answer), one more row (its running answer).  See AnyDecoder.lean for the contents. -/
import AnyDecoder.Graph

open Finset
open scoped symmDiff

namespace AnyDecoder

/-! ### Edge, 1. New edges, any code -/

section NewEdges

variable {E A B S N : Type*} [DecidableEq E] [DecidableEq N] [AddCommGroup A] [AddCommGroup B] [AddCommGroup S]

/-- What the untrusted decoder reports has a value in `S`: its answer, or for every round whether its running answer flips.  Mechanism `e` changes the
true value by `K e`.  A new edge `n` stands for a false report and changes the value by `J n`. -/
structure Report (E S N : Type*) [AddCommGroup S] where
  K : E → S
  J : N → S
  two : ∀ x : S, x + x = 0

/-- mechanisms `M` and new edges `Q` that explain the events `s` and the report `c` -/
def Report.Explains (r : Report E S N) (C : Code E A B) (s : A) (c : S) (M : Finset E) (Q : Finset N) : Prop :=
  C.syn M = s ∧ ∑ e ∈ M, r.K e + ∑ n ∈ Q, r.J n = c

/-- **A closed run.**  `R` explains the events, and every explanation with another answer weighs more than `g` above it.  Let every minimal logical
set be undone in the report by some new edge that weighs at most `g`.  Then the lightest explanation of the events together with the report has the
answer of `R`, whatever the report says and whatever the other new edges weigh. -/
theorem closed_run (r : Report E S N) (C : Code E A B) (w : E → ℝ) (v : N → ℝ) {g : ℝ}
    (hP : ∀ P, C.Minimal P → ∃ n, r.J n = ∑ e ∈ P, r.K e ∧ 0 ≤ v n ∧ v n ≤ g) {s : A} {c : S} {R M : Finset E} {Q : Finset N}
    (hM : r.Explains C s c M Q) (hbest : ∀ M' Q', r.Explains C s c M' Q' → wt w M + wt v Q ≤ wt w M' + wt v Q')
    (hR : C.syn R = s) (hclosed : ∀ R', C.syn R' = s → C.obs R' ≠ C.obs R → wt w R + g < wt w R') : C.obs M = C.obs R := by
  by_contra ho
  obtain ⟨P, hPZ, hmin⟩ := C.exists_minimal (C.logical_of_wrong (hM.1.trans hR.symm) ho)
  obtain ⟨n, hn, hv0, hvg⟩ := hP P hmin
  -- the other answer, reached from `R` along `P`
  have h1 : wt w R + g < wt w (R ∆ P) := by
    apply hclosed
    · rw [C.syn_symmDiff, hmin.1.1, add_zero, hR]
    · rw [C.obs_symmDiff]
      intro h
      exact hmin.1.2 (by simpa using h)
  -- `R` in the place of `M` along `P`, and the new edge `n` switched
  have h2 : wt w M + wt v Q ≤ wt w (M ∆ P) + wt v (Q ∆ {n}) := by
    apply hbest
    refine ⟨by rw [C.syn_symmDiff, hmin.1.1, add_zero, hM.1], ?_⟩
    rw [sum_symmDiff_self r.two, sum_symmDiff_self r.two, sum_singleton, hn]
    calc ∑ e ∈ M, r.K e + ∑ e ∈ P, r.K e + (∑ n ∈ Q, r.J n + ∑ e ∈ P, r.K e)
        = (∑ e ∈ M, r.K e + ∑ n ∈ Q, r.J n) + (∑ e ∈ P, r.K e + ∑ e ∈ P, r.K e) := by abel
      _ = c := by rw [hM.2, r.two, add_zero]
  rw [wt_symmDiff] at h1
  rw [wt_symmDiff, wt_symmDiff] at h2
  have h3 : P \ R = M ∩ P := sdiff_eq_inter_of_subset (by rw [symmDiff_comm]; exact hPZ)
  have h4 : P \ M = R ∩ P := sdiff_eq_inter_of_subset hPZ
  rw [h3, inter_comm P R] at h1
  rw [h4, inter_comm P M] at h2
  have h5 := wt_split v {n} Q
  have h6 : wt v {n} = v n := sum_singleton _ _
  have h7 : 0 ≤ wt v ({n} ∩ Q) := by
    apply sum_nonneg
    intro i hi
    rw [mem_singleton.mp (mem_inter.mp hi).1]
    exact hv0
  linarith

omit [DecidableEq E] [DecidableEq N] in
/-- **An open run.**  `φ` reads the answer off the report, and a new edge that changes the answer weighs at least `g`.  A decoder that reports an
explanation `X` at most `g` heavier than the lightest one passes: no explanation of the events and of this report with another answer is lighter. -/
theorem open_run (r : Report E S N) (C : Code E A B) (w : E → ℝ) (v : N → ℝ) {g : ℝ} (φ : S →+ B) (hK : ∀ e, φ (r.K e) = C.L e)
    (hv : ∀ n, 0 ≤ v n) (hJ : ∀ n, φ (r.J n) ≠ 0 → g ≤ v n) {R X M : Finset E} {Q : Finset N} (hR : Lightest C w R) (hX : wt w X ≤ wt w R + g)
    (hM : r.Explains C (C.syn R) (∑ e ∈ X, r.K e) M Q) (ho : C.obs M ≠ C.obs X) : wt w X ≤ wt w M + wt v Q := by
  have h1 : ∃ n ∈ Q, φ (r.J n) ≠ 0 := by
    by_contra hcon
    push Not at hcon
    apply ho
    have h2 := congrArg φ hM.2
    rw [map_add, map_sum, map_sum, map_sum, sum_eq_zero hcon, add_zero] at h2
    have h3 : ∀ F : Finset E, ∑ e ∈ F, φ (r.K e) = C.obs F := fun F => sum_congr rfl fun e _ => hK e
    rw [h3, h3] at h2
    exact h2
  obtain ⟨n, hn, hne⟩ := h1
  have h3 : v n ≤ wt v Q := single_le_sum (f := v) (fun i _ => hv i) hn
  have h4 := hR M hM.1
  linarith [hJ n hne]

end NewEdges

/-! ### Edge, 2. One more edge: the decoder reports its answer -/

section OneEdge

variable {E A : Type*} [DecidableEq E] [AddCommGroup A]

/-- the report is the answer, and one new edge flips it -/
def answerReport (C : Code E A (ZMod 2)) : Report E (ZMod 2) Unit where
  K := C.L
  J := fun _ => 1
  two := self_zmod

/-- **One more edge.**  In a closed run the lightest explanation of the events and of the reported answer has the answer of `R`. -/
theorem one_more_edge (C : Code E A (ZMod 2)) (w : E → ℝ) {g : ℝ} (hg : 0 ≤ g) {s : A} {c : ZMod 2} {R M : Finset E} {Q : Finset Unit}
    (hM : (answerReport C).Explains C s c M Q)
    (hbest : ∀ M' Q', (answerReport C).Explains C s c M' Q' → wt w M + wt (fun _ => g) Q ≤ wt w M' + wt (fun _ => g) Q')
    (hR : C.syn R = s) (hclosed : ∀ R', C.syn R' = s → C.obs R' ≠ C.obs R → wt w R + g < wt w R') : C.obs M = C.obs R :=
  closed_run (answerReport C) C w (fun _ => g) (fun _ hP => ⟨(), (one_of_ne_zero _ hP.1.2).symm, hg, le_refl g⟩) hM hbest hR hclosed

/-- **A lie is one more fault.**  All mechanisms weigh one and the new edge less.  Then every set `F` of fewer than `d / 2` faults is corrected,
whatever answer `c` the decoder reports. -/
theorem lie_is_one_fault (C : Code E A (ZMod 2)) {d : ℕ} (hd : ∀ P, C.Logical P → d ≤ P.card) {g : ℝ} (hg : 0 ≤ g) (hg1 : g < 1) {F M : Finset E}
    (hF : 2 * F.card < d) {c : ZMod 2} {Q : Finset Unit} (hM : (answerReport C).Explains C (C.syn F) c M Q)
    (hbest : ∀ M' Q', (answerReport C).Explains C (C.syn F) c M' Q' →
      wt (fun _ => 1) M + wt (fun _ => g) Q ≤ wt (fun _ => 1) M' + wt (fun _ => g) Q') : C.obs M = C.obs F := by
  refine one_more_edge C (fun _ => 1) hg hM hbest rfl ?_
  intro R' hs ho
  have h1 : d ≤ (F ∆ R').card := hd _ (C.logical_of_wrong hs ho)
  have h2 : (F ∆ R').card ≤ F.card + R'.card := by
    rw [symmDiff_def]
    exact (card_union_le _ _).trans (Nat.add_le_add (card_le_card sdiff_subset) (card_le_card sdiff_subset))
  have h3 : F.card + 1 ≤ R'.card := by omega
  have h4 : ∀ X : Finset E, wt (fun _ : E => (1 : ℝ)) X = (X.card : ℝ) := fun X => by simp [wt]
  rw [h4, h4]
  have h5 : (F.card : ℝ) + 1 ≤ (R'.card : ℝ) := by exact_mod_cast h3
  linarith

end OneEdge

/-! ### Edge, 3. One more row: on a decoding graph the decoder reports its running answer -/

namespace Graph

variable {E V T N : Type*} [DecidableEq E] [DecidableEq V] [DecidableEq T] [DecidableEq N] (G : Graph E V)

omit [DecidableEq T] [DecidableEq N] in
/-- a tail never leads to the second side -/
theorem tail_off_side {R : Finset E} : ∀ {o : Option V}, G.Tail o R → ∀ x ∈ R, G.L x = 0 := by
  induction R using Finset.strongInductionOn with
  | _ R ih =>
    intro o hR x hx
    cases o with
    | none =>
      rw [G.tail_none hR] at hx
      exact absurd hx (notMem_empty x)
    | some v =>
      obtain ⟨e, he, hve, hL⟩ := G.tail_start hR
      by_cases hxe : x = e
      · rw [hxe]
        exact hL
      · have hx' : x ∈ R.erase e := mem_erase.mpr ⟨hxe, hx⟩
        rcases G.ends_cases hve with h | ⟨u, huv, h⟩
        · exact ih _ (erase_ssubset he) ((G.tail_step hR he hL).1 h) x hx'
        · exact ih _ (erase_ssubset he) ((G.tail_step hR he hL).2 u huv h) x hx'

/-- The second side is divided into parts `T`, for example the layers of a run; a mechanism `e` that leads to the second side ends at the part
`part e`.  The report says for every part whether an odd number of paths ends there.  New edges: one at every part (the answer is overruled), and links
`N` between parts (a flip that is reported a little early or late). -/
def runningReport (part : E → T) (link : N → T → ZMod 2) : Report E (T → ZMod 2) (T ⊕ N) where
  K := fun e t => if t = part e then G.L e else 0
  J := Sum.elim (fun t x => if x = t then 1 else 0) link
  two := fun x => funext fun t => self_zmod (x t)

omit [DecidableEq N] in
/-- a minimal logical set changes the report at a single part, like the new edge of this part -/
theorem report_of_minimal (part : E → T) (link : N → T → ZMod 2) {P : Finset E} (hP : G.code.Minimal P) :
    ∃ t, (G.runningReport part link).J (Sum.inl t) = ∑ e ∈ P, (G.runningReport part link).K e := by
  obtain ⟨e, he, hL⟩ := G.start_of_minimal hP
  obtain ⟨u, hu⟩ := card_eq_one.mp (G.side e (by rw [hL]; exact one_ne_zero))
  have hoff := G.tail_off_side (G.tail_of_minimal hP he hL hu)
  refine ⟨part e, ?_⟩
  rw [← add_sum_erase P _ he, sum_eq_zero, add_zero]
  · funext t
    show (if t = part e then (1 : ZMod 2) else 0) = if t = part e then G.L e else 0
    rw [hL]
  · intro x hx
    funext t
    show (if t = part x then G.L x else 0) = 0
    rw [hoff x hx]
    exact ite_self 0

/-- **The running answer, closed run.**  Whatever the decoder reports, however the second side is divided and whatever the links weigh: if every
explanation with the other answer weighs more than `g` above `R`, the lightest explanation of the events and of the report has the answer of `R`. -/
theorem running_answer_closed (part : E → T) (link : N → T → ZMod 2) (w : E → ℝ) (h : N → ℝ) {g : ℝ} (hg : 0 ≤ g) {s : V → ZMod 2} {c : T → ZMod 2}
    {R M : Finset E} {Q : Finset (T ⊕ N)} (hM : (G.runningReport part link).Explains G.code s c M Q)
    (hbest : ∀ M' Q', (G.runningReport part link).Explains G.code s c M' Q' →
      wt w M + wt (Sum.elim (fun _ => g) h) Q ≤ wt w M' + wt (Sum.elim (fun _ => g) h) Q')
    (hR : G.code.syn R = s) (hclosed : ∀ R', G.code.syn R' = s → G.code.obs R' ≠ G.code.obs R → wt w R + g < wt w R') :
    G.code.obs M = G.code.obs R := by
  refine closed_run (G.runningReport part link) G.code w (Sum.elim (fun _ => g) h) ?_ hM hbest hR hclosed
  intro P hP
  obtain ⟨t, ht⟩ := G.report_of_minimal part link hP
  exact ⟨Sum.inl t, ht, hg, le_refl g⟩

omit [DecidableEq E] [DecidableEq N] in
/-- **The running answer, open run.**  Links join two parts, so that they do not change the answer.  A decoder that reports the ends of an explanation `X`
at most `g` heavier than the lightest one passes with it. -/
theorem running_answer_open [Fintype T] (part : E → T) (link : N → T → ZMod 2) (hlink : ∀ n, ∑ t, link n t = 0) (w : E → ℝ) (h : N → ℝ) (h0 : ∀ n, 0 ≤ h n)
    {g : ℝ} (hg : 0 ≤ g) {R X M : Finset E} {Q : Finset (T ⊕ N)} (hR : Lightest G.code w R) (hX : wt w X ≤ wt w R + g)
    (hM : (G.runningReport part link).Explains G.code (G.code.syn R) (∑ e ∈ X, (G.runningReport part link).K e) M Q)
    (ho : G.code.obs M ≠ G.code.obs X) : wt w X ≤ wt w M + wt (Sum.elim (fun _ => g) h) Q := by
  let φ : (T → ZMod 2) →+ ZMod 2 :=
    { toFun := fun x => ∑ t, x t
      map_zero' := by simp
      map_add' := fun x y => by simp [sum_add_distrib] }
  refine open_run (G.runningReport part link) G.code w (Sum.elim (fun _ => g) h) φ ?_ ?_ ?_ hR hX hM ho
  · intro e
    show ∑ t, (if t = part e then G.L e else 0) = G.L e
    rw [sum_ite_eq']
    simp
  · rintro (t | n)
    · exact hg
    · exact h0 n
  · rintro (t | n) hne
    · exact le_refl g
    · exact absurd (hlink n) hne

end Graph

end AnyDecoder
