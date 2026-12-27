"""Use any decoder for quantum error correction without trusting it.

    from untrusted import Check
    check = Check(circuit.detector_error_model(decompose_errors=True), margin=3.0)
    safe = check(shots, answers_of_any_decoder)

Three files say what that costs: `check` keeps the decoder within bounds, `law` measures and predicts the price, `guarantee` gives the proven bound.  `two` puts a second check
inside the first and takes the price back.  A fourth one tests a decoder:
`critical` reads runs in which a wrong answer can pass, drawn at error rates that nobody can count.  A fifth one, `limit` (needs numba, so it is not loaded here), says how well any decoder can do.
"""
from .check import Check, RunningCheck, check_model, running_model
from .critical import CriticalRuns
from .graph import Graph
from .guarantee import bound, certified_weights, distance_needed, grid_bound, joint_bound
from .law import Lengths, closed_form, curves, edge_and_average, half_circle, one_more_qubit
from .two import TwoChecks

__all__ = ["Check", "CriticalRuns", "Graph", "Lengths", "RunningCheck", "TwoChecks", "bound", "certified_weights", "check_model", "closed_form", "curves", "distance_needed", "edge_and_average", "grid_bound", "half_circle",
           "joint_bound", "one_more_qubit", "running_model"]
