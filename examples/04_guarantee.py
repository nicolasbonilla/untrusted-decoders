"""How large must a code be so that NO decoder behind the check, not even a malicious one, errs more often than you allow?

    python examples/04_guarantee.py

The bound is a theorem.  Its constants come from the files in ../certificates; the first lines check one of them with whole numbers.
The numbers hold for a check that has the weights of the certificate: Check(model, margin, weights=certified_weights(circuit, p)), or TwoChecks(model, outer, inner, weights=certified_weights(circuit, p)).
"""
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from untrusted import bound, distance_needed  # noqa: E402

C = os.path.join(ROOT, "certificates")
print(subprocess.run([sys.executable, "-I", "-B", os.path.join(C, "verify.py"), os.path.join(C, "table_stim_X_0.0010.json")], capture_output=True, text=True).stdout)

LAYERS, MARGIN = 1000, 3.0
print("Stim's rotated surface code, margin %g, %d layers of detectors\n" % (MARGIN, LAYERS))
print("%-22s%22s%22s%22s" % ("circuit noise", "proven at distance 21", "at distance 41", "distance for 1e-9"))
for p in (0.0005, 0.001, 0.0015, 0.002, 0.0025):
    print("%-22s%22.1e%22.1e%22s" % ("%.2f %%" % (100 * p), bound(21, LAYERS, p, MARGIN), bound(41, LAYERS, p, MARGIN), distance_needed(1e-9, LAYERS, p, MARGIN)))
print("\nThis is a worst case for every decoder at once.  The sums in the paper are sharper, and the true error is smaller still.")
