"""The square-root law on four processors, by counting: 78 million public runs in one small file.    python examples/05_four_processors.py"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "processors"))
import law_from_doubts as L  # noqa: E402

print("Take the runs whose odds, right against wrong, lie at the edge of the margin: x.  Take all runs inside of it: y.  The law says y = sqrt(x).\n")
print("%-18s %2s %10s | %s" % ("record", "d", "runs", "   ".join("margin %d: x, y, sqrt(x)" % g for g in (1, 2, 3))))
for (record, d), groups in L.sets().items():
    if d < 5:
        continue
    r = L.law(groups)
    print("%-18s %2d %10d | %s" % (record, d, r["runs"], "   ".join("%7.2f %6.2f %6.2f  " % (x, q * math.sqrt(x), math.sqrt(x)) for q, x in (r["test"][g] for g in (1, 2, 3)))))
print("\nThe runs of the other maker's processor are not alike: its noise changes from run to run by a third, and the law holds there near the tie only (Sec. VIII of the paper).")
