"""decay per column ln(1/r) of the sum over paths against the tilt s; its top gives the slope a, its curvature the width: sigma^2 = 4 |kappa''| d"""
import sys, json, math, time
sys.path.insert(0, sys.argv[1])
import find as F
kinds, p, K = sys.argv[2], sys.argv[3], int(sys.argv[4])
order = F.order_of(json.load(open(kinds)))
out, t0 = [], time.time()
for s in sys.argv[5].split(','):
    T = F.Table(kinds, p, s, K, order=order)
    f = lambda k: math.log(T.growth(math.exp(-k), tol=1e-8))                 # zero at the decay looked for; increases with k
    f0 = f(0.0)
    if f0 >= 0:
        out.append([float(s), None]); print(s, 'no decay', math.exp(f0), flush=True); continue
    a, fa = 0.0, f0
    b = min(2.5, max(0.02, -f0 * 1.4)); fb = f(b)
    for _ in range(12):
        c = b - fb * (b - a) / (fb - fa); a, fa, b, fb = b, fb, c, f(c)
        if abs(fb) < 2e-7: break
    out.append([float(s), b]); print(s, round(b, 6), round(math.exp(-b), 5), round(time.time() - t0, 1), flush=True)
json.dump({"kinds": kinds, "p": p, "K": K, "curve": out}, open(sys.argv[6], 'w'))
