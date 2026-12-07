"""Dotcrowd Ep 002: the fastest supermarket queue.
Every shopper is a dot. Simple rules:
 - arrives at random (rush hour), carries a basket (1-15 items, 62%) or a trolley (20-80 items)
 - joins the line that looks shortest (headcount); if two look similar, the nearer one
 - shoppers with <=10 items may use the express till (lane 0)
 - service = ~41 s fixed (hello, pay, bag, leave) + ~3 s per item  (Meyer/Desmos)
   x the cashier's own speed (0.85-1.15), plus a 3% chance of a 90 s hold-up (price check, ID)
A probe shopper with 8 items arrives mid-rush and tries a strategy.
The probe never changes anyone else's wait (one extra person in a busy shop)."""
import numpy as np, json, sys
from multiprocessing import Pool

LANES = 6              # lane 0 = express (<=10 items), lanes 1..5 regular; lane 1 nearest the door
T_END = 3600
RATE = float(__import__("os").environ.get("RATE", "3.0")) / 60
PROBE_ITEMS = 8
HOP_WALK = 10          # seconds to move lines
HOP_LOOK = 15          # look around every 15 s
HOP_GAP = 1            # hop if the next line has at least 1 fewer person
LOAF = 1.0686          # shared-queue cashiers 6.86% slower (Wang & Zhou 2018, Management Science, published figure)

def base_service(rng, items):
    over = rng.lognormal(np.log(38), 0.35)          # mean ~41 s
    scan = items * 3.0 * rng.uniform(0.8, 1.2)
    hold = 90 if rng.random() < 0.03 else 0
    return over + scan + hold

def make_world(seed):
    rng = np.random.default_rng(seed)
    speed = np.r_[rng.uniform(0.85, 1.15, LANES)]
    t, arr = 0.0, []
    while True:
        t += rng.exponential(1 / RATE)
        if t > T_END: break
        items = int(rng.integers(1, 16)) if rng.random() < 0.62 else int(rng.integers(20, 81))
        arr.append((t, items, rng.random(), base_service(rng, items)))
    t0 = rng.uniform(1500, 2700)
    return rng, speed, arr, t0

def run_lanes(seed):
    rng, speed, arr, t0 = make_world(seed)
    q = [[] for _ in range(LANES)]        # each entry: (join, start, finish, items)
    for (t, items, u, b) in arr:
        heads = []
        for L in range(LANES):
            if L == 0 and items > 10: heads.append(1e9); continue
            n = sum(1 for e in q[L][-25:] if e[2] > t)
            heads.append(n + 0.25 * L * u)   # nearer lanes win near-ties
        L = int(np.argmin(heads))
        last = q[L][-1][2] if q[L] else 0.0
        s = b * speed[L]
        start = max(t, last)
        q[L].append((t, start, start + s, items))
    return q, speed, t0

def ahead(qL, t):
    """people in line L at time t who are still there"""
    return [e for e in qL if e[0] < t and e[2] > t]

def join_wait(qL, t):
    prev = [e for e in qL if e[0] < t]
    last = prev[-1][2] if prev else 0.0
    return max(t, last) - t

def probe_waits(seed):
    q, speed, t0 = run_lanes(seed)
    vis = {L: ahead(q[L], t0) for L in range(LANES)}
    rng = np.random.default_rng(seed + 2 * 10**7)
    def pick(score):
        sc = [score(L) for L in range(LANES)]
        return int(np.argmin(sc))
    head = lambda L: len(vis[L])
    items = lambda L: sum(e[3] for e in vis[L])
    reg = lambda f: (lambda L: 1e9 if L == 0 else f(L))
    choice = {
        "random":   int(rng.integers(0, LANES)),
        "nearest":  1,
        "express":  0,
        "shortest": pick(lambda L: head(L) + 0.01 * L),
        "fewest_items": pick(lambda L: items(L) + 0.01 * L),
        "rule_41_3": pick(lambda L: 41 * head(L) + 3 * items(L) + 0.01 * L),
        "far_end":  LANES - 1,
    }
    out = {k: join_wait(q[L], t0) for k, L in choice.items()}
    # hopper: start in shortest, every 15 s compare with neighbours, move if 2+ fewer people
    L = choice["shortest"]; tj = t0; t = t0
    for _ in range(200):
        done_at = max(tj, ([e[2] for e in q[L] if e[0] < tj] or [0])[-1])
        if done_at <= t + HOP_LOOK: break
        t += HOP_LOOK
        mine = sum(1 for e in q[L] if e[0] < tj and e[2] > t)
        best = None
        for N in (L - 1, L + 1):
            if 0 <= N < LANES and not (N == 0 and PROBE_ITEMS > 10):
                n = len(ahead(q[N], t))
                if n <= mine - HOP_GAP and (best is None or n < best[1]): best = (N, n)
        if best:
            L = best[0]; tj = t + HOP_WALK; t = tj
    done_at = max(tj, ([e[2] for e in q[L] if e[0] < tj] or [0])[-1])
    out["hopper"] = done_at - t0
    # 'the other line is faster': chosen=shortest, did a neighbour beat it?
    Ls = choice["shortest"]
    nb = [join_wait(q[N], t0) for N in (Ls - 1, Ls + 1) if 0 <= N < LANES]
    out["neighbour_faster"] = float(any(w < out["shortest"] for w in nb))
    out["queues_seen"] = [head(L) for L in range(LANES)]
    return out

def design_stats(seed, loafs=(1.0, LOAF)):
    """store design: every regular shopper's wait (20-50 min window), lanes vs one snake line"""
    rng, speed, arr, t0 = make_world(seed)
    q, _, _ = run_lanes(seed)
    lane_w = [e[1] - e[0] for L in range(1, LANES) for e in q[L] if 1200 < e[0] < 3000]
    exp = set(round(e[0], 6) for e in q[0])
    out = {"lanes": lane_w}
    for lf in loafs:
        free = {L: 0.0 for L in range(1, LANES)}; w = []
        for (t, it, u, b) in arr:
            if round(t, 6) in exp: continue
            L = min(free, key=lambda k: (max(free[k], t), k))
            st = max(free[L], t); free[L] = st + b * speed[L] * lf
            if 1200 < t < 3000: w.append(st - t)
        out[f"snake_{lf:.3f}"] = w
    return out

def worker(seed):
    o = probe_waits(seed)
    d = design_stats(seed, loafs=(1.0, 1.03, 1.05, 1.07, LOAF))
    for k, w in d.items():
        a = np.array(w) if w else np.array([0.0])
        o[k] = [float(a.mean()), float(np.percentile(a, 95)), float(a.max()), float((a > 300).mean())]
    return o

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    with Pool() as p:
        res = p.map(worker, range(1, N + 1), chunksize=50)
    json.dump(res, open(f"results_{N}.json", "w"))
    keys = ["random","nearest","express","shortest","fewest_items","rule_41_3","far_end","hopper"]
    for k in keys:
        a = np.array([r[k] for r in res])
        print(f"{k:13s} mean {a.mean():6.1f}s  median {np.median(a):6.1f}  p90 {np.percentile(a,90):6.1f}  worst {a.max():6.0f}")
    for k in ["lanes","snake_1.000","snake_1.030","snake_1.050","snake_1.070","snake_1.107"]:
        a = np.array([r[k] for r in res])
        print(f"{k:12s} all-shopper mean {a[:,0].mean():6.1f}s  p95 {a[:,1].mean():6.1f}  worst {a[:,2].mean():6.0f}  share>5min {100*a[:,3].mean():4.1f}%")
    print("neighbour faster than your (shortest) line:", np.mean([r["neighbour_faster"] for r in res]))
    print("avg queue lengths seen:", np.mean([r["queues_seen"] for r in res], axis=0).round(1))
