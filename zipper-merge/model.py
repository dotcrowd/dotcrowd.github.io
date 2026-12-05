"""Episode 001 sample model: zipper merge vs early merge.

Two-lane road, cells of 7.5 m. The right lane (lane 1) closes at END.
Nagel-Schreckenberg traffic rules (accelerate, keep gap, random dawdle, move).
Only difference between the two policies is WHERE lane-1 drivers move over:
  early  - as soon as they pass the warning sign (SIGN), whenever there's a gap
  zipper - stay in lane until the merge zone (last 4 cells), then take turns
Arrivals use their own random stream, so both roads get the identical cars.
"""
import random

L, END, SIGN = 180, 150, 50
VMAX, P_SLOW = 5, 0.2
CELL_M = 7.5
ZONE = 4


class Car:
    __slots__ = ("id", "lane", "x", "v", "t_in", "t_out", "px", "orig")

    def __init__(self, cid, lane, t):
        self.id, self.lane, self.x, self.v, self.t_in, self.t_out = cid, lane, 0, 3, t, None
        self.px = 0
        self.orig = lane


RUSH = 240  # rush hour: heavy arrivals for the first 4 simulated minutes, then light


def queue_len(cars):
    """Tailback in metres: distance from the merge point back to the start of the
    furthest jam, where a jam = 4+ crawling cars (v<=1) bunched within 5 cells.
    Lone dawdlers don't count, and a jam anywhere upstream counts (early-merge
    jams form near the sign, not at the merge point)."""
    xs = sorted(c.x for c in cars if c.x < END and c.v <= 1)
    if not xs:
        return 0.0
    clusters, cur = [], [xs[0]]
    for x in xs[1:]:
        if x - cur[-1] <= 5:
            cur.append(x)
        else:
            clusters.append(cur); cur = [x]
    clusters.append(cur)
    starts = [c[0] for c in clusters if len(c) >= 4]
    return (END - min(starts)) * CELL_M if starts else 0.0


def run(policy, steps, inflow=0.40, seed=1, record=False, track_step=None, light=0.12):
    arr = random.Random(seed)          # arrivals (shared between policies)
    dyn = random.Random(seed * 7919 + (0 if policy == "early" else 1))
    cars, done, frames = [], [], []
    nid = 0
    tracked = None
    owe = False  # zipper: True = it's the closing lane's turn
    turns = policy in ("zipper", "speed")
    speed = policy == "speed"   # zipper at speed: gaps opened early, no stopping to merge
    zone = 10 if speed else ZONE
    queue_hist = []
    for t in range(steps):
        occ = [dict(), dict()]
        for c in cars:
            occ[c.lane][c.x] = c
        # --- lane changes (lane 1 -> lane 0)
        for c in sorted([c for c in cars if c.lane == 1], key=lambda c: -c.x):
            want = (c.x >= SIGN) if policy == "early" else (c.x >= END - zone)  # late / zipper / speed wait
            if not want or c.x in occ[0]:
                continue
            # gap behind in lane 0
            back = next((occ[0][x] for x in range(c.x - 1, max(-1, c.x - 1 - VMAX - 1), -1) if x in occ[0]), None)
            need = 0 if (turns and owe) else 1 + (back.v if back else 0)
            if back is not None and c.x - back.x <= need:
                continue
            del occ[1][c.x]
            c.lane = 0
            if speed:   # keep momentum, limited only by the car ahead
                ahead = next((x for x in range(c.x + 1, c.x + VMAX + 2) if x in occ[0]), None)
                c.v = min(c.v, (ahead - c.x - 1) if ahead is not None else VMAX)
            else:
                c.v = min(c.v, 2)
            occ[0][c.x] = c
            owe = False
        # --- NaSch update
        for lane in (0, 1):
            xs = sorted(occ[lane])
            for i, x in enumerate(xs):
                c = occ[lane][x]
                nxt = xs[i + 1] if i + 1 < len(xs) else None
                gap = (nxt - x - 1) if nxt is not None else 10 ** 6
                if lane == 1:
                    gap = min(gap, END - x - 1)
                elif turns and owe and END - zone - 8 <= x < END:
                    reach = 6 if speed else 4
                    w = [y for y in range(x + 1, min(END, x + reach)) if y in occ[1] and (speed and y >= END - zone - 4 or occ[1][y].v <= 1)]
                    if w:
                        gap = min(gap, max(0, w[0] - x - 2))
                v = min(c.v + 1, VMAX, gap)
                if v > 0 and dyn.random() < P_SLOW:
                    v -= 1
                c.v = v
        for c in cars:
            c.px = c.x
            c.x += c.v
            if turns and c.lane == 0 and c.orig == 0 and c.px < END <= c.x:
                owe = True
        for c in cars:
            if c.x >= L and c.t_out is None:
                c.t_out = t
        done += [c for c in cars if c.t_out is not None]
        cars = [c for c in cars if c.t_out is None]
        # --- arrivals (same draws for both policies)
        for lane in (0, 1):
            r = arr.random()
            rate = inflow if t < RUSH else light
            if r < rate and not any(c.x <= 1 and c.lane == lane for c in cars):
                car = Car(nid, lane, t)
                nid += 1
                cars.append(car)
                if track_step is not None and tracked is None and lane == 1 and t >= track_step:
                    tracked = car.id
        # queue: furthest-back car crawling (v<=1) upstream of the merge
        queue_hist.append(queue_len(cars))
        if record:
            frames.append([(c.id, c.lane, c.px, c.x, c.v) for c in cars])
    through = [c for c in done]
    res = {
        "through": len(through),
        "queue_m": max(queue_hist),
        "clear_s": next((t for t in range(len(queue_hist) - 1, -1, -1) if queue_hist[t] > 0), 0),
        "queue_hist": queue_hist,
        "frames": frames,
        "delay_s": (lambda ts: sum(ts) / len(ts) if ts else 0)([c.t_out - c.t_in - L / 4.5 for c in done if c.t_in < RUSH]),
        "tracked": tracked,
        "tracked_time": next((c.t_out - c.t_in for c in done if c.id == tracked), None),
    }
    return res


if __name__ == "__main__":
    import sys, statistics as st
    for inflow in (0.28, 0.32, 0.36, 0.42):
        out = {}
        for pol in ("early", "zipper"):
            rs = [run(pol, 400, inflow, seed=s) for s in range(20)]
            out[pol] = (st.mean(r["through"] for r in rs), st.mean(r["queue_m"] for r in rs))
        print(inflow, {k: (round(a, 1), round(b)) for k, (a, b) in out.items()})
