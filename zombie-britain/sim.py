"""Dotcrowd 003 · a zombie outbreak in Britain. Metapopulation simulation, every place a crowd of dots.
Rules (per 2-hour step):
 1. A zombie lunges at someone roughly every 2 hours (more often in big, dense cities).
 2. Each fight: the human wins (zombie destroyed) or gets bitten. Base odds: 1 win : 2 bites.
 3. A bitten person turns 12 hours later on average, and until then travels like anyone else.
 4. People make normal trips between places (more between big, close places: a gravity model).
 5. When a place has zombies on its streets, people there start to flee to nearby places.
 6. Zombies wander slowly to places within ~60 km. They can't cross the sea.
Scenarios change rules 4-5 (travel, fleeing) and rule 2 (fighting back) after the national alarm."""
import numpy as np, json, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from places import P, ISLAND
NAMES = [p[0] for p in P]; LAT = np.array([p[1] for p in P]); LON = np.array([p[2] for p in P]); TOWN = np.array([p[3] for p in P], float)
N_NODES = len(P); GB_POP = 65.5e6
# countryside & small towns spread over places (smaller places get relatively more surroundings)
w = TOWN ** 0.6; isl = np.array([n in ISLAND for n in NAMES])
w[isl] = 0
POP = TOWN + (GB_POP - TOWN.sum()) * w / w.sum()
DENS = (TOWN / 1e5) ** 0.2                                   # city contact boost (London ~2.5x a 100k town)
# distances (km)
R = 6371.0; la, lo = np.radians(LAT), np.radians(LON)
dlat = la[:, None] - la[None, :]; dlon = lo[:, None] - lo[None, :]
a = np.sin(dlat / 2) ** 2 + np.cos(la[:, None]) * np.cos(la[None, :]) * np.sin(dlon / 2) ** 2
D = 2 * R * np.arcsin(np.sqrt(a)); np.fill_diagonal(D, 1e9)
# island ferry links (port: island)
FERRY = {"Isle of Wight": ["Portsmouth", "Southampton"], "Isle of Man": ["Liverpool", "Lancaster"],
         "Kirkwall (Orkney)": ["Thurso", "Aberdeen"], "Lerwick (Shetland)": ["Aberdeen", "Kirkwall (Orkney)"],
         "Stornoway (Hebrides)": ["Ullapool", "Portree (Skye)"]}
idx = {n: i for i, n in enumerate(NAMES)}
# travel matrix: gravity, rows sum to 1 (destination shares)
G = np.outer(POP, POP) / np.maximum(D, 15) ** 2
for i in range(N_NODES):
    for j in range(N_NODES):
        if (isl[i] or isl[j]) and i != j:
            ok = (NAMES[i] in FERRY and NAMES[j] in FERRY[NAMES[i]]) or (NAMES[j] in FERRY and NAMES[i] in FERRY[NAMES[j]])
            G[i, j] = G[i, j] * 3 if ok else 0.0
np.fill_diagonal(G, 0); TRAVEL = G / G.sum(1, keepdims=True)
# fleeing: to nearby places within 150 km, by distance (and not to islands unless by ferry)
F = np.where(D < 150, 1 / np.maximum(D, 10), 0.0) * (POP ** 0.3)[None, :]
F[:, isl] = 0; F[isl, :] = 0
for isn, ports in FERRY.items():
    for p_ in ports: F[idx[p_], idx[isn]] = (1 / max(D[idx[p_], idx[isn]], 10)) * POP[idx[isn]] ** 0.3 * 0.3
rowsum = F.sum(1, keepdims=True); FLEE = np.divide(F, rowsum, out=np.zeros_like(F), where=rowsum > 0)
# zombie walking: places within 60 km over land
Wk = np.where(D < 60, 1 / np.maximum(D, 5), 0.0); Wk[:, isl] = 0; Wk[isl, :] = 0
for a_, b_ in (("Anglesey", "Bangor"), ("Portree (Skye)", "Fort William")):
    Wk[idx[a_], idx[b_]] = Wk[idx[b_], idx[a_]] = 1 / 40
rowsum = Wk.sum(1, keepdims=True); WALK = np.divide(Wk, rowsum, out=np.zeros_like(Wk), where=rowsum > 0)

SCEN = {
    "panic":    dict(trip=0.02, trip_after=0.02, flee=0.25, kappa=0.5, kappa_after=0.5),
    "stay_put": dict(trip=0.02, trip_after=0.002, flee=0.0, kappa=0.5, kappa_after=0.5),
    "flee_all": dict(trip=0.02, trip_after=0.02, flee=0.6, kappa=0.5, kappa_after=0.5),
    "fight":    dict(trip=0.02, trip_after=0.02, flee=0.25, kappa=0.5, kappa_after=1.0),
}
DT = 2 / 24; DAYS = 60; LUNGE = 12.0 * 0.5      # lunges per zombie per day at density 1 (one every ~4 h... scaled by DENS)
LATENT = 0.5                                     # days
ALARM_Z = 1000                                   # national alarm when Britain has 1,000 zombies

def run(n, scen, seed=0, seeds_node=None, alarm_delay=0.0, rec_nodes=False):
    s = SCEN[scen]; rng = np.random.default_rng(seed)
    S = np.tile(POP, (n, 1)); E = np.zeros((n, N_NODES)); Z = np.zeros((n, N_NODES)); X = np.zeros((n, N_NODES))
    p0 = POP * (~isl); p0 = p0 / p0.sum()
    start = rng.choice(N_NODES, size=n, p=p0) if seeds_node is None else np.full(n, seeds_node)
    Z[np.arange(n), start] = 1
    alarm = np.full(n, np.inf); reach = np.full((n, N_NODES), np.inf); fall = np.full((n, N_NODES), np.inf)
    daily = np.zeros((n, DAYS + 1, 3)); daily[:, 0] = [S.sum(1)[0], 0, 1]
    steps = int(DAYS / DT)
    rec = [] if rec_nodes else None
    for k in range(1, steps + 1):
        t = k * DT
        E = np.maximum(np.round(E), 0); Z = np.maximum(np.round(Z), 0); S = np.maximum(S, 0)
        after = t >= alarm[:, None] + alarm_delay
        trip = np.where(after, s["trip_after"], s["trip"]); kap = np.where(after, s["kappa_after"], s["kappa"])
        Nn = S + E + Z + 1e-9
        att = Z * LUNGE * DENS[None, :] * DT * (S / Nn)
        att = rng.poisson(np.minimum(att, S + Z))
        pb = 1 / (1 + kap)
        bites = rng.binomial(att.astype(np.int64), pb); kills = att - bites
        bites = np.minimum(bites, S); kills = np.minimum(kills, Z)
        S -= bites; E += bites; Z -= kills; X += kills
        turn = rng.binomial(E.astype(np.int64), 1 - np.exp(-DT / LATENT)); E -= turn; Z += turn
        # travel (S and E alike: nobody can tell who has been bitten)
        mvS = S * trip * DT; mvE = rng.binomial(E.astype(np.int64), np.minimum(1, trip * DT))
        # fleeing where zombies are visible (> 1 in 1,000 people)
        vis = (Z / Nn) > 1e-3
        fl = np.where(vis, s["flee"] * DT, 0.0)
        flS = S * fl; flE = rng.binomial(E.astype(np.int64), np.minimum(1, fl))
        S += -mvS - flS + mvS @ TRAVEL + flS @ FLEE
        E += -mvE - flE + mvE @ TRAVEL + flE @ FLEE
        E = np.round(E)
        # zombies wander
        wz = rng.binomial(Z.astype(np.int64), 0.15 * DT); Z += -wz + np.round(wz @ WALK)
        S = np.maximum(S, 0)
        tot = Z.sum(1)
        newly = (tot >= ALARM_Z) & np.isinf(alarm); alarm[newly] = t
        here = (E + Z) >= 1; reach = np.where(here & np.isinf(reach), t, reach)
        gone = (Z > S); fall = np.where(gone & np.isinf(fall), t, fall)
        if rec is not None: rec.append(np.stack([S[0], E[0], Z[0]]).astype(np.float32))
        if k % 12 == 0:
            d = k // 12; daily[:, d, 0] = S.sum(1); daily[:, d, 1] = E.sum(1); daily[:, d, 2] = Z.sum(1)
    out = dict(start=start, alarm=alarm, reach=reach, fall=fall, daily=daily, S_end=S, Z_end=Z)
    if rec is not None: out['nodes'] = np.stack(rec)
    return out

if __name__ == "__main__":
    import time; t0 = time.time()
    o = run(200, "panic", seed=1)
    print("secs", round(time.time() - t0, 1))
    d = o["daily"]; frac = 1 - d[:, :, 0] / GB_POP
    for day in (1, 3, 7, 14, 21, 30, 45, 60): print(day, "median % turned", round(float(np.median(frac[:, day])) * 100, 2), "zombies", int(np.median(d[:, day, 2])))
    print("alarm day median", np.median(o["alarm"]))
