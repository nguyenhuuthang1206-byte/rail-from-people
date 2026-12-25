"""Railway from population alone.

1. A dense web of links between the population peaks is thinned to a core that stays direct.
2. Simulated annealing edits the whole network at once: junctions move, links bend, split,
   merge, appear and vanish, and branches grow towards people who are not served yet.
3. It minimises kilometres of track plus the price of losing a test. The real network is
   unknown, so each of its three figures is treated as a spread, not a number: serving more
   people than a real network usually does is worth track only while it still cuts the risk.
   The expected share of people served is estimated from how dense and how central the
   population is (EXPECT: a three-term regression; no place is stored or recognised).
"""
import json, math, sys
from concurrent.futures import ProcessPoolExecutor
from collections import namedtuple
import numpy as np
from numba import njit
from scipy.spatial import Delaunay, cKDTree

EXPECT = (-0.2213, 0.0645, 0.6177)            # people served by a real network: 1, ln(typical density), share within 10 km
COVER_SD = 0.115
DETOUR, DETOUR_SD = 1.69, 0.13                # real networks: mean detour
CUT, CUT_SD = 0.23, 0.11                      # real networks: share of track where one break strands a peak
STAKE = 340.0                                 # km of track that losing one test is worth
SWEEPS, MOVES, SEEDS = 1500, 6000, (1, 2)
REACH, HALF = 0.996, 30.0
NMAX, LMAX, DMAX = 4000, 6000, 10

St = namedtuple("St", "X deg adjn adjl la lb bw cnt W C bs bi sc fn fl ln lp nn npos ic P")
# sc: 0 covered weight, 1 length   ic: 0 free nodes, 1 free links, 2 live links, 3 live nodes, 4 peaks


@njit
def seg(st, ax, ay, bx, by, s):
    vx, vy = bx - ax, by - ay
    LL = vx * vx + vy * vy
    x0 = max(0, int(min(ax, bx) - REACH + 31)); x1 = min(61, int(max(ax, bx) + REACH + 31))
    y0 = max(0, int(min(ay, by) - REACH + 31)); y1 = min(61, int(max(ay, by) + REACH + 31))
    L = math.sqrt(LL) + 1e-12
    for gx in range(x0, x1 + 1):
        for gy in range(y0, y1 + 1):
            # skip buckets whose centre is far from the line
            if abs((gx - 30.5 - ax) * vy - (gy - 30.5 - ay) * vx) > (REACH + 0.71) * L:
                continue
            g = gx * 62 + gy
            for k in range(st.bs[g], st.bs[g + 1]):
                i = st.bi[k]
                qx, qy = st.C[i, 0] - ax, st.C[i, 1] - ay
                t = (qx * vx + qy * vy) / LL if LL > 1e-12 else 0.0
                t = 0.0 if t < 0 else 1.0 if t > 1 else t
                dx, dy = qx - t * vx, qy - t * vy
                if dx * dx + dy * dy <= REACH * REACH:
                    if s > 0:
                        if st.cnt[i] == 0:
                            st.sc[0] += st.W[i]
                        st.cnt[i] += 1
                    else:
                        st.cnt[i] -= 1
                        if st.cnt[i] == 0:
                            st.sc[0] -= st.W[i]


@njit
def dist(st, a, b):
    return math.hypot(st.X[a, 0] - st.X[b, 0], st.X[a, 1] - st.X[b, 1])


@njit
def linked(st, a, b):
    for k in range(st.deg[a]):
        if st.adjn[a, k] == b:
            return True
    return False


@njit
def cover_link(st, l, s):
    a, b = st.la[l], st.lb[l]
    seg(st, st.X[a, 0], st.X[a, 1], st.X[b, 0], st.X[b, 1], s)
    st.sc[1] += s * dist(st, a, b)


@njit
def add_link(st, a, b, w):
    st.ic[1] -= 1
    l = st.fl[st.ic[1]]
    st.la[l] = a; st.lb[l] = b; st.bw[l] = w
    for u, v in ((a, b), (b, a)):
        st.adjn[u, st.deg[u]] = v; st.adjl[u, st.deg[u]] = l; st.deg[u] += 1
    st.lp[l] = st.ic[2]; st.ln[st.ic[2]] = l; st.ic[2] += 1
    cover_link(st, l, 1)
    return l


@njit
def del_link(st, l):
    cover_link(st, l, -1)
    for u in (st.la[l], st.lb[l]):
        for k in range(st.deg[u]):
            if st.adjl[u, k] == l:
                st.deg[u] -= 1
                st.adjn[u, k] = st.adjn[u, st.deg[u]]; st.adjl[u, k] = st.adjl[u, st.deg[u]]
                break
    st.ic[2] -= 1
    m = st.ln[st.ic[2]]
    st.ln[st.lp[l]] = m; st.lp[m] = st.lp[l]
    st.fl[st.ic[1]] = l; st.ic[1] += 1


@njit
def new_node(st, x, y):
    st.ic[0] -= 1
    u = st.fn[st.ic[0]]
    st.X[u, 0] = min(HALF, max(-HALF, x)); st.X[u, 1] = min(HALF, max(-HALF, y)); st.deg[u] = 0
    st.npos[u] = st.ic[3]; st.nn[st.ic[3]] = u; st.ic[3] += 1
    return u


@njit
def del_node(st, u):
    st.ic[3] -= 1
    m = st.nn[st.ic[3]]
    st.nn[st.npos[u]] = m; st.npos[m] = st.npos[u]
    st.fn[st.ic[0]] = u; st.ic[0] += 1


@njit
def cut_km(st, wk):
    """Expected km of track where one break strands a counted peak; -1 if not connected."""
    disc, low, par, ptr, sub, stack = wk
    n = st.ic[3]
    for k in range(n):
        disc[st.nn[k]] = -1
    tot = 0.0
    for i in range(st.ic[4]):
        tot += math.log(1 - st.P[i])
    t, sp, out, seen = 0, 0, 0.0, 1
    stack[0] = 0; disc[0] = low[0] = 0; par[0] = -1; ptr[0] = 0; sub[0] = math.log(1 - st.P[0]); sp = 1; t = 1
    while sp:
        u = stack[sp - 1]
        if ptr[u] < st.deg[u]:
            v = st.adjn[u, ptr[u]]; ptr[u] += 1
            if disc[v] < 0:
                disc[v] = low[v] = t; t += 1; seen += 1
                par[v] = u; ptr[v] = 0; sub[v] = math.log(1 - st.P[v]) if v < st.ic[4] else 0.0
                stack[sp] = v; sp += 1
            elif v != par[u] and disc[v] < low[u]:
                low[u] = disc[v]
        else:
            sp -= 1
            p = par[u]
            if p >= 0:
                if low[u] < low[p]:
                    low[p] = low[u]
                sub[p] += sub[u]
                if low[u] > disc[p] and sub[u] < 0:
                    out += dist(st, u, p) * (1 - math.exp(sub[u])) * (1 - math.exp(tot - sub[u]))
    return out if seen == n else -1.0


@njit
def detour(st, dw, D, pred, order, heapk, heapv, acc, flows):
    """Weighted mean detour over peak pairs. With flows, also each link's share of it."""
    m, n = st.ic[4], st.ic[3]
    if flows:
        for k in range(st.ic[2]):
            st.bw[st.ln[k]] = 0.0
    tot = 0.0
    for s in range(m - 1):
        for k in range(n):
            u = st.nn[k]
            D[u] = 1e18; acc[u] = 0.0
        D[s] = 0.0; pred[s] = -1
        hn, no, left = 1, 0, m - 1 - s
        heapk[0] = 0.0; heapv[0] = s
        while hn:
            du, u = heapk[0], heapv[0]
            hn -= 1
            kx, vx = heapk[hn], heapv[hn]
            i = 0
            while True:
                c = 2 * i + 1
                if c >= hn:
                    break
                if c + 1 < hn and heapk[c + 1] < heapk[c]:
                    c += 1
                if heapk[c] >= kx:
                    break
                heapk[i] = heapk[c]; heapv[i] = heapv[c]; i = c
            heapk[i] = kx; heapv[i] = vx
            if du > D[u]:
                continue
            order[no] = u; no += 1
            if s < u < m:
                left -= 1
                tot += dw[s, u] * du; acc[u] += dw[s, u]
                if left == 0:
                    break
            for k in range(st.deg[u]):
                v = st.adjn[u, k]
                if st.deg[v] == 1 and v >= m:
                    continue
                dv = du + dist(st, u, v)
                if dv < D[v] - 1e-12:
                    D[v] = dv; pred[v] = st.adjl[u, k]
                    i = hn; hn += 1
                    while i > 0:
                        p = (i - 1) // 2
                        if heapk[p] <= dv:
                            break
                        heapk[i] = heapk[p]; heapv[i] = heapv[p]; i = p
                    heapk[i] = dv; heapv[i] = v
        if left:
            return 1e9
        if flows:
            for q in range(no - 1, 0, -1):
                u = order[q]
                if acc[u] > 0:
                    l = pred[u]
                    st.bw[l] += acc[u]
                    acc[st.la[l] + st.lb[l] - u] += acc[u]
    return tot


@njit
def nearest(st, x, y):
    best, bl, bt = 1e18, -1, 0.0
    for k in range(st.ic[2]):
        l = st.ln[k]
        ax, ay = st.X[st.la[l], 0], st.X[st.la[l], 1]
        vx, vy = st.X[st.lb[l], 0] - ax, st.X[st.lb[l], 1] - ay
        LL = vx * vx + vy * vy + 1e-12
        t = ((x - ax) * vx + (y - ay) * vy) / LL
        t = 0.0 if t < 0 else 1.0 if t > 1 else t
        dx, dy = x - ax - t * vx, y - ay - t * vy
        d = dx * dx + dy * dy
        if d < best:
            best, bl, bt = d, l, t
    return math.sqrt(best), bl, bt


@njit
def risk(z):
    """Chance of losing a test when the network is z spreads clear of the expected real one."""
    return 1 / (1 + math.exp(1.7 * z)) if z > 0 else 0.5 - 0.425 * z


@njit
def anneal(st, dw, cumw, cov, dtr, brk, sweeps, moves, t0, t1, stake, seed, bestX, bestL, bestn):
    np.random.seed(seed)
    m = st.ic[4]
    wk = (np.zeros(NMAX, np.int64), np.zeros(NMAX, np.int64), np.zeros(NMAX, np.int64),
          np.zeros(NMAX, np.int64), np.zeros(NMAX), np.zeros(NMAX, np.int64))
    D, pred, order = np.zeros(NMAX), np.zeros(NMAX, np.int64), np.zeros(NMAX, np.int64)
    hk, hv, acc = np.zeros(4 * LMAX), np.zeros(4 * LMAX, np.int64), np.zeros(NMAX)
    sv_n, sv_w = np.zeros(DMAX, np.int64), np.zeros(DMAX)
    best = 1e18
    det = detour(st, dw, D, pred, order, hk, hv, acc, True)
    cut = cut_km(st, wk)
    for sw in range(sweeps):
        f = sw / max(1, sweeps - 1)
        temp = t0 * (t1 / t0) ** f
        sig = 1.2 * (0.12 / 1.2) ** f
        for mv in range(moves):
            r = np.random.random()
            cov0, len0 = st.sc[0], st.sc[1]
            thr = -temp * math.log(np.random.random() + 1e-300)
            if r < 0.52:                                    # move a free node
                u = st.nn[np.random.randint(0, st.ic[3])]
                if u < m:
                    continue
                x, y, pen = st.X[u, 0], st.X[u, 1], 0.0
                for k in range(st.deg[u]):
                    l = st.adjl[u, k]; pen -= st.bw[l] * dist(st, u, st.adjn[u, k]); cover_link(st, l, -1)
                if np.random.random() < 0.25 and st.deg[u] > 1:
                    cx = cy = 0.0
                    for k in range(st.deg[u]):
                        cx += st.X[st.adjn[u, k], 0]; cy += st.X[st.adjn[u, k], 1]
                    h = np.random.random() * 0.5
                    st.X[u, 0] = x + (cx / st.deg[u] - x) * h; st.X[u, 1] = y + (cy / st.deg[u] - y) * h
                else:
                    st.X[u, 0] = min(HALF, max(-HALF, x + sig * np.random.normal()))
                    st.X[u, 1] = min(HALF, max(-HALF, y + sig * np.random.normal()))
                for k in range(st.deg[u]):
                    l = st.adjl[u, k]; pen += st.bw[l] * dist(st, u, st.adjn[u, k]); cover_link(st, l, 1)
                if st.sc[1] - len0 + stake * (risk((dtr[0] - det - pen) / dtr[1]) - risk((dtr[0] - det) / dtr[1])) + stake * (risk((st.sc[0] - cov[0]) / cov[1]) - risk((cov0 - cov[0]) / cov[1])) > thr:
                    for k in range(st.deg[u]):
                        cover_link(st, st.adjl[u, k], -1)
                    st.X[u, 0] = x; st.X[u, 1] = y
                    for k in range(st.deg[u]):
                        cover_link(st, st.adjl[u, k], 1)
                else:
                    det += pen
            elif r < 0.62:                                  # take a free node out
                u = st.nn[np.random.randint(0, st.ic[3])]
                if u < m or st.deg[u] > 2:
                    continue
                if st.deg[u] == 1:
                    l = st.adjl[u, 0]; v = st.adjn[u, 0]
                    del_link(st, l)
                    if st.sc[1] - len0 + stake * (risk((st.sc[0] - cov[0]) / cov[1]) - risk((cov0 - cov[0]) / cov[1])) > thr:
                        add_link(st, u, v, 0.0)
                    else:
                        del_node(st, u)
                else:
                    v, w = st.adjn[u, 0], st.adjn[u, 1]
                    if linked(st, v, w):
                        continue
                    l1, l2 = st.adjl[u, 0], st.adjl[u, 1]
                    b1, b2 = st.bw[l1], st.bw[l2]; b = max(b1, b2)
                    pen = b * (dist(st, v, w) - dist(st, u, v) - dist(st, u, w))
                    del_link(st, l1); del_link(st, l2)
                    l = add_link(st, v, w, b)
                    if st.sc[1] - len0 + stake * (risk((dtr[0] - det - pen) / dtr[1]) - risk((dtr[0] - det) / dtr[1])) + stake * (risk((st.sc[0] - cov[0]) / cov[1]) - risk((cov0 - cov[0]) / cov[1])) > thr:
                        del_link(st, l); add_link(st, u, v, b1); add_link(st, u, w, b2)
                    else:
                        del_node(st, u); det += pen
            elif r < 0.70:                                  # bend a link
                l = st.ln[np.random.randint(0, st.ic[2])]
                a, b, w = st.la[l], st.lb[l], st.bw[l]
                L = dist(st, a, b)
                if L < 0.8 or st.ic[0] < 10:
                    continue
                t = 0.2 + 0.6 * np.random.random()
                x = st.X[a, 0] + t * (st.X[b, 0] - st.X[a, 0]) + 0.6 * sig * np.random.normal()
                y = st.X[a, 1] + t * (st.X[b, 1] - st.X[a, 1]) + 0.6 * sig * np.random.normal()
                u = new_node(st, x, y)
                del_link(st, l)
                l1 = add_link(st, a, u, w); l2 = add_link(st, u, b, w)
                pen = w * (dist(st, a, u) + dist(st, u, b) - L)
                if st.sc[1] - len0 + stake * (risk((dtr[0] - det - pen) / dtr[1]) - risk((dtr[0] - det) / dtr[1])) + stake * (risk((st.sc[0] - cov[0]) / cov[1]) - risk((cov0 - cov[0]) / cov[1])) > thr:
                    del_link(st, l1); del_link(st, l2); add_link(st, a, b, w); del_node(st, u)
                else:
                    det += pen
            elif r < 0.80:                                  # grow a branch
                i = np.searchsorted(cumw, np.random.random() * cumw[-1])
                if i >= len(cumw) or st.cnt[i] > 0 or st.ic[0] < 10:
                    continue
                x = st.C[i, 0] + 0.5 * np.random.normal(); y = st.C[i, 1] + 0.5 * np.random.normal()
                d, l, t = nearest(st, x, y)
                if d < 0.4 or d > 9:
                    continue
                a, b, w = st.la[l], st.lb[l], st.bw[l]
                cx = st.X[a, 0] + t * (st.X[b, 0] - st.X[a, 0]); cy = st.X[a, 1] + t * (st.X[b, 1] - st.X[a, 1])
                s = 1 - min(0.95, 0.9 * np.random.random() / d)
                x, y = cx + (x - cx) * s, cy + (y - cy) * s
                split = t * dist(st, a, b) > 0.15 and (1 - t) * dist(st, a, b) > 0.15
                c = a if t < 0.5 else b
                if not split and st.deg[c] >= DMAX - 1:
                    continue
                if split:
                    c = new_node(st, cx, cy)
                    del_link(st, l); l1 = add_link(st, a, c, w); l2 = add_link(st, c, b, w)
                u = new_node(st, x, y)
                l3 = add_link(st, c, u, 0.0)
                if st.sc[1] - len0 + stake * (risk((st.sc[0] - cov[0]) / cov[1]) - risk((cov0 - cov[0]) / cov[1])) > thr:
                    del_link(st, l3); del_node(st, u)
                    if split:
                        del_link(st, l1); del_link(st, l2); add_link(st, a, b, w); del_node(st, c)
            elif r < 0.89:                                  # two links share a trunk
                u = st.nn[np.random.randint(0, st.ic[3])]
                if st.deg[u] < 2 or st.ic[0] < 10 or (st.deg[u] == 2 and u >= m):
                    continue
                i = np.random.randint(0, st.deg[u]); j = np.random.randint(0, st.deg[u])
                if i == j:
                    continue
                v, w, l1, l2 = st.adjn[u, i], st.adjn[u, j], st.adjl[u, i], st.adjl[u, j]
                d1, d2 = dist(st, u, v), dist(st, u, w)
                if d1 < 0.1 or d2 < 0.1:
                    continue
                ex = (st.X[v, 0] - st.X[u, 0]) / d1 + (st.X[w, 0] - st.X[u, 0]) / d2
                ey = (st.X[v, 1] - st.X[u, 1]) / d1 + (st.X[w, 1] - st.X[u, 1]) / d2
                h = np.random.random() * min(d1, d2) * 0.6
                if ex * ex + ey * ey < 0.8:
                    continue
                b1, b2 = st.bw[l1], st.bw[l2]
                s = new_node(st, st.X[u, 0] + h * ex, st.X[u, 1] + h * ey)
                del_link(st, l1); del_link(st, l2)
                k1 = add_link(st, u, s, b1 + b2); k2 = add_link(st, s, v, b1); k3 = add_link(st, s, w, b2)
                pen = (b1 + b2) * dist(st, u, s) + b1 * (dist(st, s, v) - d1) + b2 * (dist(st, s, w) - d2)
                e = st.sc[1] - len0 + stake * (risk((dtr[0] - det - pen) / dtr[1]) - risk((dtr[0] - det) / dtr[1])) + stake * (risk((st.sc[0] - cov[0]) / cov[1]) - risk((cov0 - cov[0]) / cov[1]))
                if e <= thr:
                    c = cut_km(st, wk)
                    e += stake * (risk((brk[0] - c / st.sc[1]) / brk[1]) - risk((brk[0] - cut / st.sc[1]) / brk[1]))
                if e > thr:
                    del_link(st, k1); del_link(st, k2); del_link(st, k3)
                    add_link(st, u, v, b1); add_link(st, u, w, b2); del_node(st, s)
                else:
                    cut = c; det += pen
            elif r < 0.965:                                 # pull a junction into its neighbour
                s = st.nn[np.random.randint(0, st.ic[3])]
                if s < m or st.deg[s] < 3:
                    continue
                i = np.random.randint(0, st.deg[s])
                u, n0 = st.adjn[s, i], st.deg[s]
                if st.deg[u] + n0 > DMAX - 1:
                    continue
                bad, pen = False, -st.bw[st.adjl[s, i]] * dist(st, s, u)
                for k in range(n0):
                    sv_n[k] = st.adjn[s, k]; sv_w[k] = st.bw[st.adjl[s, k]]
                    if sv_n[k] != u:
                        bad |= linked(st, u, sv_n[k])
                        pen += sv_w[k] * (dist(st, u, sv_n[k]) - dist(st, s, sv_n[k]))
                if bad:
                    continue
                while st.deg[s]:
                    del_link(st, st.adjl[s, 0])
                for k in range(n0):
                    if sv_n[k] != u:
                        add_link(st, u, sv_n[k], sv_w[k])
                if st.sc[1] - len0 + stake * (risk((dtr[0] - det - pen) / dtr[1]) - risk((dtr[0] - det) / dtr[1])) + stake * (risk((st.sc[0] - cov[0]) / cov[1]) - risk((cov0 - cov[0]) / cov[1])) > thr:
                    for k in range(n0):
                        if sv_n[k] != u:
                            for q in range(st.deg[u]):
                                if st.adjn[u, q] == sv_n[k]:
                                    del_link(st, st.adjl[u, q]); break
                    for k in range(n0):
                        add_link(st, s, sv_n[k], sv_w[k])
                else:
                    del_node(st, s); det += pen
                    cut = cut_km(st, wk)
            else:                                           # remove, add or re-route a link
                l = st.ln[np.random.randint(0, st.ic[2])]
                a, b, w = st.la[l], st.lb[l], st.bw[l]
                kind = np.random.randint(0, 3)
                if np.random.random() < 0.5:
                    a, b = b, a
                c = -1
                if kind > 0:
                    for q in range(12):
                        c = st.nn[np.random.randint(0, st.ic[3])]
                        if c != a and c != b and dist(st, a, c) < 1.5 + dist(st, a, b) * 1.3 and not linked(st, a, c):
                            break
                        c = -1
                    if c < 0 or st.deg[c] >= DMAX - 1 or st.deg[a] >= DMAX - 1:
                        continue
                if kind < 2:
                    del_link(st, l)
                if kind > 0:
                    l2 = add_link(st, a, c, w)
                e = st.sc[1] - len0 + stake * (risk((st.sc[0] - cov[0]) / cov[1]) - risk((cov0 - cov[0]) / cov[1]))
                nd, nc = det, cut
                if e <= thr + (30.0 if kind == 2 else 0.0):
                    nc = cut_km(st, wk)
                    if nc < 0:
                        e = 1e9
                    else:
                        e += stake * (risk((brk[0] - nc / st.sc[1]) / brk[1]) - risk((brk[0] - cut / st.sc[1]) / brk[1]))
                        if (w > 0 or kind == 2) and (kind == 2 or e <= thr):
                            nd = detour(st, dw, D, pred, order, hk, hv, acc, False)
                            e += stake * (risk((dtr[0] - nd) / dtr[1]) - risk((dtr[0] - det) / dtr[1]))
                if e > thr:
                    if kind > 0:
                        del_link(st, l2)
                    if kind < 2:
                        add_link(st, a, b, w)
                else:
                    det, cut = nd, nc
                    if kind < 2 or nd < 1e8:
                        det = detour(st, dw, D, pred, order, hk, hv, acc, True)
        # fresh measures, new prices, best network so far
        det = detour(st, dw, D, pred, order, hk, hv, acc, True)
        cut = cut_km(st, wk)
        cost = st.sc[1] + stake * (risk((st.sc[0] - cov[0]) / cov[1]) + risk((dtr[0] - det) / dtr[1])
                                   + risk((brk[0] - cut / st.sc[1]) / brk[1]))
        if cut >= 0 and cost < best:
            best = cost
            bestn[0] = st.ic[2]
            for k in range(st.ic[2]):
                l = st.ln[k]
                bestL[k, 0] = st.la[l]; bestL[k, 1] = st.lb[l]
            bestX[:] = st.X
    return best


def thin(P, dw, limit):
    """Dense web of peak links, thinned while the detour stays under the limit."""
    n = len(P)
    d = np.hypot(*(P[:, None] - P[None]).transpose(2, 0, 1))
    E = {(int(min(a, b)), int(max(a, b))) for t in Delaunay(P).simplices for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2]))}
    E = [e for e in sorted(E, key=lambda e: -d[e])]
    return np.array(_thin(np.array(E), d, dw, limit))


@njit
def _apsp(E, on, d):
    n = len(d)
    D = np.full((n, n), 1e6)
    for i in range(n):
        D[i, i] = 0
    for k in range(len(E)):
        if on[k]:
            a, b = E[k]
            D[a, b] = D[b, a] = d[a, b]
    for k in range(n):
        for i in range(n):
            x = D[i, k]
            if x < 1e6:
                for j in range(n):
                    if x + D[k, j] < D[i, j]:
                        D[i, j] = x + D[k, j]
    return D


@njit
def _thin(E, d, dw, limit):
    on = np.ones(len(E), np.bool_)
    deg = np.zeros(len(d), np.int64)
    for a, b in E:
        deg[a] += 1; deg[b] += 1
    cur = (dw * np.triu(_apsp(E, on, d))).sum()
    while True:
        best, bk, bm = -1.0, -1, 0.0
        for k in range(len(E)):
            if not on[k] or deg[E[k, 0]] <= 2 or deg[E[k, 1]] <= 2:
                continue
            on[k] = False
            m = (dw * np.triu(_apsp(E, on, d))).sum()
            on[k] = True
            if m <= limit:
                v = d[E[k, 0], E[k, 1]] / (max(m - cur, 0) + 2e-4)
                if v > best:
                    best, bk, bm = v, k, m
        if bk < 0:
            return E[on]
        on[bk] = False; cur = bm
        deg[E[bk, 0]] -= 1; deg[E[bk, 1]] -= 1


def export(X, links, m):
    used = list(range(m)) + sorted({int(u) for l in links for u in l if u >= m})
    new = {u: i for i, u in enumerate(used)}
    return {"nodes": [[float(X[u, 0]), float(X[u, 1])] for u in used], "links": [[new[int(a)], new[int(b)]] for a, b in links],
            "peaks": list(range(m))}


def build(city, seed=1, sweeps=SWEEPS, moves=MOVES, t0=0.5, t1=0.03, stake=STAKE):
    X = np.array(city["people"], float)
    W, C = X[:, 2] / X[:, 2].sum(), X[:, :2].copy()
    P = np.array(city["peaks"], float)
    near = W[np.hypot(C[:, 0], C[:, 1]) < 10].sum()
    cover = EXPECT[0] + EXPECT[1] * math.log((W * X[:, 2]).sum()) + EXPECT[2] * near
    m = len(P)
    p = np.full(m, 0.9)
    d = np.hypot(*(P[:, None] - P[None]).transpose(2, 0, 1)) + 1e-9
    dw = np.triu(np.outer(p, p), 1)
    dw = dw / dw.sum() / d
    E = thin(P, dw, 1.4)
    g = np.clip((C + 31).astype(int), 0, 61); g = g[:, 0] * 62 + g[:, 1]
    order = np.argsort(g, kind="stable")
    bk = np.searchsorted(g[order], np.arange(62 * 62 + 1))
    st = St(np.zeros((NMAX, 2)), np.zeros(NMAX, np.int64), np.zeros((NMAX, DMAX), np.int64), np.zeros((NMAX, DMAX), np.int64),
            np.zeros(LMAX, np.int64), np.zeros(LMAX, np.int64), np.zeros(LMAX), np.zeros(len(C), np.int64), W, C, bk, order,
            np.zeros(2), np.arange(NMAX)[::-1].copy(), np.arange(LMAX)[::-1].copy(), np.zeros(LMAX, np.int64), np.zeros(LMAX, np.int64),
            np.zeros(NMAX, np.int64), np.zeros(NMAX, np.int64), np.array([NMAX, LMAX, 0, 0, m]), p)
    for q in P:
        new_node(st, q[0], q[1])
    for a, b in E:
        if st.deg[a] < DMAX - 1 and st.deg[b] < DMAX - 1:
            add_link(st, a, b, 0.0)
    bX, bL, bn = np.zeros((NMAX, 2)), np.zeros((LMAX, 2), np.int64), np.zeros(1, np.int64)
    best = anneal(st, dw, np.cumsum(W), (cover, COVER_SD), (DETOUR, DETOUR_SD), (CUT, CUT_SD), int(sweeps), int(moves), t0, t1, stake, int(seed), bX, bL, bn)
    return best, export(bX, bL[:bn[0]], m)


def solve(city):
    """One search per processor; the cheaper network wins."""
    with ProcessPoolExecutor(len(SEEDS)) as ex:
        runs = list(ex.map(build, [city] * len(SEEDS), SEEDS))
    return min(runs, key=lambda r: r[0])[1]


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        city = json.load(f)
    net = solve({"people": city["people"], "peaks": city["peaks"]})
    with open(sys.argv[2], "w") as f:
        json.dump(net, f)
