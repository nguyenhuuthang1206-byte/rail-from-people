"""Railway from population alone.

1. A ring-rich core joins every population peak: start from a dense set of links and
   drop the least useful ones while the average detour and the single-break exposure
   stay under their limits.
2. Short branches are then grown, each time taking the one that brings the most new
   people within 1 km per km of track, until the coverage target is met.
3. A local search moves junctions, merges links that leave a node side by side and drops
   branch ends that no longer pay for their length. Growth and search alternate.
"""
import json, math, sys
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

P_DETOUR, P_CUT, P_COVER = 1.315, 0.010, 0.745
REACH = 0.995          # a cell counts when it is this close to track
MAXSEG = 7.0           # longest branch added in one step
SCALES = (1.6, 1.3, 1.0, 1.0, 0.8, 1.0)


def bridges_of(n, adj):
    """Bridges of an undirected graph given as adjacency sets (iterative Tarjan)."""
    disc, low, out, t = [-1] * n, [0] * n, [], 0
    order, parent = [], [-1] * n
    for s in range(n):
        if disc[s] >= 0 or not adj[s]:
            continue
        stack = [(s, iter(adj[s]))]
        disc[s] = low[s] = t; t += 1
        while stack:
            u, it = stack[-1]
            v = next(it, None)
            if v is None:
                stack.pop()
                p = parent[u]
                if p >= 0:
                    low[p] = min(low[p], low[u])
                    if low[u] > disc[p]:
                        out.append((p, u))
            elif disc[v] < 0:
                parent[v] = u; disc[v] = low[v] = t; t += 1
                stack.append((v, iter(adj[v])))
            elif v != parent[u]:
                low[u] = min(low[u], disc[v])
    return out


class Core:
    def __init__(self, P, weight):
        self.P, self.n, self.w = P, len(P), weight
        d = np.hypot(*(P[:, None, :] - P[None, :, :]).transpose(2, 0, 1))
        self.d = d
        E = set()
        for tri in Delaunay(P).simplices:
            for a, b in ((0, 1), (1, 2), (0, 2)):
                E.add((int(min(tri[a], tri[b])), int(max(tri[a], tri[b]))))
        for i in range(self.n):
            for j in np.argsort(d[i])[1:8]:
                E.add((min(i, int(j)), max(i, int(j))))
        self.E = E

    def measure(self, E):
        n = self.n
        r = [a for a, b in E] + [b for a, b in E]
        c = [b for a, b in E] + [a for a, b in E]
        M = csr_matrix((self.d[r, c], (r, c)), shape=(n, n))
        D = dijkstra(M, directed=False)
        if not np.isfinite(D).all():
            return None
        iu = np.triu_indices(n, 1)
        det = D[iu] / np.maximum(self.d[iu], 1e-6)
        ww = np.outer(self.w, self.w)[iu]
        adj = [set() for _ in range(n)]
        for a, b in E:
            adj[a].add(b); adj[b].add(a)
        cut = 0.0
        for a, b in bridges_of(n, adj):
            adj[a].discard(b); adj[b].discard(a)
            seen, st = {b}, [b]
            while st:
                u = st.pop()
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v); st.append(v)
            adj[a].add(b); adj[b].add(a)
            side = self.w[list(seen)].sum()
            other = self.w.sum() - side
            # the chance that this link strands a peak which really gets counted
            cut += self.d[a, b] * min(1.0, min(side, other))
        length = sum(self.d[a, b] for a, b in E)
        return float((det * ww).sum() / ww.sum()), cut, length

    def prune(self, detour, cut_km_share, total_guess):
        E = set(self.E)
        cur = self.measure(E)
        while True:
            # cheapest harm per km saved, evaluated lazily from the longest links
            best = None
            for e in sorted(E):
                trial = E - {e}
                m = self.measure(trial)
                if m is None or m[0] > detour or m[1] > cut_km_share * total_guess:
                    continue
                L = self.d[e]
                harm = max(m[0] - cur[0], 0) / detour + max(m[1] - cur[1], 0) / total_guess + 2e-4
                val = L / harm
                if best is None or val > best[0]:
                    best = (val, e, m)
            if best is None:
                return E
            E.remove(best[1]); cur = best[2]


class Net:
    def __init__(self, nodes, links, X, W):
        self.nodes = [list(map(float, p)) for p in nodes]
        self.links = [tuple(l) for l in links]
        self.X, self.W, self.tree = X, W, cKDTree(X)
        self.total = W.sum()
        self.rate = 0.0

    def cells(self, a, b):
        a, b = np.asarray(a), np.asarray(b)
        L = math.dist(a, b)
        mid = (a + b) / 2
        idx = np.asarray(self.tree.query_ball_point(mid, L / 2 + REACH), dtype=int)
        if not len(idx):
            return idx
        v = b - a
        q = self.X[idx] - a
        t = np.clip(q @ v / max(L * L, 1e-9), 0, 1)
        return idx[np.hypot(*(q - t[:, None] * v).T) <= REACH]

    def length(self):
        return sum(math.dist(self.nodes[a], self.nodes[b]) for a, b in self.links)

    def cover(self):
        got = np.zeros(len(self.X), bool)
        for a, b in self.links:
            got[self.cells(self.nodes[a], self.nodes[b])] = True
        return got

    def attach(self, q):
        """Nearest point of the track to q: (distance, link index, fraction, point)."""
        A = np.array([self.nodes[a] for a, b in self.links]); B = np.array([self.nodes[b] for a, b in self.links])
        V = B - A
        LL = np.maximum((V * V).sum(1), 1e-9)
        out = []
        for chunk in range(0, len(q), 400):
            Q = q[chunk:chunk + 400][:, None, :]
            t = np.clip(((Q - A) * V).sum(2) / LL, 0, 1)
            C = A + t[..., None] * V
            d = np.hypot(*(Q - C).transpose(2, 0, 1))
            k = d.argmin(1)
            r = np.arange(len(k))
            out += list(zip(d[r, k], k, t[r, k], C[r, k]))
        return out

    def join(self, k, t, c, q):
        a, b = self.links[k]
        if math.dist(c, self.nodes[a]) < 0.05:
            u = a
        elif math.dist(c, self.nodes[b]) < 0.05:
            u = b
        else:
            u = len(self.nodes)
            self.nodes.append([float(c[0]), float(c[1])])
            self.links[k] = (a, u)
            self.links.append((u, b))
        v = len(self.nodes)
        self.nodes.append([float(q[0]), float(q[1])])
        self.links.append((u, v))

    def grow(self, target):
        got = self.cover()
        while self.W[got].sum() < target * self.total:
            free = np.where(~got)[0]
            fw = self.W[free]
            # where are the most uncovered people within reach of a single spot
            ftree = cKDTree(self.X[free])
            local = np.array([fw[n].sum() for n in ftree.query_ball_point(self.X[free], 1.5)])
            cand = free[np.argsort(-local, kind="stable")[:500]]
            best = None
            for q, (d, k, t, c) in zip(self.X[cand], self.attach(self.X[cand])):
                if d < 0.3:
                    continue
                if d > MAXSEG:
                    q = c + (q - c) * MAXSEG / d
                    d = MAXSEG
                # stop the branch a little short of the far cell: it is covered anyway
                for short in (0.0, 0.8):
                    if d - short < 0.3:
                        continue
                    e = c + (q - c) * (d - short) / d
                    ids = self.cells(c, e)
                    gain = self.W[ids][~got[ids]].sum()
                    val = gain / (d - short)
                    if best is None or val > best[0]:
                        best = (val, k, t, c, e, ids)
            if best is None or best[0] <= 0:
                break
            self.rate = 0.8 * self.rate + 0.2 * best[0] if self.rate else best[0]
            _, k, t, c, e, ids = best
            self.join(k, t, c, e)
            got[ids] = True
        return got

    def polish(self, target, rate_scale=1.0, rounds=6):
        """Local search on covered people minus the price of track."""
        count = np.zeros(len(self.X), int)
        sets = {}
        for i, (a, b) in enumerate(self.links):
            sets[i] = self.cells(self.nodes[a], self.nodes[b])
            count[sets[i]] += 1
        inc = {}
        for i, (a, b) in enumerate(self.links):
            inc.setdefault(a, set()).add(i); inc.setdefault(b, set()).add(i)
        links = dict(enumerate(self.links))
        nxt = len(links)
        rate = rate_scale * self.rate

        def swap(old, new):
            """Value of replacing links `old` by segments `new` [(a_xy, b_xy)]."""
            lost = np.zeros(0, int)
            for i in old:
                count[sets[i]] -= 1
            touched = np.unique(np.concatenate([sets[i] for i in old] + [np.zeros(0, int)])).astype(int)
            got = [self.cells(a, b) for a, b in new]
            add = np.unique(np.concatenate(got + [np.zeros(0, int)])).astype(int)
            lost = touched[count[touched] == 0]
            dw = self.W[add[count[add] == 0]].sum() - self.W[lost].sum()
            for i in old:
                count[sets[i]] += 1
            dl = sum(math.dist(a, b) for a, b in new) - sum(math.dist(*(self.nodes[u] for u in links[i])) for i in old)
            return dw - rate * dl, got

        def drop(i):
            a, b = links.pop(i)
            count[sets.pop(i)] -= 1
            inc[a].discard(i); inc[b].discard(i)

        def put(a, b, cells=None):
            nonlocal nxt
            links[nxt] = (a, b)
            sets[nxt] = self.cells(self.nodes[a], self.nodes[b]) if cells is None else cells
            count[sets[nxt]] += 1
            inc.setdefault(a, set()).add(nxt); inc.setdefault(b, set()).add(nxt)
            nxt += 1

        other = lambda i, u: links[i][0] if links[i][1] == u else links[i][1]
        dirs = [(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)) for k in range(8)]
        for r in range(rounds):
            step = (0.9, 0.6, 0.4, 0.25, 0.15, 0.1)[min(r, 5)]
            # 1. two links leaving a node at a sharp angle share a short trunk
            for u in list(inc):
                while len(inc[u]) >= 3:
                    ids = sorted(inc[u]); pu = np.array(self.nodes[u]); best = None
                    vec = {i: np.array(self.nodes[other(i, u)]) - pu for i in ids}
                    for x in range(len(ids)):
                        for y in range(x + 1, len(ids)):
                            i, j = ids[x], ids[y]
                            a, b = vec[i], vec[j]
                            cos = a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)
                            if cos > -0.4 and (best is None or cos > best[0]):
                                best = (cos, i, j)
                    if best is None:
                        break
                    _, i, j = best
                    v, w = other(i, u), other(j, u)
                    if v == w:
                        break
                    T = np.array([self.nodes[u], self.nodes[v], self.nodes[w]])
                    s = T.mean(0)
                    for _ in range(12):
                        d = np.maximum(np.linalg.norm(T - s, axis=1), 1e-6)
                        s = (T / d[:, None]).sum(0) / (1 / d).sum()
                    if np.linalg.norm(s - pu) < 0.15:
                        break
                    value, got = swap([i, j], [(self.nodes[u], s), (s, self.nodes[v]), (s, self.nodes[w])])
                    if value <= 1e-9:
                        break
                    # the shared trunk must not turn a loop into a dead end
                    def reaches(start, goal):
                        seen, st = {start}, [start]
                        while st:
                            x = st.pop()
                            for e in inc.get(x, ()):
                                if e in (i, j):
                                    continue
                                y = other(e, x)
                                if y == goal:
                                    return True
                                if y not in seen:
                                    seen.add(y); st.append(y)
                        return False
                    if (reaches(v, u) or reaches(w, u)) is False and reaches(v, w):
                        break
                    m = len(self.nodes); self.nodes.append([float(s[0]), float(s[1])])
                    drop(i); drop(j)
                    put(u, m, got[0]); put(m, v, got[1]); put(m, w, got[2])
            # 2. move free nodes, or take them out
            for u in list(inc):
                if u < self.npeaks or not inc[u]:
                    continue
                ids = list(inc[u]); nb = [other(i, u) for i in ids]
                if len(ids) == 1:
                    value, _ = swap(ids, [])
                    if value > 0:
                        drop(ids[0]); continue
                if len(ids) == 2 and nb[0] != nb[1] and not any(other(e, nb[0]) == nb[1] for e in inc[nb[0]]):
                    value, got = swap(ids, [(self.nodes[nb[0]], self.nodes[nb[1]])])
                    if value >= 0:
                        for i in ids:
                            drop(i)
                        put(nb[0], nb[1], got[0]); continue
                x0, y0 = self.nodes[u]
                c = np.mean([self.nodes[v] for v in nb], axis=0)
                trials = [(x0 + step * dx, y0 + step * dy) for dx, dy in dirs]
                trials.append((x0 + (c[0] - x0) * step / 2, y0 + (c[1] - y0) * step / 2))
                best = None
                for q in trials:
                    q = (min(30.0, max(-30.0, q[0])), min(30.0, max(-30.0, q[1])))
                    value, got = swap(ids, [(q, self.nodes[v]) for v in nb])
                    if value > 1e-9 and (best is None or value > best[0]):
                        best = (value, q, got)
                if best:
                    for i in ids:
                        drop(i)
                    self.nodes[u] = [float(best[1][0]), float(best[1][1])]
                    for v, g in zip(nb, best[2]):
                        put(u, v, g)
            # 3. long links get a free node so they can bend towards people
            if r % 2 == 0:
                for i in list(links):
                    a, b = links[i]
                    if math.dist(self.nodes[a], self.nodes[b]) > 2.5:
                        m = len(self.nodes)
                        self.nodes.append([(self.nodes[a][0] + self.nodes[b][0]) / 2, (self.nodes[a][1] + self.nodes[b][1]) / 2])
                        drop(i); put(a, m); put(m, b)
        self.links = list(links.values())


def build(city, detour=P_DETOUR, cut=P_CUT, cover=P_COVER):
    X = np.array(city["people"], float)
    W, X = X[:, 2], X[:, :2]
    P = np.array(city["peaks"], float)
    tree = cKDTree(X)
    around = np.array([W[n].sum() for n in tree.query_ball_point(P, 2.0)])
    # peaks with few people around them are the ones a real railway is likely to skip
    weight = np.clip(around / np.percentile(around, 40), 0.15, 1.0)
    gap = np.sort(np.hypot(*(P[:, None] - P[None]).transpose(2, 0, 1)), axis=1)[:, 1:4].mean(1)
    weight = weight * np.clip(1.6 * np.median(gap) / np.maximum(gap, 1e-6), 0.15, 1.0)
    core = Core(P, weight)
    E = core.prune(detour, cut, 420.0)
    net = Net(P, sorted(E), X, W)
    net.npeaks = len(P)
    net.grow(cover)
    for scale in SCALES:
        net.polish(cover, scale)
        net.grow(cover)
    return net


def export(net):
    used = sorted({u for l in net.links for u in l} | set(range(net.npeaks)))
    new = {u: i for i, u in enumerate(used)}
    nodes = [[min(30.0, max(-30.0, net.nodes[u][0])), min(30.0, max(-30.0, net.nodes[u][1]))] for u in used]
    links = [[new[a], new[b]] for a, b in net.links if a != b]
    return {"nodes": nodes, "links": links, "peaks": list(range(net.npeaks))}


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    json.dump(export(build(city)), open(sys.argv[2], "w"))
