"""Pure-bridge robustness: do Wall Street and Grumpier Old Men keep low degree and
high betweenness under each alternative network rule?

Networks are built as in section 4 of extra_analyses.py; Louvain (seed 42) is re-run
for each rule to compute participation coefficients.

Usage: python src/pure_bridge_robustness.py <ml-latest-small dir> <results dir>
"""
import sys, json
from collections import Counter
import numpy as np, pandas as pd, networkx as nx
from scipy import sparse

DATA, OUT = sys.argv[1], sys.argv[2]
r = pd.read_csv(f"{DATA}/ratings.csv"); p = r[r.rating >= 4]
mids = np.sort(p.movieId.unique()); uids = np.sort(p.userId.unique())
B = sparse.csr_matrix((np.ones(len(p)), (p.movieId.map({m: i for i, m in enumerate(mids)}),
                                         p.userId.map({u: i for i, u in enumerate(uids)}))), shape=(len(mids), len(uids)))
C = (B @ B.T).tocoo(); d = np.asarray(B.sum(1)).ravel()
k = C.row < C.col; a, b, co = C.row[k], C.col[k], C.data[k]; j = co / (d[a] + d[b] - co)
mp = np.minimum(d[a], d[b])
rules = {"main (pos>=10, co>=3, J>0.2)": (10, 3, .2), "J>0.15": (10, 3, .15), "J>0.25": (10, 3, .25),
         "co>=5": (10, 5, .2), "pos>=20": (20, 3, .2)}
watch = {4007: "Wall Street", 3: "Grumpier Old Men", 2918: "Ferris Bueller's Day Off", 4262: "Scarface", 4226: "Memento"}
out = {}
for name, (P, CO, T) in rules.items():
    s = (mp >= P) & (co >= CO) & (j > T)
    G = nx.Graph()
    for x, y, w in zip(a[s], b[s], j[s]):
        G.add_edge(int(mids[x]), int(mids[y]), weight=float(w), dist=1 / float(w))
    bt = pd.Series(nx.betweenness_centrality(G, weight="dist", normalized=True))
    brk = bt.rank(ascending=False).astype(int)
    deg = pd.Series(dict(G.degree()))
    drk = deg.rank(ascending=False, method="min").astype(int)
    comms = sorted(nx.community.louvain_communities(G, weight="weight", resolution=1.0, seed=42), key=len, reverse=True)
    part = {n: ci for ci, c in enumerate(comms) for n in c}
    res = {"n_nodes": G.number_of_nodes()}
    for mid, lab in watch.items():
        if mid not in G:
            res[lab] = "not in network"; continue
        cnt = Counter(part[v] for v in G.neighbors(mid))
        kk = deg[mid]
        res[lab] = {"degree": int(kk), "deg_rank": int(drk[mid]), "btw_rank": int(brk[mid]),
                    "pc": round(1 - sum((c / kk) ** 2 for c in cnt.values()), 3),
                    "communities_touched": len(set(cnt) | {part[mid]})}
    out[name] = res
    print(name, json.dumps(res, ensure_ascii=False), flush=True)
json.dump(out, open(f"{OUT}/12_pure_bridge_robustness.json", "w"), indent=1, ensure_ascii=False)
