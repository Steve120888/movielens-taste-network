"""
Movie co-occurrence network from MovieLens ml-latest-small.

Pipeline:
 1. Load data, extract ReleaseYear, count positive ratings per movie
 2. Positive ratings (rating >= 4.0) -> user-movie bipartite network -> movie-movie projection
 3. Edge weights: Jaccard similarity (main) and raw co-occurrence count
 4. Node filter: >= 10 positive ratings; edge filter: co-occurrence >= 3 and Jaccard > 0.2
    (a looser Jaccard > 0.03 is kept in the size table for comparison)
    Robustness: Jaccard > 0.15 / 0.25, co-occurrence >= 5, node filter >= 20
 5. Louvain communities (fixed seed) and seed stability (ARI / AMI)
 6. Degree, weighted degree, betweenness (distance = 1 / Jaccard), participation coefficient
 7. Genre composition and genre entropy per community
 8. Case movies: 1-2 top-degree movies per major community, 2-3 top-betweenness overall
 9. Export Gephi node and edge lists

Usage: python sna_pipeline.py <ml-latest-small dir> <output dir>
"""
import sys, os, re, hashlib, itertools, json
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score

DATA = sys.argv[1] if len(sys.argv) > 1 else "ml-latest-small"
OUT = sys.argv[2] if len(sys.argv) > 2 else "output"
os.makedirs(OUT, exist_ok=True)

POS_TH = 4.0
MIN_CO = 3
TAU_MAIN = 0.2
TAUS_SIZE = [0.01, 0.03, 0.05, 0.1, 0.15, 0.2, 0.25]
TAUS_ROBUST = {0.15, 0.25}
MIN_POS = 10   # node filter: movies with >= 10 positive ratings (limits heavy-user bias)
SEED = 42
RESOLUTION = 1.0
N_SEEDS = 20

# ---------- 1. Load data ----------
movies = pd.read_csv(os.path.join(DATA, "movies.csv"))
ratings = pd.read_csv(os.path.join(DATA, "ratings.csv"))

checksums = {f: hashlib.md5(open(os.path.join(DATA, f), "rb").read()).hexdigest()
             for f in ["movies.csv", "ratings.csv"]}

def year_of(t):
    m = re.search(r"\((\d{4})\)\s*$", str(t).strip())
    return int(m.group(1)) if m else np.nan
movies["ReleaseYear"] = movies["title"].map(year_of)
movies["Genres"] = movies["genres"].replace("(no genres listed)", "")

pos = ratings[ratings.rating >= POS_TH]
pos_cnt = pos.groupby("movieId").size().rename("PositiveRatingCount")
movies = movies.merge(pos_cnt, left_on="movieId", right_index=True, how="left")
movies["PositiveRatingCount"] = movies["PositiveRatingCount"].fillna(0).astype(int)

summary = {
    "users": int(ratings.userId.nunique()),
    "movies_in_catalog": int(len(movies)),
    "ratings": int(len(ratings)),
    "positive_ratings": int(len(pos)),
    "users_with_positive": int(pos.userId.nunique()),
    "movies_with_positive": int(pos.movieId.nunique()),
    "year_missing": int(movies.ReleaseYear.isna().sum()),
    "checksums_md5": checksums,
}

# ---------- 2-3. Projection ----------
mids = np.sort(pos.movieId.unique())
uids = np.sort(pos.userId.unique())
mi = {m: i for i, m in enumerate(mids)}
ui = {u: i for i, u in enumerate(uids)}
B = sparse.csr_matrix((np.ones(len(pos)), (pos.movieId.map(mi), pos.userId.map(ui))),
                      shape=(len(mids), len(uids)))
C = (B @ B.T).tocoo()  # number of shared fans
deg_u = np.asarray(B.sum(axis=1)).ravel()  # fans per movie, |U_i|
mask = C.row < C.col
r, c, co = C.row[mask], C.col[mask], C.data[mask].astype(int)
jac = co / (deg_u[r] + deg_u[c] - co)
edges_full = pd.DataFrame({"i": r, "j": c, "co": co, "jac": jac})

def net_stats(n_nodes_universe, e, label):
    G = nx.Graph()
    G.add_edges_from(zip(e.i, e.j))
    n = G.number_of_nodes()
    m = G.number_of_edges()
    lcc = max(nx.connected_components(G), key=len) if n else set()
    return {"rule": label, "nodes_non_isolated": n,
            "isolated_vs_full_universe": n_nodes_universe - n,
            "edges": m,
            "density": round(2 * m / (n * (n - 1)), 5) if n > 1 else 0,
            "components": nx.number_connected_components(G) if n else 0,
            "LCC_nodes": len(lcc),
            "LCC_share": round(len(lcc) / n, 4) if n else 0,
            "avg_degree": round(2 * m / n, 2) if n else 0}

edges_full["minpos"] = np.minimum(deg_u[edges_full.i], deg_u[edges_full.j])
N_UNI = len(mids)
rows = [net_stats(N_UNI, edges_full, "[no node filter] full projection (co>=1)")]
for t in [0.03, 0.2]:
    rows.append(net_stats(N_UNI, edges_full[(edges_full.co >= MIN_CO) & (edges_full.jac > t)],
                          f"[no node filter] co>=3 & Jaccard>{t}"))
def node_filter(mp):
    return edges_full[edges_full.minpos >= mp]
E10 = node_filter(MIN_POS); N10 = int((deg_u >= MIN_POS).sum())
rules = {f"[pos>={MIN_POS}] full projection": E10,
         f"[pos>={MIN_POS}] co>=3 only": E10[E10.co >= MIN_CO]}
for t in TAUS_SIZE:
    rules[f"[pos>={MIN_POS}] co>=3 & Jaccard>{t}"] = E10[(E10.co >= MIN_CO) & (E10.jac > t)]
rules[f"[pos>={MIN_POS}] co>=5 & Jaccard>0.2"] = E10[(E10.co >= 5) & (E10.jac > 0.2)]
E20 = node_filter(20)
rules["[pos>=20] co>=3 & Jaccard>0.2"] = E20[(E20.co >= MIN_CO) & (E20.jac > 0.2)]
for k, e in rules.items():
    rows.append(net_stats(int((deg_u >= 20).sum()) if "pos>=20]" in k else N10, e, k))
robust = pd.DataFrame(rows)
robust.to_csv(os.path.join(OUT, "01_network_size_by_rule.csv"), index=False, encoding="utf-8-sig")

# ---------- Core network ----------
def build(e):
    G = nx.Graph()
    for a, b, k, w in zip(e.i, e.j, e.co, e.jac):
        G.add_edge(int(mids[a]), int(mids[b]), weight=float(w), co=int(k), dist=1.0 / float(w))
    return G

MAIN_RULE = f"[pos>={MIN_POS}] co>=3 & Jaccard>{TAU_MAIN}"
G = build(rules[MAIN_RULE])
lcc_nodes = max(nx.connected_components(G), key=len)
Gl = G.subgraph(lcc_nodes).copy()

title = movies.set_index("movieId")["title"].to_dict()
genres = movies.set_index("movieId")["Genres"].to_dict()
year = movies.set_index("movieId")["ReleaseYear"].to_dict()
popc = movies.set_index("movieId")["PositiveRatingCount"].to_dict()

# ---------- 5. Louvain ----------
def louvain(Gx, seed):
    comms = nx.community.louvain_communities(Gx, weight="weight", resolution=RESOLUTION, seed=seed)
    comms = sorted(comms, key=len, reverse=True)
    return {n: ci for ci, cset in enumerate(comms) for n in cset}, comms

part, comms = louvain(G, SEED)
Q = nx.community.modularity(G, comms, weight="weight")
nodes_sorted = sorted(G.nodes())
base = [part[n] for n in nodes_sorted]
stab = []
for s in range(N_SEEDS):
    p2, c2 = louvain(G, 1000 + s)
    lab = [p2[n] for n in nodes_sorted]
    stab.append({"seed": 1000 + s, "n_comms": len(c2),
                 "modularity": round(nx.community.modularity(G, c2, weight="weight"), 4),
                 "ARI_vs_main": round(adjusted_rand_score(base, lab), 4),
                 "AMI_vs_main": round(adjusted_mutual_info_score(base, lab), 4)})
stab = pd.DataFrame(stab)
stab.to_csv(os.path.join(OUT, "05_louvain_stability.csv"), index=False)

# ---------- 6. Centrality ----------
deg = dict(G.degree())
strength = dict(G.degree(weight="weight"))
btw = nx.betweenness_centrality(G, weight="dist", normalized=True)
btw_unw = nx.betweenness_centrality(G, normalized=True)

# participation coefficient: spread of a node's neighbours across communities
def participation(n):
    k = deg[n]
    if k == 0: return 0.0
    cnt = Counter(part[v] for v in G.neighbors(n))
    return 1 - sum((x / k) ** 2 for x in cnt.values())
pc = {n: participation(n) for n in G.nodes()}
n_comm_touch = {n: len(set(part[v] for v in G.neighbors(n)) | {part[n]}) for n in G.nodes()}

nodes = pd.DataFrame({
    "Id": nodes_sorted,
    "Label": [title[n] for n in nodes_sorted],
    "ReleaseYear": [year[n] for n in nodes_sorted],
    "Genres": [genres[n] for n in nodes_sorted],
    "PositiveRatingCount": [popc[n] for n in nodes_sorted],
    "Community": [part[n] for n in nodes_sorted],
    "Degree": [deg[n] for n in nodes_sorted],
    "WeightedDegree": [round(strength[n], 4) for n in nodes_sorted],
    "Betweenness": [btw[n] for n in nodes_sorted],
    "Betweenness_unweighted": [btw_unw[n] for n in nodes_sorted],
    "ParticipationCoef": [round(pc[n], 4) for n in nodes_sorted],
    "CommunitiesTouched": [n_comm_touch[n] for n in nodes_sorted],
    "InLCC": [n in lcc_nodes for n in nodes_sorted],
})
nodes["ReleaseYear"] = nodes["ReleaseYear"].astype("Int64")
nodes.to_csv(os.path.join(OUT, "gephi_nodes.csv"), index=False, encoding="utf-8-sig")
edges = pd.DataFrame([(u, v, d["weight"], d["co"]) for u, v, d in G.edges(data=True)],
                     columns=["Source", "Target", "Weight_Jaccard", "Weight_Cooccurrence"])
edges["Type"] = "Undirected"
edges["Weight"] = edges["Weight_Jaccard"]
edges.to_csv(os.path.join(OUT, "gephi_edges.csv"), index=False)

# popularity confound: Spearman correlations
corr = nodes[["Degree", "WeightedDegree", "Betweenness", "PositiveRatingCount", "ParticipationCoef"]] \
    .corr(method="spearman").round(3)
corr.to_csv(os.path.join(OUT, "06_centrality_spearman.csv"))

# betweenness residual after controlling for degree ("pure bridges")
x = np.log1p(nodes.Degree); y = np.log1p(nodes.Betweenness * 1e6)
b1, b0 = np.polyfit(x, y, 1)
nodes["Btw_resid"] = y - (b0 + b1 * x)

# ---------- 7. Genre composition of communities ----------
all_g = sorted({g for s in movies.Genres for g in str(s).split("|") if g})
def genre_dist(ids):
    cnt = Counter(g for n in ids for g in str(genres[n]).split("|") if g)
    tot = sum(cnt.values())
    return {g: cnt.get(g, 0) / tot for g in all_g} if tot else {}
def entropy(d):
    p = np.array([v for v in d.values() if v > 0]); return float(-(p * np.log2(p)).sum())
global_d = genre_dist(G.nodes())
crow = []
gmat = {}
for ci, cs in enumerate(comms):
    d = genre_dist(cs); gmat[ci] = d
    lift = {g: d[g] / global_d[g] for g in all_g if global_d.get(g, 0) > 0 and d[g] > 0}
    top = sorted(d.items(), key=lambda kv: -kv[1])[:4]
    toplift = sorted([(g, l) for g, l in lift.items() if d[g] >= 0.03], key=lambda kv: -kv[1])[:3]
    yrs = [year[n] for n in cs if not pd.isna(year[n])]
    pops = [popc[n] for n in cs]
    hub = sorted(cs, key=lambda n: -deg[n])[:5]
    crow.append({"Community": ci, "size": len(cs),
                 "share": round(len(cs) / G.number_of_nodes(), 3),
                 "median_year": int(np.median(yrs)) if yrs else None,
                 "median_pos_count": int(np.median(pops)),
                 "genre_entropy": round(entropy(d), 3),
                 "top_genres(share)": ", ".join(f"{g} {v:.0%}" for g, v in top),
                 "over_represented(lift)": ", ".join(f"{g} ×{l:.1f}" for g, l in toplift),
                 "top5_degree_movies": " | ".join(title[n] for n in hub)})
comm_df = pd.DataFrame(crow)
comm_df.to_csv(os.path.join(OUT, "07_community_profile.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(gmat).T.round(3).to_csv(os.path.join(OUT, "07_community_genre_matrix.csv"))

# how each genre is spread across communities
spread = []
for g in all_g:
    ids = [n for n in G.nodes() if g in str(genres[n]).split("|")]
    if len(ids) < 20: continue
    cnt = Counter(part[n] for n in ids)
    p = np.array(list(cnt.values())) / len(ids)
    spread.append({"genre": g, "movies": len(ids),
                   "largest_comm_share": round(p.max(), 3),
                   "n_comms_with>=10%": int((p >= 0.10).sum()),
                   "entropy_over_comms": round(float(-(p * np.log2(p)).sum()), 3)})
pd.DataFrame(spread).sort_values("largest_comm_share") \
  .to_csv(os.path.join(OUT, "07_genre_spread_over_communities.csv"), index=False)

# ---------- 8. Case movies ----------
major = [ci for ci, cs in enumerate(comms) if len(cs) >= 0.05 * G.number_of_nodes()]
case = []
for ci in major:
    sub = nodes[nodes.Community == ci].sort_values("Degree", ascending=False).head(2)
    for _, rr in sub.iterrows():
        case.append({"role": "hub (top degree in community)", **rr.to_dict()})
for _, rr in nodes.sort_values("Betweenness", ascending=False).head(3).iterrows():
    case.append({"role": "bridge (top betweenness overall)", **rr.to_dict()})
# supplementary: high betweenness after controlling for degree
for _, rr in nodes[nodes.Degree >= 5].sort_values("Btw_resid", ascending=False).head(3).iterrows():
    case.append({"role": "supplementary: high betweenness given degree", **rr.to_dict()})
case_df = pd.DataFrame(case)
keep = ["role", "Id", "Label", "Genres", "ReleaseYear", "PositiveRatingCount", "Community",
        "Degree", "Betweenness", "ParticipationCoef", "CommunitiesTouched"]
case_df[keep].to_csv(os.path.join(OUT, "08_case_movies.csv"), index=False, encoding="utf-8-sig")

# which communities each bridge connects to
bridge_detail = []
for _, rr in case_df[case_df.role.str.contains("bridge|betweenness")].iterrows():
    n = rr.Id
    cnt = Counter(part[v] for v in G.neighbors(n))
    bridge_detail.append({"Label": rr.Label, "home_comm": part[n],
                          "neighbor_comms": ", ".join(f"C{k}:{v}" for k, v in cnt.most_common())})
pd.DataFrame(bridge_detail).to_csv(os.path.join(OUT, "08_bridge_neighbor_communities.csv"),
                                   index=False, encoding="utf-8-sig")

# top-20 tables
nodes.sort_values("Degree", ascending=False).head(20)[keep[1:]] \
     .to_csv(os.path.join(OUT, "06_top20_degree.csv"), index=False, encoding="utf-8-sig")
nodes.sort_values("Betweenness", ascending=False).head(20)[keep[1:]] \
     .to_csv(os.path.join(OUT, "06_top20_betweenness.csv"), index=False, encoding="utf-8-sig")

# ---------- Robustness: rankings and communities under alternative rules ----------
from scipy.stats import spearmanr
rob2 = []
robust_rules = [f"[pos>={MIN_POS}] co>=3 & Jaccard>{t}" for t in sorted(TAUS_ROBUST)] + [f"[pos>={MIN_POS}] co>=5 & Jaccard>0.2", "[pos>=20] co>=3 & Jaccard>0.2"]
for k in robust_rules:
    e = rules[k]
    Gx = build(e)
    common = sorted(set(Gx.nodes()) & set(G.nodes()))
    dx = dict(Gx.degree())
    rho_d = spearmanr([deg[n] for n in common], [dx[n] for n in common]).correlation
    top_main = set(nodes.sort_values("Degree", ascending=False).head(20).Id)
    top_x = set(sorted(Gx.nodes(), key=lambda n: -dx[n])[:20])
    px, cx = louvain(Gx, SEED)
    ari = adjusted_rand_score([part[n] for n in common], [px[n] for n in common])
    row = {"rule": k, "common_nodes": len(common), "Spearman_degree_vs_main": round(rho_d, 3),
           "Top20_degree_overlap": len(top_main & top_x), "n_comms": len(cx),
           "modularity": round(nx.community.modularity(Gx, cx, weight="weight"), 4),
           "ARI_vs_main(common nodes)": round(ari, 3)}
    if Gx.number_of_edges() < 400000:  # betweenness is slow on dense graphs
        bx = nx.betweenness_centrality(Gx, weight="dist", normalized=True)
        row["Spearman_btw_vs_main"] = round(spearmanr([btw[n] for n in common], [bx[n] for n in common]).correlation, 3)
        top_b = set(nodes.sort_values("Betweenness", ascending=False).head(20).Id)
        row["Top20_btw_overlap"] = len(top_b & set(sorted(Gx.nodes(), key=lambda n: -bx[n])[:20]))
    rob2.append(row)
pd.DataFrame(rob2).to_csv(os.path.join(OUT, "09_robustness_rankings.csv"), index=False, encoding="utf-8-sig")

summary.update({
    "core_rule": MAIN_RULE, "movies_passing_node_filter": N10,
    "core_nodes": G.number_of_nodes(), "core_edges": G.number_of_edges(),
    "core_density": round(nx.density(G), 5),
    "core_components": nx.number_connected_components(G),
    "core_LCC_nodes": Gl.number_of_nodes(),
    "avg_clustering_weighted": round(nx.average_clustering(G, weight="weight"), 4),
    "avg_clustering": round(nx.average_clustering(G), 4),
    "LCC_avg_shortest_path_hops": round(nx.average_shortest_path_length(Gl), 3),
    "LCC_diameter_hops": nx.diameter(Gl),
    "louvain_seed": SEED, "louvain_resolution": RESOLUTION,
    "n_communities": len(comms), "modularity": round(Q, 4),
    "community_sizes": [len(c) for c in comms],
    "stability_ARI_mean": round(stab.ARI_vs_main.mean(), 3),
    "stability_AMI_mean": round(stab.AMI_vs_main.mean(), 3),
    "assortativity_degree": round(nx.degree_assortativity_coefficient(G), 3),
})
json.dump(summary, open(os.path.join(OUT, "00_summary.json"), "w"), ensure_ascii=False, indent=2, default=int)
print(json.dumps(summary, ensure_ascii=False, indent=1, default=int))
