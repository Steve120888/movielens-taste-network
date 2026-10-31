"""Supplementary analyses (run after sna_pipeline.py).

1. Era test: ReleaseYear ~ Community (8 major communities): one-way ANOVA, eta squared, Kruskal-Wallis;
   eta squared for first-listed genre as a benchmark
2. Figure 2: share of each of the ten largest genres in its most concentrated community
3. Figure 3: positive ratings vs betweenness (log-log) with case movies labelled
4. Case-movie robustness: betweenness and degree rank of case movies under each alternative rule
5. Package versions

Usage: python extra_analyses.py <ml-latest-small dir> <results dir> <figures dir>
"""
import sys, json
import numpy as np, pandas as pd, networkx as nx, scipy, sklearn
from scipy import stats, sparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
DATA, OUT = sys.argv[1], sys.argv[2]
FIG = sys.argv[3] if len(sys.argv) > 3 else OUT
os.makedirs(FIG, exist_ok=True)
nodes = pd.read_csv(f"{OUT}/gephi_nodes.csv")
res = {}

# 1. era test
m8 = nodes[(nodes.Community < 8) & nodes.ReleaseYear.notna()]
groups = [g.ReleaseYear.values for _, g in m8.groupby("Community")]
F, pF = stats.f_oneway(*groups)
H, pH = stats.kruskal(*groups)
grand = m8.ReleaseYear.mean()
ss_b = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
ss_t = ((m8.ReleaseYear - grand) ** 2).sum()
res["era_test"] = {"n": int(len(m8)), "F": round(F, 2), "p_F": float(pF), "eta_sq": round(ss_b / ss_t, 3),
                   "H": round(H, 2), "p_H": float(pH),
                   "median_year_by_comm": m8.groupby("Community").ReleaseYear.median().astype(int).to_dict(),
                   "IQR_by_comm": {int(c): [int(g.ReleaseYear.quantile(.25)), int(g.ReleaseYear.quantile(.75))]
                                   for c, g in m8.groupby("Community")}}
# genre comparison: how much variance in year is explained by primary-genre? (reference point)
m8 = m8.assign(g1=m8.Genres.fillna("").str.split("|").str[0])
gg = [g.ReleaseYear.values for _, g in m8.groupby("g1") if len(g) >= 5]
allg = np.concatenate(gg); gm = allg.mean()
res["era_test"]["eta_sq_first_listed_genre"] = round(sum(len(g) * (g.mean() - gm) ** 2 for g in gg) / ((allg - gm) ** 2).sum(), 3)

# 2. Figure 2
import matplotlib.ticker as mtick
sp = pd.read_csv(f"{OUT}/07_genre_spread_over_communities.csv").sort_values("movies", ascending=False).head(10)
sp = sp.sort_values("largest_comm_share")
fig, ax = plt.subplots(figsize=(8, 4.8), dpi=160)
ax.barh(sp.genre, [1] * len(sp), color="#e6e2da", height=.6)
ax.barh(sp.genre, sp.largest_comm_share, color="#2b6ca3", height=.6)
for yi, (v, n) in enumerate(zip(sp.largest_comm_share, sp.movies)):
    ax.text(v + .012, yi, f"{v:.0%}  (of {n} films)", va="center", fontsize=9, color="#1c2430")
ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_title(f"No genre is concentrated in one community: the most concentrated\ncommunity holds only "
             f"{sp.largest_comm_share.min():.0%}–{sp.largest_comm_share.max():.0%} of each of the ten largest genres",
             loc="left", fontsize=11)
ax.set_xlabel("Share of the genre’s films in its single most concentrated community (grey = 100%)")
for s_ in ["top", "right"]: ax.spines[s_].set_visible(False)
plt.tight_layout(); plt.savefig(f"{FIG}/fig2_genre_concentration.png", facecolor="white"); plt.close(fig)

# 3. Figure 3
nodes["btw_rank"] = nodes.Betweenness.rank(ascending=False).astype(int)
fig, ax = plt.subplots(figsize=(9, 6.2), dpi=160)
ax.scatter(nodes.PositiveRatingCount, nodes.Betweenness + 1e-5, s=10, c="#9aa3ad", alpha=.55, linewidths=0)
cases = {"Ferris Bueller's Day Off (1986)": "#2b6ca3", "Scarface (1983)": "#2b6ca3", "Wall Street (1987)": "#2b6ca3",
         "Grumpier Old Men (1995)": "#2b6ca3", "Shawshank Redemption, The (1994)": "#c2551c", "Matrix, The (1999)": "#c2551c"}
short = {"Ferris Bueller's Day Off (1986)": "Ferris Bueller's Day Off", "Scarface (1983)": "Scarface",
         "Wall Street (1987)": "Wall Street", "Grumpier Old Men (1995)": "Grumpier Old Men",
         "Shawshank Redemption, The (1994)": "The Shawshank Redemption", "Matrix, The (1999)": "The Matrix"}
for lab, col in cases.items():
    r = nodes[nodes.Label == lab].iloc[0]
    ax.scatter(r.PositiveRatingCount, r.Betweenness + 1e-5, s=46, c=col, zorder=3)
    off, ha = {"Wall Street (1987)": ((-4, -16), "left"), "Grumpier Old Men (1995)": ((6, 6), "left"),
               "Scarface (1983)": ((-8, 4), "right"), "Ferris Bueller's Day Off (1986)": ((8, 4), "left")}.get(lab, ((6, 4), "left"))
    ax.annotate(f"{short[lab]} (#{r.btw_rank})", (r.PositiveRatingCount, r.Betweenness + 1e-5),
                xytext=off, textcoords="offset points", fontsize=9.5, color="#1c2430", ha=ha)
rho = stats.spearmanr(nodes.PositiveRatingCount, nodes.Betweenness).correlation
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Positive ratings (number of users who rated the film ≥ 4.0), log scale")
ax.set_ylabel("Betweenness centrality (+1e-5), log scale")
ax.set_title(f"Popularity barely predicts bridging (Spearman ρ = {rho:.2f}, n = {len(nodes):,})", fontsize=12, loc="left")
ax.text(0.01, -0.16, "Blue = bridges discussed in text; orange = popular films with low betweenness. # = betweenness rank of 1,097.",
        transform=ax.transAxes, fontsize=8.5, color="#5b6370")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(f"{FIG}/fig3_popularity_vs_betweenness.png", facecolor="white")
res["spearman_pop_btw"] = round(rho, 3)

# 4. case-movie robustness
r = pd.read_csv(f"{DATA}/ratings.csv"); p = r[r.rating >= 4]
mids = np.sort(p.movieId.unique()); uids = np.sort(p.userId.unique())
B = sparse.csr_matrix((np.ones(len(p)), (p.movieId.map({m: i for i, m in enumerate(mids)}),
                                         p.userId.map({u: i for i, u in enumerate(uids)}))), shape=(len(mids), len(uids)))
C = (B @ B.T).tocoo(); d = np.asarray(B.sum(1)).ravel()
k = C.row < C.col; a, b, co = C.row[k], C.col[k], C.data[k]; j = co / (d[a] + d[b] - co)
mp = np.minimum(d[a], d[b])
rules = {"main (pos>=10, co>=3, J>0.2)": (10, 3, .2), "J>0.15": (10, 3, .15), "J>0.25": (10, 3, .25),
         "co>=5": (10, 5, .2), "pos>=20": (20, 3, .2)}
watch = ["Ferris Bueller's Day Off (1986)", "Scarface (1983)", "Monty Python and the Holy Grail (1975)",
         "Reservoir Dogs (1992)", "Memento (2000)", "Shawshank Redemption, The (1994)"]
title = dict(zip(nodes.Id, nodes.Label))
mv = pd.read_csv(f"{DATA}/movies.csv").set_index("movieId").title.to_dict()
pers = {}
for name, (P, CO, T) in rules.items():
    s = (mp >= P) & (co >= CO) & (j > T)
    G = nx.Graph()
    G.add_weighted_edges_from(((int(mids[x]), int(mids[y]), 1 / w) for x, y, w in zip(a[s], b[s], j[s])), weight="dist")
    bt = nx.betweenness_centrality(G, weight="dist", normalized=True)
    rk = pd.Series(bt).rank(ascending=False).astype(int)
    deg = pd.Series(dict(G.degree())).rank(ascending=False, method="min").astype(int)
    pers[name] = {"n": G.number_of_nodes(),
                  **{mv[i]: {"btw_rank": int(rk.get(i, -1)), "deg_rank": int(deg.get(i, -1))}
                     for i in [k2 for k2, v in mv.items() if v in watch]}}
res["bridge_persistence"] = pers
# 5. versions
res["versions"] = {"python": sys.version.split()[0], "networkx": nx.__version__, "pandas": pd.__version__,
                   "numpy": np.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__}
json.dump(res, open(f"{OUT}/10_extra_analyses.json", "w"), indent=1, ensure_ascii=False, default=str)
print(json.dumps(res, indent=1, ensure_ascii=False, default=str))
