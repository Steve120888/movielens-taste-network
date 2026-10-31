"""Figure 1: the core movie network.

Colour = Louvain community, node size = degree, black rings = top-4 betweenness,
labels = top-degree movie per major community, top bridges, and two popular non-bridges.

Usage: python plot_network.py <results dir with gephi_nodes/edges.csv> <figures dir>

Note: community names below are the author's labels for the communities produced
by sna_pipeline.py with seed 42; re-running with another seed renumbers them.
"""
import sys, re, os
import pandas as pd, networkx as nx, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RES = sys.argv[1]
FIG = sys.argv[2] if len(sys.argv) > 2 else RES
os.makedirs(FIG, exist_ok=True)
nodes = pd.read_csv(f"{RES}/gephi_nodes.csv")
edges = pd.read_csv(f"{RES}/gephi_edges.csv")
G = nx.Graph()
G.add_nodes_from(nodes.Id)
G.add_weighted_edges_from(edges[["Source", "Target", "Weight_Jaccard"]].itertuples(index=False))
lcc = max(nx.connected_components(G), key=len)
H = G.subgraph(lcc).copy()
nd = nodes.set_index("Id")

pos = nx.forceatlas2_layout(H, max_iter=600, scaling_ratio=2.0, gravity=1.0, weight="weight", seed=42)

COMM_NAMES = {0: "C0 Classics & art-house drama", 1: "C1 2010s blockbusters", 2: "C2 1980s family & teen",
              3: "C3 2000s stylized genre films", 4: "C4 Cult/cinephile classics", 5: "C5 1970s–90s action & sci-fi",
              6: "C6 1990s mainstream hits", 7: "C7 Indie & art films"}
PAL = ["#2a78b5", "#e0712c", "#3a9e5a", "#c4403b", "#8559b0", "#8c6248", "#d46aa8", "#6e8f1f"]
color = {n: PAL[nd.at[n, "Community"]] if nd.at[n, "Community"] < 8 else "#b5b5b5" for n in H}
deg = dict(H.degree())


def short(t):
    t = re.sub(r"\s*\(\d{4}\)\s*$", "", t)
    m = re.match(r"^(.*), (The|A|An)$", t)
    return f"{m.group(2)} {m.group(1)}" if m else t


hubs = []
for c in range(8):
    hubs += nodes[(nodes.Community == c) & nodes.Id.isin(lcc)].nlargest(1, "Degree").Id.tolist()
bridges = nodes[nodes.Id.isin(lcc)].nlargest(4, "Betweenness").Id.tolist()
contrast = [318, 2571]  # popular but low betweenness: The Shawshank Redemption, The Matrix

fig, ax = plt.subplots(figsize=(15, 13), dpi=150)
ew = np.array([d["weight"] for _, _, d in H.edges(data=True)])
nx.draw_networkx_edges(H, pos, ax=ax, width=0.15 + 1.2 * (ew - ew.min()) / (ew.max() - ew.min()),
                       edge_color="#9a9a9a", alpha=0.18)
order = sorted(H, key=lambda n: deg[n])
nx.draw_networkx_nodes(H, pos, nodelist=order, ax=ax, node_size=[4 + deg[n] * 1.6 for n in order],
                       node_color=[color[n] for n in order], linewidths=0.25, edgecolors="white")
for n in set(bridges):
    x, y = pos[n]
    ax.scatter([x], [y], s=4 + deg[n] * 1.6 + 120, facecolors="none", edgecolors="black", linewidths=1.8, zorder=5)


def lab(n, style):
    x, y = pos[n]
    kw = dict(fontsize=10.5, zorder=6, ha="center", va="bottom",
              bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    if style == "bridge": kw.update(fontweight="bold", fontsize=11.5)
    if style == "contrast": kw.update(style="italic")
    # manual offsets so neighbouring labels do not overlap (Rocky, Brazil, The Matrix, Shawshank)
    off = {1954: (-38, 4), 1199: (38, 4), 2571: (70, 6), 318: (-30, -30)}.get(n, (0, 9))
    ax.annotate(short(nd.at[n, "Label"]), (x, y), xytext=off, textcoords="offset points", **kw)


for n in hubs:
    if n not in bridges: lab(n, "hub")
for n in bridges: lab(n, "bridge")
for n in contrast:
    if n in H: lab(n, "contrast")

handles = [Line2D([], [], marker="o", ls="", color=PAL[c], markersize=10, label=COMM_NAMES[c]) for c in range(8)]
handles += [Line2D([], [], marker="o", ls="", color="#b5b5b5", markersize=10, label="Other small communities"),
            Line2D([], [], marker="o", ls="", mfc="none", mec="black", mew=1.8, markersize=13,
                   label="Black ring = top-4 betweenness (bridges)")]
ax.legend(handles=handles, loc="lower left", fontsize=10.5, frameon=True, framealpha=0.9)
ax.set_title(f"MovieLens movie co-occurrence network (positive count ≥10, co-occurrence ≥3, Jaccard >0.2; "
             f"largest component: {H.number_of_nodes():,} movies, {H.number_of_edges():,} edges)\n"
             "Color = Louvain community; size = degree; labels = top-degree movie per community and top-betweenness movies",
             fontsize=13)
ax.axis("off")
plt.tight_layout()
plt.savefig(f"{FIG}/fig1_network.png", dpi=150, bbox_inches="tight", facecolor="white")
print("saved fig1_network.png; bridges:", bridges)
