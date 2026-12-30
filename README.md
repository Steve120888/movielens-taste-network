# Taste Communities Beyond Genres

**Hubs and bridges in a MovieLens movie co-occurrence network.** A social network analysis of which films audiences like together, and whether those groupings follow official genres.

![Movie co-occurrence network](figures/fig1_network.png)

## Question

Streaming platforms group and recommend films by genre. Do audiences actually combine films that way?

- **RQ1 (network level):** Do Louvain communities in a movie co-liking network cut across official genres?
- **RQ2 (node level):** What roles do high-degree *hubs* and high-betweenness *bridges* play across those communities?

## Approach

1. **Data:** MovieLens ml-latest-small (610 users, 100,836 ratings). Ratings ≥ 4.0 count as "liked" (48,580 ratings).
2. **Projection:** user–movie bipartite network → undirected movie–movie network. Two films are tied when users liked both. Edge weight = Jaccard similarity of their fan sets.
3. **Pruning:** keep films liked by ≥ 10 users, and ties with ≥ 3 shared fans and Jaccard > 0.2. The threshold was chosen from the data: at Jaccard > 0.03 the graph is nearly complete (density 0.445). Without the node filter, a few very active users dominate the communities.
4. **Analysis:** Louvain communities with seed-stability checks (ARI/AMI); genre entropy per community; degree, betweenness (distance = 1/Jaccard) and participation coefficient; Spearman correlations with popularity. Everything is re-run under four alternative thresholds.

Final network: **1,097 films, 9,432 ties, density 0.016**; largest component 1,073 films.

## Findings

**Communities follow era and audience culture, not genre.** Louvain finds 16 communities (modularity 0.56). Every major community mixes many genres (entropy 3.3–3.7 bits). For each of the ten largest genres, the community holding most of its films holds only 21–30% of them. Community membership explains **45%** of the variance in release year; a film's first-listed genre explains **4.5%**.

![Genre concentration](figures/fig2_genre_concentration.png)

**Hubs and bridges are different roles, and bridging is not popularity.**

| Role | Example | Degree rank | Betweenness rank |
|---|---|---|---|
| Pure hub | Memento | 7 | 472 |
| Hub and bridge | Ferris Bueller's Day Off | 4 | 1 |
| Pure bridge | Scarface | 31 | 2 |
| Popular, not a bridge | The Shawshank Redemption (most-liked film) | 102 | 237 |

Betweenness correlates with popularity at only Spearman ρ = 0.25.

![Popularity vs betweenness](figures/fig3_popularity_vs_betweenness.png)

**Robustness.** Degree rankings are stable across thresholds (ρ 0.86–0.99). The top-20 betweenness list is more sensitive (4–15 of 20 films in common with the main rule). Two case films hold under every rule: Ferris Bueller's Day Off stays in the top 7 bridges, and The Shawshank Redemption never enters the top 100. The other two depend partly on the threshold: at Jaccard > 0.15, Scarface rises from 31st to 3rd in degree, so it is no longer a pure bridge, and Memento falls from 7th to 72nd, so it is no longer a top hub.

## Repository layout

```
src/
  sna_pipeline.py     # projection, pruning, communities, centrality, robustness
  plot_network.py     # Figure 1
  extra_analyses.py   # era test, Figures 2–3, case-film robustness
results/              # CSV/JSON outputs, incl. Gephi node and edge lists
figures/              # PNG figures
data/README.md        # how to download the dataset (raw files not committed)
run_all.sh            # reproduces results/ and figures/
```

## Reproduce

```bash
pip install -r requirements.txt
# download and unzip the dataset into data/ml-latest-small/ (see data/README.md)
./run_all.sh
```

All random steps use fixed seeds. The full run takes a few minutes on a laptop.

## Notes

- Built as the final project for a graduate Social Network Analysis course (National Central University, Department of Information Management, Fall 2026).
- Community names (e.g. "Cult/cinephile classics") are the author's labels, based on each community's highest-degree films.
- Analysis code was developed with AI assistance (Claude). Research questions, design decisions and interpretation are the author's.
- Dataset: Harper, F. M., & Konstan, J. A. (2015). The MovieLens datasets: History and context. *ACM TiiS*, 5(4), 19. Used under the GroupLens terms (non-commercial).

**Author:** 黃政軒 (Steve Huang) · [GitHub](https://github.com/Steve120888)
