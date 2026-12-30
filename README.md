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

**Communities follow era and audience culture, not genre.** Louvain finds 16 communities (modularity 0.56). Every major community mixes many genres (entropy 3.3–3.7 bits). For each of the ten largest genres, the community holding most of its films holds only 21–30% of them. Community membership explains **45%** of the variance in release year; indicators for all of a film's genres together explain **17%** (adjusted R² 0.16), and the first-listed genre alone 4.5%.

![Genre concentration](figures/fig2_genre_concentration.png)

**Hubs and bridges are different roles, and bridging is not popularity.**

| Role | Example | Degree rank | Betweenness rank |
|---|---|---|---|
| Pure hub | Memento | 7 | 472 |
| Hub and bridge | Ferris Bueller's Day Off | 4 | 1 |
| Hub and bridge | Scarface (top 3% in degree) | 31 | 2 |
| Pure bridge | Wall Street (12 ties) | 488 | 17 |
| Popular, not a bridge | The Shawshank Redemption (most-liked film) | 102 | 237 |

Roles were assigned by inspecting the two ranks, not by a fixed cutoff. Betweenness correlates with popularity at only Spearman ρ = 0.25.

![Popularity vs betweenness](figures/fig3_popularity_vs_betweenness.png)

**Caveat: rating period.** Communities may partly reflect *when* films were rated, not only what viewers like. 74% of the positive ratings in C6 (1990s mainstream hits) were made by 2005, against 38% in C4 (cinephile classics), although both hold films from the 1990s; release year and rating year correlate at r = 0.53. Rebuilding the network within fixed time windows is the natural next check. See `results/11_genre_fit_and_rating_period.json`.

**Robustness.** Everything was re-run under four alternative rules.

- **Stable:** degree rankings (ρ 0.86–0.99). Ferris Bueller's Day Off stays in the top 7 for betweenness and Scarface in the top 17 under every rule, and The Shawshank Redemption never enters the top 100.
- **Sensitive:** the bridge list as a whole (4–15 of the top 20 in common with the main rule), and pure bridges most of all. Wall Street ranges from 3rd to 86th in betweenness and drops out of the network under two of the four rules. Exact degree ranks can also move: at Jaccard > 0.15, Memento falls from 7th to 72nd.

Claims about individual bridge films should therefore be read with caution; the overall pattern, that bridging is only weakly tied to popularity, is the main result. See `results/12_pure_bridge_robustness.json`.

## Repository layout

```
src/
  sna_pipeline.py     # projection, pruning, communities, centrality, robustness
  plot_network.py     # Figure 1
  extra_analyses.py   # era test, Figures 2–3, case-film robustness
  genre_fit_and_rating_period.py  # genre vs community fit, rating-period check
  pure_bridge_robustness.py       # pure bridges under each alternative rule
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
