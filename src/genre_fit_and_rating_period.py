"""Two follow-up checks on the main network (no re-clustering; uses results/gephi_nodes.csv).

1. Genre fit: how much of release-year variance is explained by the 8 largest
   communities versus by indicators for all genres (adjusted R^2).
2. Rating period: when were the positive ratings of each community's films made?
   Tests whether communities could partly reflect rating time rather than taste.

Usage: python src/genre_fit_and_rating_period.py <ml-latest-small dir> <results dir>
"""
import sys, json
import numpy as np, pandas as pd

DATA, OUT = sys.argv[1], sys.argv[2]
nodes = pd.read_csv(f"{OUT}/gephi_nodes.csv", encoding="utf-8-sig")
ratings = pd.read_csv(f"{DATA}/ratings.csv")
ratings["rating_year"] = pd.to_datetime(ratings.timestamp, unit="s").dt.year
res = {}

# 1. genre fit (films in the 8 largest communities with a release year)
m8 = nodes[(nodes.Community < 8) & nodes.ReleaseYear.notna()]
genres = sorted({g for s in nodes.Genres for g in str(s).split("|") if g and g != "(no genres listed)"})
X_genre = np.array([[g in str(s).split("|") for g in genres] for s in m8.Genres], float)
X_comm = pd.get_dummies(m8.Community).values.astype(float)
y = m8.ReleaseYear.values.astype(float)

def fit(X):
    A = np.c_[np.ones(len(X)), X]
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    resid = y - A @ b
    k = np.linalg.matrix_rank(A) - 1
    r2 = 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"R2": round(float(r2), 3), "adj_R2": round(float(1 - (1 - r2) * (len(y) - 1) / (len(y) - k - 1)), 3), "n_predictors": int(k)}

res["genre_fit"] = {"n_films": int(len(y)), "n_genres": len(genres), "log2_n_genres": round(float(np.log2(len(genres))), 2),
                    "release_year ~ all genre indicators": fit(X_genre),
                    "release_year ~ community": fit(X_comm),
                    "release_year ~ genres + community": fit(np.c_[X_genre, X_comm[:, 1:]])}

# 2. rating period
pos = ratings[ratings.rating >= 4.0].merge(nodes[["Id", "Community", "ReleaseYear"]], left_on="movieId", right_on="Id")
pos = pos[pos.Community < 8]
rows = []
for c, g in pos.groupby("Community"):
    rows.append({"community": int(c), "positive_ratings": int(len(g)),
                 "median_rating_year": float(g.rating_year.median()),
                 "share_rated_by_2005": round(float((g.rating_year <= 2005).mean()), 2),
                 "share_rated_2015_or_later": round(float((g.rating_year >= 2015).mean()), 2)})
res["rating_period_by_community"] = rows
films = pos.groupby("Id").agg(rating_year=("rating_year", "median"), release=("ReleaseYear", "first"))
res["corr_release_year_vs_median_rating_year"] = round(float(films.corr().iloc[0, 1]), 3)
res["rating_year_range"] = [int(ratings.rating_year.min()), int(ratings.rating_year.max())]
json.dump(res, open(f"{OUT}/11_genre_fit_and_rating_period.json", "w"), indent=1)
print(json.dumps(res, indent=1)[:1500])
