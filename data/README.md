# Data

This project uses the **MovieLens ml-latest-small** dataset from GroupLens Research. The raw files are not committed; download them to reproduce the results.

1. Download `ml-latest-small.zip` from <https://grouplens.org/datasets/movielens/latest/>.
2. Unzip it here so that the files sit at `data/ml-latest-small/ratings.csv`, `data/ml-latest-small/movies.csv`, and so on.

The analysis was run on the release dated 2018-09-26 (610 users, 9,742 movies, 100,836 ratings). Because the "latest" datasets can change, check that your copy matches:

| File | MD5 |
|---|---|
| `ratings.csv` | `325a6f09399d1c45671f187505e1a100` |
| `movies.csv` | `ed94fab72b62442ef8150d9446e000d6` |

`sna_pipeline.py` records these checksums in `results/00_summary.json`.

## License and citation

The dataset is provided by GroupLens under its own terms (see the README inside the zip): it may not be used for commercial purposes without permission, and publications using it should cite:

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems* 5(4): 19:1–19:19. <https://doi.org/10.1145/2827872>
