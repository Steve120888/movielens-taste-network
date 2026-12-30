#!/usr/bin/env bash
# Reproduce every result and figure from the raw MovieLens files.
# Expects data/ml-latest-small/ (see data/README.md). Takes about 5–10 minutes.
set -euo pipefail
cd "$(dirname "$0")"

DATA=data/ml-latest-small
if [ ! -f "$DATA/ratings.csv" ]; then
  echo "Missing $DATA/ratings.csv — download the dataset first (see data/README.md)." >&2
  exit 1
fi

python src/sna_pipeline.py   "$DATA" results
python src/plot_network.py   results figures
python src/extra_analyses.py "$DATA" results figures
python src/genre_fit_and_rating_period.py "$DATA" results
python src/pure_bridge_robustness.py "$DATA" results
echo "Done: results/ and figures/ updated."
