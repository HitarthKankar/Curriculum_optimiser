#!/usr/bin/env bash
# Download the public datasets into data/ next to this script. Skips anything already there.
# PhysioNet 2012 is only used by `quick_check.py physionet`; pass --physionet to fetch it too.
set -euo pipefail
cd "$(dirname "$0")"
DATA=data
get() { echo "fetching $1"; curl -fsSL --retry 3 -o "$2" "$1"; }
mkdir -p "$DATA"

# MNIST (Colored MNIST is built from it in reweigh.py); only the training files are used
mkdir -p "$DATA/MNIST/raw"
for f in train-images-idx3-ubyte train-labels-idx1-ubyte; do
  if [ ! -f "$DATA/MNIST/raw/$f" ]; then
    get "https://ossci-datasets.s3.amazonaws.com/mnist/$f.gz" "$DATA/MNIST/raw/$f.gz"
    gunzip -f "$DATA/MNIST/raw/$f.gz"
  fi
done

# MovieLens-1M
if [ ! -d "$DATA/ml-1m" ]; then
  get https://files.grouplens.org/datasets/movielens/ml-1m.zip "$DATA/ml-1m.zip"
  unzip -q "$DATA/ml-1m.zip" -d "$DATA" && rm "$DATA/ml-1m.zip"
fi

# Beijing multi-site air quality (UCI); the archive holds a second zip with the station CSVs
if [ ! -d "$DATA/beijing/PRSA_Data_20130301-20170228" ]; then
  mkdir -p "$DATA/beijing"
  tmp=$(mktemp -d)
  get https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip "$tmp/uci.zip"
  unzip -q "$tmp/uci.zip" -d "$tmp"
  unzip -q "$tmp/PRSA2017_Data_20130301-20170228.zip" -d "$DATA/beijing"
  rm -rf "$tmp"
fi

# PhysioNet Challenge 2012 (optional, open access)
if [ "${1:-}" = "--physionet" ]; then
  mkdir -p "$DATA/physionet2012"
  for p in a b c; do
    if [ ! -d "$DATA/physionet2012/set-$p" ]; then
      get "https://physionet.org/files/challenge-2012/1.0.0/set-$p.tar.gz" "$DATA/physionet2012/set-$p.tar.gz"
      tar xzf "$DATA/physionet2012/set-$p.tar.gz" -C "$DATA/physionet2012" && rm "$DATA/physionet2012/set-$p.tar.gz"
    fi
    [ -f "$DATA/physionet2012/Outcomes-$p.txt" ] ||
      get "https://physionet.org/files/challenge-2012/1.0.0/Outcomes-$p.txt" "$DATA/physionet2012/Outcomes-$p.txt"
  done
fi
echo "Data ready in $(pwd)/$DATA"
