#!/bin/bash
# Rebuild runs/<ds>/corpus.json for every run dir whose index is missing (datasets must be under /data).
# Prints an alignment check: items.npy rows must equal the number of items the loader produces.
cd "$(dirname "$0")/.." || exit 1
for cfg in configs/stanford_cars.yaml configs/fgvc_aircraft.yaml configs/inat2021_birds.yaml configs/sop.yaml configs/imagenetv2.yaml configs/cifar100.yaml configs/grocery.yaml configs/places365.yaml; do
  ds=$(python - "$cfg" <<'PY'
import sys, yaml; c=yaml.safe_load(open(sys.argv[1])); print(c["dataset"].get("name") or sys.argv[1].split("/")[-1][:-5])
PY
)
  [ -d runs/$ds ] || { echo "skip $ds (no run dir)"; continue; }
  if [ -f runs/$ds/corpus.json ]; then echo "$ds: corpus.json present"; continue; fi
  echo "== $ds: rebuilding corpus.json from $cfg"
  python scripts/01_embed.py --config $cfg --corpus_only || echo "!! $ds failed (dataset missing under /data?)"
done
