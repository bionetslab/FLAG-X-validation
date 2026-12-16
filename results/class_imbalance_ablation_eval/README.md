# Class imbalance ablation eval

To decompress all files in ``results/class_imbalance_ablation_eval``, run from the repo root:

```bash
find results/class_imbalance_ablation_eval -name '*.csv.gz' -exec gunzip -k -f {} +
```

pandas also reads the compressed files directly (`pd.read_csv('….csv.gz')`).

To recompress run (overwrites the `.gz` files):

```bash
find results/class_imbalance_ablation_eval -name '*.csv' -exec gzip -k -f -n {} +
```
