# Exemple de tableau — DONNÉES FICTIVES

`FICTIVE-results-example.csv` montre le format produit par `scripts/make_table.py`. Il a été
généré le 2026-12-10 avec le **faux** `llama-bench` des tests (`tests/fake_llama_bench.py`),
sous WSL2 Debian 13. **Aucun chiffre de ce fichier n'est une mesure** : la colonne
`data_origin` vaut `FICTIVE-TEST-DATA` sur chaque ligne. Il illustre les quatre statuts
(`valid_gpu`, `invalid_gpu`, `blocked`, `failed`).
