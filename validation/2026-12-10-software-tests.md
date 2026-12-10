# Tests réellement exécutés — 2026-12-10

**Aucun de ces tests n'est une mesure sur les trois GPU de l'étude.** Aucune de ces cartes
n'était disponible. Aucun essai Vulkan réel n'a été exécuté.

## Matériel et environnements utilisés

| Environnement | Détail |
|---|---|
| Windows | Windows 11 Home 10.0.26300, Python 3.14.5 |
| Linux (WSL2) | Debian GNU/Linux 13 (trixie), noyau 6.6.114.1-microsoft-standard-WSL2, Python 3.13.5 |
| GPU présent | NVIDIA GeForce RTX 4060 Laptop GPU (8 Go), pilote Windows 610.91 — **hors étude** |
| CPU | 13th Gen Intel Core i7-13620H |

## 1. Tests logiciels (faux moteur, données fictives)

`python -m unittest discover -s tests -t .` : **22 tests, tous réussis**, sous Windows
(Python 3.14.5) et sous WSL2 Debian 13 (Python 3.13.5).

Couvert : validation des configs (refus des backends non Vulkan, refus de la campagne
principale tant que le protocole est un brouillon, refus d'une 4e carte), arguments de
`llama-bench` dérivés de la config, sélection du périphérique Vulkan pour chacun des trois
profils, refus sans repli (backend CUDA exposé, aucun périphérique Vulkan, deux périphériques
ambigus, mauvais commit, SHA-256 faux), essais invalides (offload partiel, KV en mémoire hôte,
tampon sur un autre périphérique), échecs (plantage, sortie non JSON, tg absent, timeout),
régénération du CSV depuis les fichiers bruts (un `verdict.json` falsifié est ignoré),
redaction des identifiants.

## 2. Contrôle des parseurs sur une sortie réelle (hors étude, non Vulkan)

Un `llama-bench` **CUDA** déjà compilé (llama.cpp 1715275) a été lancé une fois sur la
RTX 4060 Laptop avec le GGUF du pilote et les paramètres du pilote (sans `-fa`). La sortie sert
de cas négatif dans les tests : les parseurs lisent correctement `offloaded 25/25 layers`, les
tampons `CUDA0` et `CPU_Mapped`, et le JSON (`backends = CUDA`), et le pipeline refuse ce
résultat comme essai Vulkan. Constats utilisés dans le protocole : `flash_attn = -1` (auto) par
défaut ; champ JSON `devices` présent ; première répétition pp deux fois plus lente.
Détails : `tests/fixtures/real-nonvulkan/README.md`.

## 3. Pipeline réel sous WSL2 (contrôles préalables)

| Commande | Résultat attendu | Résultat obtenu |
|---|---|---|
| `run_bench.py` (profil `rtx-pro-6000`) avec le `llama-bench` CUDA 1715275 | `blocked`, aucun repli | `blocked` : « engine exposes non-Vulkan devices CUDA0 », code 2 ; commit 1715275 et SHA-256 du GGUF vérifiés ; `llama-bench` non lancé |
| `run_bench.py` (profil `radeon-pro-w7900`) sans build Vulkan | `blocked` | `blocked` : « llama-bench not found », code 2 |
| `make_table.py` sur ces deux répertoires | 2 lignes `blocked` | 2 lignes `blocked` |
| `fetch_model.sh` avec le GGUF déjà présent | aucun téléchargement | « already present and verified », code 0 |
| `setup_llamacpp.sh` sans cmake/glslc | arrêt avant tout clonage | « missing prerequisite: cmake », code 2, aucun répertoire `build/` créé |
| `bash -n` sur les deux scripts shell | syntaxe valide | valide |

Remarque : dans le premier essai, le profil `rtx-pro-6000` a servi seulement à exercer le refus ;
la carte réellement présente (RTX 4060 Laptop) apparaît dans `list-devices.log`.

## 4. Vérifications de références

- Commit llama.cpp `171527522610996f5f0acf12334e185156ca8f44` = tag `v1.1.0` (API GitHub).
- SHA-256 du GGUF pilote `74a4da8c…a9db` = oid LFS de la révision `9217f5db…` (API Hugging Face)
  = `sha256sum` du fichier local.

## Reste à vérifier

- Compilation de `setup_llamacpp.sh` jusqu'au bout (non exécutée : nécessite cmake, glslc et le
  clonage de llama.cpp sur un hôte de l'étude).
- `fetch_model.sh` avec un vrai téléchargement.
- Fonctionnement de Vulkan, noms de périphériques, offload complet et débits sur chacune des
  trois cartes (pilote).
- Format exact des logs du backend Vulkan (`Vulkan0 model buffer`, KV) au commit épinglé :
  supposé identique au format CUDA observé, à confirmer au premier essai réel.
