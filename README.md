# RCS GPU inference study (preparation, MVP Linux)

Préparation d'un benchmark **reproductible** d'inférence LLM (llama.cpp `llama-bench`, backend
**Vulkan** commun) sur trois cartes fixées par l'étude, qui ne sont pas remplacées :

| `machine_id` | GPU |
|---|---|
| `rtx-pro-6000` | NVIDIA RTX PRO 6000 |
| `radeon-pro-w7900` | AMD Radeon PRO W7900 |
| `arc-pro-b70` | Intel Arc Pro B70 |

> **État au 2026-12-10 : préparation uniquement.** Aucune mesure n'a encore été faite sur ces
> trois GPU. Le protocole ([`protocol.md`](protocol.md)) est un **brouillon, avant l'étude
> principale**, non relu par des pairs. Seul un essai pilote court (un GGUF) est configuré ; les
> modèles et paramètres de la campagne principale restent à valider.

Développé par Raiju Cloud System (RCS). Licence [Apache-2.0](LICENSE). Des briques sont adaptées
du [RCS Universal AI Benchmark](https://github.com/Rain-Autumn/rcs-universal-ai-benchmark-public)
(Apache-2.0) : voir [`NOTICE`](NOTICE).

## Ce que fait le dépôt

- `scripts/setup_llamacpp.sh` construit `llama-bench` depuis le **commit llama.cpp épinglé**
  dans la config, avec **Vulkan seul** (CUDA, HIP/ROCm, SYCL, Metal, BLAS désactivés).
- `scripts/fetch_model.sh` télécharge le GGUF à la révision Hugging Face épinglée et ne le garde
  que si son **SHA-256** correspond.
- `scripts/run_bench.py` lance un essai à partir d'une **config versionnée** (TOML) et d'un
  profil de machine. Il vérifie le commit du moteur, le SHA-256 du modèle, choisit le seul
  périphérique Vulkan correspondant au GPU attendu, lance `llama-bench`, et conserve tout dans
  `runs/<run_id>/`, échecs compris.
- `scripts/make_table.py` régénère `results/results.csv` **à partir des sorties brutes** (le
  verdict est recalculé), avec le débit de traitement du prompt (pp) et le débit de génération
  (tg) dans des colonnes séparées.

Il n'y a **aucun repli silencieux** : si le moteur expose un backend autre que Vulkan, si aucun
(ou plusieurs) périphérique Vulkan ne correspond au GPU attendu, si le commit ou le SHA-256 ne
correspondent pas, l'essai est `blocked` et `llama-bench` n'est pas lancé. Un essai n'est
`valid_gpu` que si les logs de llama.cpp prouvent que toutes les couches et le cache KV sont sur
le périphérique choisi, et nulle part ailleurs.

## Installation (Linux x86-64, Debian 13 / Ubuntu 24.04 ou plus récent)

Prérequis communs (commande Debian/Ubuntu ; `glslc` et `spirv-headers` servent à compiler les
shaders Vulkan de llama.cpp) :

```bash
sudo apt-get update
sudo apt-get install -y git cmake build-essential python3 curl libvulkan-dev glslc spirv-headers vulkan-tools
```

Pilote Vulkan selon la machine (versions exactes à consigner dans le profil `configs/machines/*.toml`) :

- **RTX PRO 6000** : pilote propriétaire NVIDIA (le paquet fournit l'ICD Vulkan NVIDIA).
- **Radeon PRO W7900** : Mesa **RADV** (`mesa-vulkan-drivers`). AMDVLK n'est pas utilisé.
- **Arc Pro B70** : Mesa **ANV** récent (`mesa-vulkan-drivers`) et pilote noyau `xe` ; un noyau
  et un Mesa assez récents pour Battlemage (BMG-G31) sont nécessaires (à vérifier au pilote).

Vérifier que la carte est vue par Vulkan :

```bash
vulkaninfo --summary
```

Cloner le dépôt et construire le moteur (commit épinglé, Vulkan seul) :

```bash
git clone https://github.com/Rain-Autumn/rcs-gpu-inference-study.git
cd rcs-gpu-inference-study
bash scripts/setup_llamacpp.sh configs/pilot-vulkan-qwen2.5-0.5b-q4km.toml
```

Télécharger et vérifier le modèle du pilote (491 400 032 octets, SHA-256 `74a4da8c…a9db`) :

```bash
bash scripts/fetch_model.sh configs/pilot-vulkan-qwen2.5-0.5b-q4km.toml
```

Python 3.11 ou plus récent ; uniquement la bibliothèque standard.

## Lancer le premier essai (pilote)

Sur chaque machine, avec **son** profil (une seule de ces trois commandes par machine) :

```bash
python3 scripts/run_bench.py --config configs/pilot-vulkan-qwen2.5-0.5b-q4km.toml --machine configs/machines/rtx-pro-6000.toml
```

```bash
python3 scripts/run_bench.py --config configs/pilot-vulkan-qwen2.5-0.5b-q4km.toml --machine configs/machines/radeon-pro-w7900.toml
```

```bash
python3 scripts/run_bench.py --config configs/pilot-vulkan-qwen2.5-0.5b-q4km.toml --machine configs/machines/arc-pro-b70.toml
```

La commande `llama-bench` exécutée est entièrement dérivée de la config :

```
build/llama.cpp-vulkan/bin/llama-bench -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf -p 512 -n 128 -r 5 -b 2048 -ub 512 -t 8 -ngl 999 -fa off -ctk f16 -ctv f16 -dev VulkanN -o json -v
```

Codes de sortie de `run_bench.py` : `0` = `valid_gpu`, `1` = `invalid_gpu` ou `failed`,
`2` = `blocked` ou erreur de configuration.

## Régénérer le tableau

```bash
python3 scripts/make_table.py --runs-dir runs --out results/results.csv
```

Option `--valid-only` pour ne garder que les essais `valid_gpu`. Seules ces lignes sont des
mesures GPU ; les autres lignes sont gardées pour la traçabilité.

## Contenu d'un répertoire d'essai `runs/<run_id>/`

| Fichier | Contenu |
|---|---|
| `config.toml`, `machine.toml` | copies exactes de la config et du profil utilisés (SHA-256 dans `run.json`) |
| `run.json` | métadonnées, contrôles préalables, commande, code de sortie, durée, redactions |
| `command.txt` | commande exacte |
| `env.json`, `vulkaninfo.log` | OS, noyau, CPU, RAM, pilotes (nvidia-smi, modules noyau), `vulkaninfo --summary` |
| `version.log`, `list-devices.log` | `llama-bench --version` et `--list-devices` |
| `stdout.json`, `stderr.log`, `exit_code.txt` | JSON brut de llama-bench, log verbeux, code de sortie |
| `verdict.json`, `SHA256SUMS` | verdict calculé et empreintes des fichiers |

Le nom d'hôte, le nom d'utilisateur, le répertoire personnel, les UUID de GPU/pilote et les
adresses MAC sont remplacés par `[REDACTED:<catégorie>]` dans les fichiers stockés ; seuls les
comptes de remplacements sont gardés. Les répertoires `runs/`, `results/`, `models/` et
`build/` ne sont pas versionnés par défaut (`.gitignore`) : publier des résultats est une
décision explicite, après relecture.

## Tests du logiciel

```bash
python3 -m unittest discover -s tests -t . -v
```

Les tests utilisent un **faux `llama-bench`** (`tests/fake_llama_bench.py`) qui produit des
données **fictives** (marquées `FICTIVE-TEST-DATA`) : ils vérifient le pipeline, jamais une
performance. Un extrait de sortie réelle (CUDA, RTX 4060 Laptop, hors étude) sert de cas
négatif : voir `tests/fixtures/real-nonvulkan/README.md`. Ce qui a été réellement testé est
consigné dans [`validation/2026-12-10-software-tests.md`](validation/2026-12-10-software-tests.md).

## Limites connues

- Aucun essai Vulkan réel n'a encore tourné, sur aucune machine ; le fonctionnement de Vulkan sur
  les trois cartes reste **à démontrer** au pilote (voir `protocol.md`, section 8).
- Les expressions régulières des noms de périphériques Vulkan sont des attentes, à confirmer sur
  le matériel (en particulier pour l'Arc Pro B70).
- MVP Linux uniquement ; une seule carte par machine est mesurée à la fois.
