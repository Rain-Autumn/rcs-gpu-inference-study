# Protocole — BROUILLON, avant l'étude principale

> **Statut : brouillon, avant l'étude principale** (version 0.1, 2026-12-10).
> Ce protocole n'a pas été relu par des pairs. Il décrit l'essai pilote et la façon dont la
> campagne principale sera préparée. Les modèles, quantifications et paramètres de la campagne
> principale **ne sont pas encore validés**. Aucune mesure n'a encore été faite sur les trois GPU.

## 1. Objectif

Mesurer, de façon reproductible, le débit d'inférence LLM de trois cartes **fixées** :
NVIDIA RTX PRO 6000, AMD Radeon PRO W7900, Intel Arc Pro B70, avec le **même moteur**
(llama.cpp `llama-bench`), le **même backend** (Vulkan), le **même fichier GGUF** (vérifié par
SHA-256) et les **mêmes paramètres**. Deux grandeurs sont rapportées séparément :

- **pp** (prompt processing) : débit de traitement du prompt, en tokens/s ;
- **tg** (token generation) : débit de génération, en tokens/s.

Hors périmètre : qualité des réponses, latence de service (TTFT), consommation électrique,
multi-GPU, autres moteurs, autres backends.

## 2. Matériel

Les trois cartes sont fixées et ne sont pas remplacées. Chacune a un profil
`configs/machines/<machine_id>.toml` qui contient l'expression régulière du nom de périphérique
Vulkan attendu ; un profil pour une autre carte est refusé par le logiciel.

## 3. Moteur

- llama.cpp `https://github.com/ggml-org/llama.cpp`, **commit `171527522610996f5f0acf12334e185156ca8f44`**
  (tag `v1.1.0`, vérifié par l'API GitHub le 2026-12-10). C'est le commit validé par le RCS
  Universal AI Benchmark (CPU, CUDA). Une version plus récente existe (`v1.1.1`, 2026-12-04) ;
  le passage à un autre commit (par exemple pour la prise en charge de l'Arc Pro B70) serait une
  modification versionnée de la config, appliquée aux trois machines.
- Compilation : `scripts/setup_llamacpp.sh`, `-DGGML_VULKAN=ON`, tous les autres backends GPU
  désactivés, `-DGGML_NATIVE=OFF` (même configuration de compilation sur les trois hôtes),
  `-DBUILD_SHARED_LIBS=OFF`. La build doit être refaite sur chaque hôte ; `build-info.json`
  consigne cmake, compilateur et `glslc`.

## 4. Modèle de l'essai pilote

| Champ | Valeur |
|---|---|
| Fichier | `qwen2.5-0.5b-instruct-q4_k_m.gguf` |
| Source | Hugging Face `Qwen/Qwen2.5-0.5B-Instruct-GGUF`, révision `9217f5db79a29953eb74d5343926648285ec7e67` |
| Taille | 491 400 032 octets |
| SHA-256 | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` (oid LFS vérifié par l'API Hugging Face le 2026-12-10, identique au fichier local de contrôle) |
| Licence | Apache-2.0 |

Choix : modèle petit, qui tient largement dans la VRAM des trois cartes, pour vérifier la chaîne
complète. **Il n'est pas représentatif** des modèles visés par la campagne principale.

## 5. Paramètres communs (pilote)

`-p 512 -n 128 -r 5 -b 2048 -ub 512 -t 8 -ngl 999 -fa off -ctk f16 -ctv f16 -dev <VulkanN> -o json -v`

- `-fa off` est fixé explicitement : la valeur par défaut de llama-bench à ce commit est `auto`
  (JSON `flash_attn = -1`, observé), qui peut choisir différemment selon le périphérique.
- `-ngl 999` demande toutes les couches ; l'offload complet est **vérifié**, pas supposé (section 7).
- Le préchauffage de llama-bench est laissé actif (défaut). Observation sur une sortie réelle hors
  étude (CUDA, RTX 4060 Laptop) : la première répétition pp était deux fois plus lente que les
  suivantes malgré le préchauffage. Le tableau donne donc **moyenne, médiane et écart-type**.
- Les autres options gardent leur valeur par défaut au commit épinglé ; elles sont toutes
  enregistrées dans le JSON brut de chaque essai.

## 6. Déroulement d'un essai

1. Copier la config et le profil dans le répertoire d'essai ; relever l'environnement (OS, noyau,
   CPU, RAM, `vulkaninfo --summary`, pilotes).
2. Vérifier que `llama-bench --version` rapporte le commit épinglé.
3. Vérifier le SHA-256 du GGUF.
4. `llama-bench --list-devices` : refuser si un périphérique d'un autre backend est exposé ;
   choisir le **seul** périphérique Vulkan dont la description correspond au GPU attendu.
5. Lancer `llama-bench` ; garder stdout (JSON brut), stderr (log verbeux), code de sortie.
6. Calculer le verdict ; `make_table.py` le recalcule à partir des fichiers bruts.

Tout échec à une étape est enregistré (statut `blocked` ou `failed`) et n'est pas réessayé avec
un autre backend.

## 7. Critères de validité d'un essai GPU (`valid_gpu`)

Tous les contrôles suivants doivent passer :

- code de sortie 0, résultats pp et tg présents, nombre de répétitions complet ;
- `build_commit` du JSON = commit épinglé ; SHA-256 du modèle vérifié ;
- `backends` contient `Vulkan` et aucun autre backend GPU ; champ `devices` = périphérique choisi ;
- `n_gpu_layers`, `flash_attn`, types de cache, tailles pp/tg conformes à la config ;
- logs : `offloaded N/N layers to GPU` (toutes les couches) ; tampon modèle sur le périphérique
  choisi ; **aucun** tampon sur un autre périphérique ; cache KV sur le périphérique choisi.

Précision : llama.cpp garde par conception la table d'embeddings d'entrée en mémoire hôte
(`CPU_Mapped`) même quand toutes les couches sont déchargées ; sa taille est rapportée
(`host_model_buffer_mib`). « Entièrement chargé sur la carte » signifie ici : toutes les couches
selon le décompte de llama.cpp, et aucun autre périphérique utilisé.

Si un contrôle échoue alors que des chiffres existent, le statut est `invalid_gpu` : ces chiffres
**ne sont pas** une mesure GPU et ne doivent pas être présentés comme tels.

## 8. Vulkan comme backend commun : à évaluer au pilote

Le pilote doit établir, carte par carte, que Vulkan fonctionne avec offload complet. Points
connus à vérifier (non vérifiés à ce jour) :

- **RTX PRO 6000** : pilote propriétaire NVIDIA ; nom attendu « NVIDIA RTX PRO 6000 … ».
- **Radeon PRO W7900** : Mesa RADV ; nom attendu « AMD Radeon PRO W7900 (RADV NAVI31) ».
- **Arc Pro B70** : carte récente (Battlemage, BMG-G31) ; nécessite un noyau avec le pilote `xe`
  et un Mesa ANV assez récents ; le nom Vulkan peut être générique sur un Mesa ancien ; la prise
  en charge par le commit llama.cpp épinglé est à confirmer.

Si Vulkan ne fonctionne pas sur l'une des trois cartes : documenter le blocage exact (message,
versions) dans `validation/`, **sans** basculer vers CUDA, ROCm, SYCL ou CPU. Une éventuelle
mesure avec un backend natif serait une étude séparée, explicitement nommée comme telle.

## 9. Pilote et campagne principale

| | Essai pilote | Campagne principale |
|---|---|---|
| But | vérifier la chaîne, Vulkan et l'offload sur les 3 cartes | comparer les débits |
| Config | `configs/pilot-vulkan-qwen2.5-0.5b-q4km.toml` | `configs/main-campaign.TEMPLATE.toml` (à définir) |
| Modèles | 1 GGUF (0,5 B, Q4_K_M) | **à valider** (tailles, quantifications) |
| Paramètres | section 5 | **à valider** (tailles pp/tg, répétitions, flash attention, profondeur de contexte) |
| Statut | prêt à lancer | refusé par `run_bench.py` tant que `protocol_status` ≠ `validated` |

Les résultats du pilote ne sont pas à publier comme résultats de l'étude.

## 10. Différences possibles entre les machines hôtes

Les trois cartes sont dans trois hôtes différents ; ces différences peuvent influencer les
mesures et sont consignées pour chaque essai :

- CPU, fréquence et gouverneur (`cpu_governor`), RAM, NUMA ;
- lien PCIe (génération, largeur), qui pèse surtout sur le chargement et pp ;
- distribution, noyau, version de Mesa ou du pilote NVIDIA, version de l'ICD Vulkan ;
- refroidissement, limite de puissance et horloges de la carte ;
- autres processus actifs pendant l'essai, écran branché sur la carte mesurée ou non.

Recommandations pour la campagne principale (à valider) : même distribution et même noyau si
possible, gouverneur `performance`, carte mesurée sans affichage, machine au repos, au moins trois
lancements indépendants par configuration, à des moments différents.

## 11. Données publiées

Les répertoires d'essai contiennent des données de configuration matérielle, sans identifiant
personnel (redaction automatique). Aucun poids de modèle n'est versionné. La publication de
résultats se fait après relecture, dans un commit dédié.
