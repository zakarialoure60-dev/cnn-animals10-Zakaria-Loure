# Classification Animals-10 — CNN from scratch vs Transfer Learning

## Vidéo de présentation

[▶ Visionner la vidéo du TP Animals-10](https://drive.google.com/file/d/17lHijewN4xNlQocF_R5KsiidO-6U6YCt/view?usp=drive_link)


**Zakaria LOURE** · Master 1 Intelligence Artificielle (Data Science) · 22 décembre 2026

## Objectif

Comparer quatre configurations de classification d'images à dix classes : CNN entraîné de zéro avec SGD (A1) ou Adam (A2), et ResNet-18 préentraîné sur ImageNet avec SGD (B1) ou Adam (B2). Le critère de sélection est le F1 macro de validation, particulièrement pertinent en présence de déséquilibre des classes.

## Consultation sans exécution

Ouvrir [notebook.ipynb](notebook.ipynb) pour consulter les données, architectures, résultats historiques et analyses. Les courbes et tableaux de synthèse ont été reconstruits à partir des mesures disponibles, sans nouvel entraînement. **Ne pas exécuter toutes les cellules** pour simplement consulter les résultats : elles contiennent les boucles d'entraînement.

## Données et protocole

- Source : [Animals-10 — alessiocorrado99, Kaggle](https://www.kaggle.com/datasets/alessiocorrado99/animals10).
- Organisation : un dossier racine `raw-img/`, dix sous-dossiers (étiquettes italiennes).
- Version exacte du dataset Kaggle : non consignée dans l'export historique ; à noter lors d'une reproduction.
- Corpus de 26 179 images. Le chien (4 863) est la classe majoritaire et l'éléphant (1 446) la classe minoritaire. Leur rapport est de 3,36. La proportion majoritaire est de 18,58 %.
- Split stratifié commun : 70 % train (18 325), 15 % validation (3 927), 15 % test (3 927), seed 42, `train_test_split` en deux étapes. Les indices étaient disjoints ; l'absence de doublons de contenu n'a pas été auditée complètement. Aucune exclusion supplémentaire n'est documentée.
- Préparation : images RGB par ImageFolder ; train = RandomResizedCrop (224, scale 0.8–1.0), RandomHorizontalFlip, ToTensor, normalisation ImageNet ; validation/test = Resize(256), CenterCrop(224), ToTensor, même normalisation.
- Batch size = 32 ; budget = 5 époques par expérience ; CrossEntropyLoss ; weight decay = 0,0001. Le test est réservé à l'évaluation finale.
- `artifacts/class_to_idx.json` conserve la correspondance de classes et `artifacts/split_summary.csv` les effectifs relevés. Le fichier historique des chemins individuels `split.csv` n'a pas été conservé dans l'export. Il peut être régénéré avec le script et le même contenu/ordre du dataset. Le script ne peut pas démontrer que des fichiers modifiés depuis l'expérience sont identiques.

![Distribution des classes](results/distribution_classes.png)

| Classe | Train | Validation | Test |
|---|---:|---:|---:|
| Chien | 3 404 | 729 | 730 |
| Cheval | 1 836 | 394 | 393 |
| Éléphant | 1 012 | 217 | 217 |
| Papillon | 1 478 | 317 | 317 |
| Poule | 2 169 | 464 | 465 |
| Chat | 1 168 | 250 | 250 |
| Vache | 1 306 | 280 | 280 |
| Mouton | 1 274 | 273 | 273 |
| Araignée | 3 375 | 723 | 723 |
| Écureuil | 1 303 | 280 | 279 |
| **Total** | **18 325** | **3 927** | **3 927** |

## Architectures

**A : CNN from scratch.** Trois blocs Conv2d (32, 64, 128 canaux, noyaux 3×3), BatchNorm2d, ReLU, MaxPool2d ; Flatten, couche dense 256, ReLU, Dropout(0,5), couche de sortie 10 logits. 25 786 634 paramètres entraînables. BatchNorm stabilise les activations au sein des blocs ; le Dropout régularise la tête dense. Pas de Softmax avant CrossEntropyLoss.

**B : ResNet-18 transfer learning.** Poids `ResNet18_Weights.IMAGENET1K_V1`, base gelée (y compris statistiques BatchNorm maintenues en mode évaluation), tête Dropout(0,3) + Linear(512,10). 5 130 paramètres entraînables. L'intérêt est d'exploiter des représentations visuelles préexistantes en limitant le nombre de paramètres à apprendre.

## Résultats de validation

| Expérience | Optimiseur | LR | Meilleure époque F1 | F1 macro max | Accuracy max | Durée relevée |
|---|---|---:|---:|---:|---:|---:|
| A1 CNN | SGD + momentum 0,9 | 0,01 | N/D | 3,13 % | N/D (finale : 18,41 %) | 188,99 min (CPU) |
| A2 CNN | Adam | 0,001 | 4 | 13,14 % | 29,69 % | 11,29 min (GPU, résumé) |
| B1 ResNet18 | SGD + momentum 0,9 | 0,01 | 4 | 95,17 % | 95,80 % | 9,40 min (résumé) |
| B2 ResNet18 | Adam | 0,001 | 3 | 95,73 % | 96,21 % | 34,76 min (session Kaggle) |

Les résultats A1/A2/B1 sont des relevés historiques dans les cellules Markdown ou tableaux sauvegardés ; leurs journaux complets ne figurent pas dans le dernier export. B2 est documenté par les sorties brutes des cinq époques. Les valeurs maximales sont des maxima par métrique, pas nécessairement les mesures d'une même époque. Un ancien tableau A2 indiquait 10,84 % de F1 macro, 24,37 % d'accuracy et 10,88 min ; le résumé détaillé A2 (13,14 %, 29,69 %, 11,29 min), présent aussi dans l'ancienne version Colab, est retenu comme référence de présentation, sans mélanger les deux relevés. Une version antérieure indiquait 11,51 min pour B1. La provenance précise des différences n'a pas pu être vérifiée. Les temps ne constituent donc pas un benchmark matériel contrôlé.

![Comparaison F1 macro](results/comparaison_f1_validation.png)

![Courbes B2](results/convergence_B2.png)

![Durées historiques](results/comparaison_durees.png)

L'expérience B2 atteint très rapidement une haute performance (94,70 % de F1 macro dès la première époque), puis se stabilise. Le meilleur F1 macro est atteint à l'époque 3 (95,73 % ; accuracy 96,21 %). La loss finale de validation vaut 0,1281 ; son minimum est 0,1249 (époque 4). La faible remontée finale ne suffit pas à établir un surapprentissage prononcé. Les métriques de train sont calculées avec augmentation et Dropout actif, contrairement à la validation.

Le CNN de zéro est nettement moins performant sur ce budget. Le déséquilibre de classes, la forte taille de la tête dense et le choix des hyperparamètres constituent des hypothèses explicatives. Le commentaire historique de validation A2 évoque une concentration des prédictions sur le chien et l'araignée, mais la matrice correspondante n'est pas conservée. Cette observation reste qualitative, sans résultats par classe vérifiables dans cet export.

ResNet-18 transfère des représentations visuelles apprises et entraîne bien moins de paramètres. Adam donne ici un meilleur F1 macro que SGD dans chaque famille, avec seulement 0,56 point d'écart dans la famille B. Le learning rate et les conditions matérielles diffèrent ; cette expérience ne permet donc pas d'attribuer causalement tout l'écart au seul optimiseur. Pistes : réévaluer les learning rates, ajouter un scheduler, tester une tête plus compacte, pondérer la loss, effectuer plusieurs répétitions avec des graines différentes.

## Test final : état réel

A2 et B2 sont les configurations retenues par le F1 macro de validation. Leurs résultats du test indépendant ne sont pas disponibles : les fichiers de poids n'ont pas pu être récupérés dans la session réinitialisée. A2 n'était pas sauvegardé par le code historique ; B2 avait produit un checkpoint et une archive, mais leur disponibilité actuelle n'est pas confirmée. **Aucun score de validation n'est présenté comme score de test.**

Les métriques de test, rapports par classe, matrices de confusion et cinq erreurs commentées demeurent à produire lorsque les poids seront disponibles. Les checkpoints des quatre entraînements et les journaux historiques complets font aussi partie des éléments non conservés. Le code original calculait les métriques à chaque époque à partir de toutes les prédictions et utilisait `zero_division=0`, mais seules les mesures sauvegardées ont pu être reconstituées. Les cases absentes dans les CSV restent vides, et non égales à zéro.

## Reproductibilité et environnement

Les sorties de la séance Kaggle indiquaient Python 3, PyTorch 2.11.0+cu130 et Torchvision 0.26.0+cu130, avec CUDA disponible lors de cette exécution. Les expériences précédentes se sont déroulées sur Colab (GPU et CPU). La version exacte des autres bibliothèques et le modèle de GPU ne sont pas documentés intégralement. Le fichier `requirements.txt` liste les dépendances, sans prétendre figer des versions inconnues. Installer des versions compatibles de torch/torchvision avec son matériel ; pour une reproduction stricte, enregistrer `pip freeze` et les caractéristiques machine.

1. Télécharger le jeu de données depuis la page Kaggle, extraire jusqu'à obtenir `data/raw-img/` et ses dix sous-dossiers.
2. Installer les dépendances dans un environnement Python compatible :

   ```bash
   pip install -r requirements.txt
   ```

3. À la racine du dépôt, générer les partitions (sans entraînement) :

   ```bash
   python scripts/run_experiment.py prepare --data-root data/raw-img
   ```

4. Pour reproduire plus tard les expériences indépendantes (commandes distinctes, ne pas les lancer pour simplement consulter les résultats) :

   ```bash
   python scripts/run_experiment.py train --data-root data/raw-img --experiment A1
   python scripts/run_experiment.py train --data-root data/raw-img --experiment A2
   python scripts/run_experiment.py train --data-root data/raw-img --experiment B1
   python scripts/run_experiment.py train --data-root data/raw-img --experiment B2
   ```

   Le script utilise GPU si disponible, sinon CPU. On peut préciser `--device cpu` ou `--device cuda`. Configurations par défaut : 5 époques, batch size 32, mêmes architectures et transformations que le notebook. Les poids ImageNet peuvent nécessiter un téléchargement lors de la première exécution de B1/B2.

5. À la fin de chaque époque, le script enregistre le dernier état complet et le meilleur checkpoint, l'état de l'optimiseur, la configuration, l'historique, les RNG, les classes, la partition et le prétraitement. Garder `checkpoints/` et `artifacts/` sur un support persistant, hors du dépôt pour les poids. Exemple de reprise :

   ```bash
   python scripts/run_experiment.py train --data-root data/raw-img --experiment A2 --resume
   ```

   Si la machine change, des différences de calcul peuvent persister malgré les graines. Ne pas écraser les résultats historiques ; les sorties de nouveaux essais ont un suffixe `_new`.

6. Choisir une configuration par famille selon le F1 macro de validation des essais réellement reproduits. Si les checkpoints historiques A2/B2 sont retrouvés ou ceux-ci sont de nouveau sélectionnés, lancer par exemple :

   ```bash
   python scripts/run_experiment.py test --data-root data/raw-img --experiment A2 --checkpoint checkpoints/best_model_A2.pth
   python scripts/run_experiment.py test --data-root data/raw-img --experiment B2 --checkpoint checkpoints/best_model_B2.pth
   ```

   Le script crée les métriques, rapport par classe, matrice, prédictions et une image des cinq premières erreurs. Les erreurs doivent être commentées après inspection visuelle. Pour les anciens fichiers ne contenant que les poids, vérifier impérativement la provenance, l'expérience et le split. Ce script a été ajouté après les expériences historiques, vérifié syntaxiquement mais pas exécuté sur le corpus ni sur un GPU dans le cadre de la consolidation.

## Structure et fichiers

```text
cnn-animals10-Zakaria-Loure/
├── notebook.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── artifacts/
│   ├── class_to_idx.json
│   └── split_summary.csv
├── results/
│   ├── comparison_validation.csv
│   ├── history_B2_available.csv
│   ├── test_status.csv
│   └── figures PNG
└── scripts/
    └── run_experiment.py
```

Ne jamais ajouter au dépôt les données brutes, les checkpoints ou les identifiants Kaggle. Voir `.gitignore`.

## Vidéo

Lien vers la présentation vidéo : à ajouter après enregistrement et téléversement.
