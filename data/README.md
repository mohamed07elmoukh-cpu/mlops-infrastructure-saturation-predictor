# Jeux de données synthétiques

Le script `src/generate_dataset.py` génère trois séries de mesures toutes les cinq minutes :

| Fichier | Période simulée | Usage prévu |
| --- | --- | --- |
| `raw/server_metrics.csv` | 30 jours à partir du 6 janvier 2025 | Futur entraînement et évaluation chronologique |
| `monitoring/stable_metrics.csv` | Les 7 jours suivants | Nouvelles observations à trafic normal |
| `monitoring/drift_metrics.csv` | Les 7 jours suivants | Nouvelles observations avec trafic multiplié par 1,7 |

Le script `src/split_dataset.py` crée aussi `processed/train.csv`, `processed/validation.csv` et `processed/test.csv` à partir du jeu principal. Les proportions 70 % / 15 % / 15 % s'appliquent **après** la réservation des marges. À chaque frontière, la marge demandée de 15 minutes couvre l'horizon futur de l'étiquette ; 15 minutes supplémentaires couvrent la tendance passée du jeu suivant. Six observations, soit 30 minutes, sont exclues. La première ligne conservée du jeu suivant est 35 minutes après la dernière du précédent. Ainsi, aucune mesure CPU ne peut servir à la fois à une étiquette du jeu précédent et à la première tendance du suivant.

Les périodes ne se chevauchent pas. Trois flux issus d'une même seed configurable produisent des réalisations distinctes et reproductibles. Les dates sont des heures locales simulées, sans fuseau horaire ni changement d'heure. Le fichier de paramètres est `params.yaml`.

Le générateur construit la tendance du CPU avec la mesure courante et celle d'il y a 15 minutes. Il construit ensuite `saturation` avec **uniquement les trois mesures CPU futures** (à +5, +10 et +15 minutes). Il retire les trois premières lignes, sans tendance complète, et les trois dernières, sans horizon futur complet. Chaque jeu contient donc six lignes de moins que sa grille temporelle initiale. Les dernières étiquettes exportées dépendent de mesures futures simulées qui ne figurent plus dans le CSV ; les tests les vérifient à partir de la série complète en mémoire.

Les colonnes sont décrites dans `docs/data_dictionary.md`. Les CSV utilisent une virgule comme séparateur, un point comme séparateur décimal et une ligne d'en-tête. `requests_per_sec` est un taux moyen réel, et non un entier de requêtes. Les métriques sont des variables synthétiques corrélées, pas des mesures d'une machine réelle.

## Reproduction

Depuis la racine du dépôt :

```powershell
python -m pip install -r requirements.txt
python src/generate_dataset.py
python src/split_dataset.py
python src/validate_data.py
python -m pytest -q
```

Une autre seed peut être fournie avec `python src/generate_dataset.py --seed 123`. Cette commande remplace alors les trois CSV par la nouvelle réalisation. Les paramètres de période, fréquence, pics et dérive se modifient dans `params.yaml`. Le script affiche dimensions, statistiques descriptives, matrice de corrélation et fréquences des classes.

Pour un futur modèle, les trois jeux déjà découpés devront être utilisés dans l'ordre du temps ; les transformations devront être ajustées uniquement sur `train.csv`. Les deux jeux de monitoring sont hors période d'entraînement. Leurs étiquettes ne deviennent connues qu'après 15 minutes ; elles servent à une évaluation rétrospective.

## Qualité et traçabilité

`src/validate_data.py` vérifie les six CSV : noms et types de colonnes, absence de valeurs manquantes ou infinies, chronologie, pas de collecte, bornes physiques, cohérence des étiquettes observables, deux classes présentes et provenance exacte des trois jeux découpés. Les plafonds de plausibilité du trafic et de la latence sont configurés dans `params.yaml`. Les points atypiques sont **signalés**, pas supprimés : les pics de charge sont utiles pour prédire la saturation. Le rapport déterministe `reports/data_quality.json` contient les effectifs, les distributions des classes, les comptages de valeurs atypiques (score robuste fondé sur la médiane et l'écart absolu médian du jeu principal), ainsi que les empreintes SHA-256 des CSV et de la configuration.

Les six CSV sont suivis par DVC ; Git suit le code, la configuration, le rapport de qualité et les petits fichiers `.dvc` contenant les empreintes des données. Pour enregistrer une nouvelle version après régénération :

```powershell
python -m dvc add data/raw/server_metrics.csv data/monitoring/stable_metrics.csv data/monitoring/drift_metrics.csv data/processed/train.csv data/processed/validation.csv data/processed/test.csv
git add .
git commit -m "Update synthetic datasets"
```

Le dépôt DVC utilise uniquement son cache local et ne configure aucun stockage distant. Un autre ordinateur aura besoin des CSV ou d'un futur stockage DVC partagé pour récupérer les données ; les fichiers `.dvc` seuls ne contiennent pas les observations.
