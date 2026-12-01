# CI/CD reproductible

Le workflow [`.github/workflows/ci-candidate.yml`](../.github/workflows/ci-candidate.yml) s'exécute sur chaque push vers `main`, chaque pull request vers `main` et à la demande. Il utilise Ubuntu 24.04, Python 3.12, des dépendances directes figées dans `requirements-ci.txt`, des actions GitHub épinglées à leurs commits et une image Python de base épinglée à son digest.

```mermaid
flowchart LR
  A[Push / pull request] --> B[Génération et découpage]
  B --> C[Versions DVC et validation]
  C --> D[Rapports Evidently et tests des données et de l'API]
  D --> E[Entraînement de deux modèles]
  E --> F{Quality gate}
  F -->|Rejet| X[Arrêt du pipeline]
  F -->|Accepté| G[Tests du modèle et export candidat]
  G --> H[Build et smoke test Docker]
  H --> I[Image candidate GHCR sur main]
  I --> J[Promotion manuelle contrôlée]
```

Le runner régénère les six CSV à partir de `params.yaml`. Aucun stockage DVC distant n'est nécessaire : DVC enregistre des empreintes **locales au runner**, puis `src/verify_reproducibility.py` reconstruit les six CSV en mémoire et vérifie leurs empreintes octet par octet sur cet environnement. Les empreintes et les rapports sont conservés dans l'artefact du run GitHub Actions pendant 14 jours. Les calculs flottants peuvent donner des octets différents entre Windows et Linux ; les pointeurs DVC du dépôt local Windows ne sont donc pas imposés au runner Ubuntu. Les versions utilisées dans chaque entraînement sont enregistrées dans MLflow et `reports/model_experiment.json` du run.

`src/validate_data.py` vérifie le schéma, les valeurs aberrantes, les classes et les frontières chronologiques. `src/monitor_drift.py` produit ensuite les rapports Evidently pour les jeux stable et dérivé ; leurs résumés JSON sont ajoutés à l'artefact du run. Les tests automatisés précèdent et suivent l'entraînement. Le gate `src/quality_gate.py` applique les seuils fixés dans `params.yaml` : average precision de validation et de test ≥ 0,75 ; rappel et F1 de test ≥ 0,70 ; au moins 10 saturations dans le test. Un échec arrête le pipeline avant le build Docker.

Après acceptation, le meilleur modèle du run est exporté comme **candidat non enregistré** (`version: 0` dans `/model-info`), puis testé dans l'image Docker. Sur un push vers `main`, l'image est publiée dans GHCR avec le tag immuable `candidate-<SHA du commit>`. Une pull request construit et teste l'image sans la publier. L'artefact GitHub contient le bundle, les rapports et les pointeurs DVC du runner.

## Promotion

Le workflow [`.github/workflows/promote.yml`](../.github/workflows/promote.yml) se lance manuellement avec le SHA complet d'un commit de `main` possédant une image candidate et la confirmation `PROMOTE`. Il vérifie que le commit appartient à `main`, que l'image porte ce SHA, et que son manifeste est bien un candidat issu du même commit. Il déplace ensuite le tag GHCR `champion` vers **la même image testée**, sans reconstruction, et crée aussi `release-<numéro du run>` pour conserver l'ancienne image. Les tags `candidate-<SHA>` et `release-*` permettent de revenir à une image antérieure en relançant la promotion avec son SHA.

Pour exiger l'approbation d'une autre personne, configurer l'environnement GitHub `production` avec des *required reviewers* dans les paramètres du dépôt. Le workflow utilise cet environnement ; sans cette règle, la confirmation manuelle reste le seul contrôle d'approbation. La promotion déplace un tag d'image dans GHCR. Elle ne redéploie pas automatiquement le conteneur local et ne modifie pas l'alias du registre MLflow local, qui n'est pas accessible depuis GitHub Actions.

L'image du projet courant reste le `champion` MLflow exporté en version 2. Le candidat CI est un nouvel artefact entraîné sur le runner et identifié par son commit, son run MLflow et ses empreintes de données.
