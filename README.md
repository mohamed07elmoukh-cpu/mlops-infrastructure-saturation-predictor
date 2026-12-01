# Prédiction de saturation CPU à 15 minutes

Projet académique MLOps : séries synthétiques de métriques serveur, contrôle qualité, découpage chronologique, deux modèles de classification suivis dans MLflow, registre de versions et API FastAPI conteneurisée.

## Démarrer l'API

Le dépôt contient une copie exportée du modèle `champion` (version 2). Docker peut la servir sans accès à MLflow :

```powershell
docker compose up --build -d
```

L'API est disponible sur `http://localhost:8000` ; la documentation interactive est sur `/docs`. Le volume `feedback_state` conserve les prédictions et les résultats réels après un redémarrage. Voir [la documentation API](docs/api.md) pour les requêtes et les cinq endpoints.

## Reproduire les étapes du projet

- [Jeux synthétiques et qualité](data/README.md)
- [Comparaison des modèles et MLflow](docs/modeling.md)
- [Versions et alias du registre MLflow](docs/model_registry.md)
- [Dictionnaire de données](docs/data_dictionary.md)
- [Pipeline CI/CD et promotion](docs/ci_cd.md)
- [Prometheus, Grafana et rapports Evidently](docs/monitoring.md)

Les fichiers `.dvc` suivent les datasets et le modèle d'entraînement. Le cache DVC et la base MLflow sont locaux ; leurs données ne sont pas publiées dans Git. Le petit export `serving/model.joblib` permet de construire l'image Docker directement depuis le dépôt.
