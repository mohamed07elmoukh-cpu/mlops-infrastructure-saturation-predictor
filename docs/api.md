# API de prédiction et conteneur Docker

Le service FastAPI utilise le modèle exporté dans `serving/`. Ce répertoire est une **copie figée** de l'alias MLflow `champion` au moment de l'export, avec sa version, son seuil et son empreinte SHA-256. La copie est petite et suivie par Git pour permettre la construction du conteneur à partir du dépôt. Le modèle d'entraînement reste suivi séparément dans MLflow et DVC.

Avant de reconstruire l'image après un changement d'alias :

```powershell
python src/export_serving_model.py
python -m pytest -q
docker build -t saturation-api:latest .
docker compose up --build -d
```

La commande d'export vérifie le registre et les versions des données. Le conteneur n'a pas besoin d'accéder à `mlflow.db`. Après un rollback du registre, il faut réexporter, reconstruire et redéployer pour que l'API serve la nouvelle version. Le fichier `serving/model_manifest.json` et `/model-info` permettent de vérifier quelle version a été réellement embarquée.

## Endpoints

| Méthode | Route | Résultat |
| --- | --- | --- |
| GET | `/health` | Disponibilité du modèle et de la base de feedback |
| GET | `/model-info` | Nom, alias à l'export, version, run MLflow, seuil, variables et empreinte du modèle |
| POST | `/predict` | Probabilité, classe 0/1, version et identifiant de prédiction |
| POST | `/feedback` | Enregistre le résultat réel d'une prédiction identifiée |
| GET | `/metrics` | Compteurs et durée de prédiction au format Prometheus |

Exemple de requête :

```json
{
  "cpu_usage": 78.0,
  "ram_usage": 55.0,
  "disk_usage": 47.0,
  "requests_per_sec": 160.0,
  "latency_ms": 75.0,
  "cpu_trend": 12.0
}
```

Les six valeurs sont obligatoires et validées avant l'inférence. `saturation` vaut 1 si la probabilité atteint le seuil du modèle exporté. La réponse contient `prediction_id`, à renvoyer après observation de l'horizon de 15 minutes :

```json
{
  "prediction_id": "<UUID renvoyé par /predict>",
  "actual_saturation": 1,
  "observed_at": "2025-01-06T12:15:00Z"
}
```

`observed_at` est facultatif mais doit contenir un fuseau horaire s'il est fourni. Un identifiant inconnu renvoie 404 et un second feedback pour la même prédiction renvoie 409. Les prédictions et les retours sont enregistrés dans `state/feedback.db` sur l'hôte ou dans le volume Docker `feedback_state`. Ils survivent au redémarrage du conteneur avec ce volume.

Les métriques comprennent `saturation_predictions_total`, `saturation_feedback_total`, `saturation_prediction_duration_seconds`, `saturation_model_info` et, lorsqu'un rapport Evidently existe, les jauges de dérive des variables. Les compteurs Prometheus repartent à zéro quand le processus redémarre ; les lignes SQLite restent conservées. Voir [le guide de monitoring](monitoring.md) pour Prometheus et Grafana.

Pour exécuter sans Docker :

```powershell
python -m pip install -r requirements-api.txt
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Le service fournit une prédiction expérimentale sur données synthétiques. Il ne doit pas être interprété comme une mesure de risque validée sur des serveurs réels.
