# Monitoring et observabilité

Le service expose les métriques Prometheus sur `/metrics`. Docker Compose lance l'API, Prometheus et Grafana :

```powershell
$env:GRAFANA_ADMIN_PASSWORD = "choisir-un-mot-de-passe"
docker compose up -d --build
```

| Service | Adresse locale | Rôle |
| --- | --- | --- |
| API | `http://localhost:8000` | Prédictions et métriques |
| Prometheus | `http://localhost:9090` | Collecte toutes les 15 secondes |
| Grafana | `http://localhost:3000` | Dashboard provisionné automatiquement |

Le dashboard **Saturation CPU — service et dérive** se trouve dans le dossier Grafana `MLOps`. Il affiche la disponibilité de l'API, le modèle chargé, le volume et le débit de prédictions, la latence p95, les feedbacks et les résultats de dérive Evidently. Prometheus conserve sept jours de mesures dans un volume Docker. Grafana utilise aussi un volume pour ses données. Le nom d'utilisateur Grafana est `admin` ; changer son mot de passe via `GRAFANA_ADMIN_PASSWORD` avant le premier démarrage. Prometheus et Grafana sont exposés uniquement sur `127.0.0.1`.

## Rapports Evidently

`src/monitor_drift.py` compare les **six variables utilisées par le modèle** à leur distribution de référence dans `train.csv`. Il exclut `timestamp` et `saturation` de l'analyse. La règle de dérive globale est fixée à 50 % des variables dans `params.yaml`. Les rapports HTML détaillés et JSON sont dans `reports/drift/`.

```powershell
python src/monitor_drift.py --source all
```

Les jeux de démonstration donnent :

| Source | Variables dérivées | Dérive globale |
| --- | ---: | --- |
| `stable_metrics.csv` | 1 / 6 | Non |
| `drift_metrics.csv` | 5 / 6 | Oui |

La seule variable signalée dans le jeu stable est `disk_usage`, dont l'occupation augmente lentement avec le temps. Le jeu à trafic augmenté modifie surtout CPU, RAM, requêtes et latence ; `cpu_trend` reste proche de la référence. Ces résultats proviennent de données synthétiques, pas d'un serveur réel.

Pour comparer les **entrées reçues par l'API**, le conteneur de monitoring lit le même volume SQLite que le service. Le service optionnel `drift-watch` relance le contrôle toutes les cinq minutes :

```powershell
docker compose --profile monitoring up -d --build drift-watch
```

Pour lancer un contrôle ponctuel :

```powershell
docker compose --profile monitoring run --rm drift-monitor
```

Le contrôle utilise au plus les 2 010 dernières prédictions et exige au moins 50 observations. Si la base est encore trop petite, la commande ponctuelle s'arrête avec un message explicite ; `drift-watch` attend le prochain cycle. Le rapport crée `reports/drift/api.html` et `api.json` localement ; ces fichiers ne sont pas versionnés dans Git, car ils peuvent contenir des informations sur l'activité réelle. Le fichier `reports/drift/summary.json` alimente les jauges `saturation_data_drift_share` et `saturation_data_drift_detected` de l'API au prochain scrape Prometheus. La mise à jour du résumé est atomique.

La dérive des variables n'établit pas à elle seule une baisse de performance. Les feedbacks enregistrés par `/feedback` restent nécessaires pour évaluer les erreurs réelles du modèle.
