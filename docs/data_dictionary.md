# Dictionnaire de données

Une ligne représente une collecte à l'instant `timestamp`, espacée de cinq minutes dans chaque jeu. Les pourcentages sont des valeurs continues et les bornes sont inclusives.

| Variable | Type CSV / type logique | Unité | Signification | Valeurs admissibles |
| --- | --- | --- | --- | --- |
| `timestamp` | Texte ISO `YYYY-MM-DD HH:MM:SS` / date-heure | Date et heure simulées | Instant de collecte, sans fuseau horaire | Date valide, unique, croissante, pas de 5 minutes |
| `cpu_usage` | Décimal / `float64` | % | Utilisation CPU à l'instant de collecte | [0, 100] |
| `ram_usage` | Décimal / `float64` | % | Occupation de la mémoire vive | [0, 100] |
| `disk_usage` | Décimal / `float64` | % | Occupation du disque ; évolution lente | [0, 100] |
| `requests_per_sec` | Décimal / `float64` | requêtes/s | Taux moyen de requêtes à l'instant de collecte | ≥ 0 |
| `latency_ms` | Décimal / `float64` | ms | Latence moyenne de service, influencée par trafic et congestion | ≥ 0 |
| `cpu_trend` | Décimal / `float64` | points de pourcentage | `cpu_usage(t) − cpu_usage(t−15 min)` ; positif si le CPU augmente | [−100, 100] |
| `saturation` | Entier / `int8` | 0 ou 1 | Vaut 1 si au moins un `cpu_usage` à t+5, t+10 ou t+15 min atteint 85 %, sinon 0 | {0, 1} |

Le seuil de 85 %, l'horizon de 15 minutes, la fenêtre de tendance de 15 minutes et la fréquence sont configurables dans `params.yaml`. Si ces paramètres changent, les calculs et le pas temporel suivent la configuration. Toutes les variables explicatives proviennent de l'instant courant ou du passé ; seule l'étiquette utilise le futur. Les premières et dernières observations incomplètes ne sont pas exportées.
