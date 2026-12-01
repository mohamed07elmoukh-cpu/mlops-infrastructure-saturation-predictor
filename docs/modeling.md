# Entraînement et suivi des expériences

`src/train_model.py` compare exactement deux modèles de classification binaire : une régression logistique avec standardisation et pondération des classes, puis une forêt aléatoire avec pondération des classes. Les paramètres sont fixes ; aucune recherche d'hyperparamètres n'utilise la validation ou le test.

Les six variables explicatives sont `cpu_usage`, `ram_usage`, `disk_usage`, `requests_per_sec`, `latency_ms` et `cpu_trend`. `timestamp` et `saturation` ne sont pas utilisés comme variables explicatives. L'entraînement utilise `data/processed/train.csv`. Le meilleur modèle est choisi selon l'**average precision** sur `validation.csv`, adaptée à la rareté des saturations. Son seuil de décision maximise le F1 sur cette même validation. Le test est évalué une seule fois, après le choix du modèle et du seuil. Le rapport contient aussi ROC-AUC, précision, rappel et matrice de confusion.

Avant l'entraînement, le script refuse un rapport de qualité périmé ou des fichiers qui ne correspondent plus à leurs pointeurs DVC. Chaque expérience MLflow enregistre les paramètres, les métriques de validation, le modèle entraîné, le rapport de qualité, la configuration, le commit Git et les empreintes SHA-256/DVC des trois jeux utilisés. Le modèle sélectionné reçoit en plus les métriques de test et un modèle MLflow chargeable. Les résultats synthétiques sont consultables dans `reports/model_experiment.json` ; le modèle autonome est `models/selected_model.joblib`, avec son seuil et l'ordre des colonnes.

Depuis la racine du dépôt :

```powershell
python -m pip install -r requirements.txt
python src/validate_data.py
python src/train_model.py
python -m pytest -q
```

MLflow conserve les expériences dans la base SQLite locale `mlflow.db` et les artefacts dans `mlartifacts/`, sans serveur ou service cloud. Les données et le modèle binaire sont suivis par DVC. Le rapport JSON et les pointeurs DVC sont suivis par Git. Pour consulter les expériences dans l'interface MLflow, lancer `python -m mlflow ui --backend-store-uri sqlite:///mlflow.db` depuis le dépôt.

Pour prédire sur de nouvelles mesures, charger le fichier `joblib`, sélectionner les colonnes dans l'ordre `features`, appeler `predict_proba`, puis comparer la probabilité au `threshold` sauvegardé. Le seuil est dérivé d'un petit jeu de validation synthétique : sa performance sur des données réelles devra être réévaluée.
