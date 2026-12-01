# MLflow Model Registry

Le registre utilise la même base SQLite locale `mlflow.db` et le même stockage d'artefacts `mlartifacts/` que les expériences. Le nom du modèle enregistré est `server_cpu_saturation_15min`. Chaque version pointe vers un run d'entraînement existant et conserve l'algorithme, l'ordre des six variables et le seuil de décision choisi sur la validation. La prédiction retourne `saturation_probability` et `saturation`.

```powershell
python src/register_model.py bootstrap
python src/register_model.py show
```

`bootstrap` est réexécutable : il réutilise les versions déjà liées aux mêmes runs. Le run de la régression logistique précédente est conservé comme ancienne version ; la régression logistique retenue est l'alias `champion` et la forêt aléatoire est l'alias `candidate`. `candidate` représente une alternative à examiner, même si sa métrique de validation est inférieure. Les alias ne suppriment et ne remplacent aucune version.

Pour charger le champion :

```python
import mlflow
from src.train_model import tracking_uri
from pathlib import Path

mlflow.set_tracking_uri(tracking_uri(Path.cwd()))
mlflow.set_registry_uri(tracking_uri(Path.cwd()))
model = mlflow.pyfunc.load_model("models:/server_cpu_saturation_15min@champion")
# model.predict(frame[features]) -> saturation_probability, saturation
```

Pour déplacer `champion` vers une version conservée, par exemple la version 1 :

```powershell
python src/register_model.py rollback --version 1
```

Cette commande change seulement l'alias et met à jour `reports/model_registry.json`. Elle ne supprime aucun modèle. Pour rétablir la version voulue, exécuter la même commande avec son numéro. Relancer `bootstrap` remet les alias aux choix décrits dans le dernier rapport d'expérience.

L'alias `champion` représente le modèle de référence prévu pour la production ; aucun service d'inférence n'est déployé dans cette étape. Le registre est local : les versions ne seront disponibles sur une autre machine qu'avec une copie de `mlflow.db` et `mlartifacts/`, ou après configuration d'un stockage MLflow partagé.
