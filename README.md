# Prédiction explicable du risque cardiaque

Nous sommes partis d’une question simple. Si les facteurs qui pèsent dans les décisions d’un modèle changent, peut-on le voir avant de disposer de nouveaux diagnostics pour évaluer ses performances ?

Pour l’explorer, nous avons entraîné XGBoost sur les données publiques de Cleveland. L’API renvoie une prédiction et les trois variables qui ont le plus pesé dans cette décision. MLflow conserve le modèle et son explainer SHAP pour pouvoir reproduire les explications et les comparer d’une cohorte à l’autre.

## Où trouver les livrables

| Livrable | Ce qu’on y trouve |
|---|---|
| [`train.py`](src/models/train.py) | Entraînement XGBoost, calcul des contributions SHAP et enregistrement du modèle, de l’explainer et des métriques dans MLflow. |
| [`app.py`](app.py) | Service FastAPI. `POST /predict` retourne la prédiction, la probabilité et les trois facteurs SHAP signés. |
| [`monitoring/`](monitoring/) | [Script de calcul PSI et KS](monitoring/drift_report.py) et [exemple réel de rapport Evidently](docs/exemples/derive-entrees.html) à télécharger et à ouvrir dans un navigateur. |
| [`tests/`](tests/) | Suite Pytest, dont les [tests de cohérence SHAP](tests/test_shap_consistency.py) après rechargement du modèle et de l’explainer. |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | Workflow GitHub Actions qui lance les vérifications à chaque push et pull request. |

## Démarrer en trois commandes

Depuis la racine du dépôt, avec **Python 3.12** et un environnement virtuel actif :

```bash
python -m pip install -r requirements.txt
python -m src.models.train
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Le jeu Cleveland est fourni avec le projet. L’entraînement crée la base locale MLflow dans `runtime/` et les graphiques d’évaluation dans `reports/`. [Versions des dépendances](requirements.txt)

## Faire une prédiction

Dans [Swagger UI](http://127.0.0.1:8000/docs), choisis `POST /predict`. Tu peux aussi envoyer ce profil fictif avec `curl` :

```bash
curl -sS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"age":55,"sex":0,"cp":2,"trestbps":125,"chol":205,"fbs":0,"restecg":0,"thalach":150,"exang":0,"oldpeak":0.8,"slope":1,"ca":null,"thal":3}'
```

Pour ce profil, la probabilité de la classe positive est de **0,03386**. Au seuil de 0,5, la classe prédite est `0`. Les contributions de `thal`, `cp` et `sex` sont les plus fortes en valeur absolue. Leur signe négatif indique qu’elles abaissent la marge du modèle.

![Réponse réelle de Swagger avec la probabilité et les trois facteurs SHAP signés](docs/captures/swagger.png)

`GET /health` indique si le service est prêt et affiche le run chargé. Les 13 champs sont requis. `ca` et `thal` acceptent `null` et sont alors imputés.

## Ce que donne le modèle sur le test

Nous avons utilisé les 303 observations de Cleveland. `num` est ramené à deux classes, `0` en l’absence de maladie détectée et `1` sinon. La séparation est stratifiée avec la graine 42. Le train compte 242 observations et le test 61. Les valeurs d’imputation sont calculées sur le train. [Source et licence du jeu Cleveland](data/raw/README.md)

| Métrique sur les 61 observations de test | Résultat |
|---|---:|
| Exactitude | 90,16 % |
| Précision | 86,67 % |
| Rappel | 92,86 % |
| Spécificité | 87,88 % |
| F1 | 89,66 % |
| ROC-AUC | 0,9600 |
| Average Precision | 0,9560 |

Au seuil de 0,5, le modèle détecte **26 des 28 cas positifs**. Il produit 2 faux négatifs et 4 faux positifs sur cette partition.

![Les sept métriques calculées sur le test et enregistrées dans MLflow](docs/captures/mlflow_metriques.png)

TreeSHAP exprime les contributions en **log-odds**. Leur somme, ajoutée à la valeur de base, reconstitue la marge du modèle. En appliquant la sigmoïde à cette marge, on retrouve la probabilité. Dans le train, `thal`, `ca` et `cp` ont les importances moyennes absolues les plus élevées. [Graphique d’importance globale](docs/captures/global_importance.png)

## Retrouver le modèle et son explainer dans MLflow

Après l’entraînement, lance l’interface depuis la racine du projet :

```bash
mlflow ui --backend-store-uri sqlite:///runtime/mlflow.db --host 127.0.0.1 --port 5000
```

Dans [MLflow](http://127.0.0.1:5000), ouvre l’expérience `cardiac-cleveland` et sélectionne un run. L’onglet **Artifacts** contient `model/`, `explainer/tree_explainer.pkl`, `shap/reference.npz` et `manifest.json`. Le manifeste associe la configuration, la provenance des données et les empreintes des fichiers au run. Dans le registre, le tag `explainer_uri` relie la version du modèle à l’explainer correspondant.

![Version 1 du modèle dans le registre MLflow avec le tag explainer_uri](docs/captures/mlflow_registre.png)

Le TreeExplainer est sérialisé avec `cloudpickle`, car le chemin natif pour `TreeEnsemble` échoue avec les versions utilisées. Au démarrage, le service vérifie les empreintes et recalcule les contributions sur un lot de référence. Les fichiers pickle doivent provenir d’une source de confiance. Pour fixer un run ou une version du modèle, configure `CARDIAC_RUN_ID` ou `CARDIAC_MODEL_VERSION`. [Code de chargement](src/models/bundle.py)

## Observer une dérive

```bash
python -m monitoring.drift_report --scenario stable
python -m monitoring.drift_report --scenario synthetic
```

Le scénario témoin compare 181 observations de référence à 61 observations courantes. Le second repart du même groupe courant et modifie `cp`, `thal`, `exang` et `oldpeak` selon un protocole reproductible. Les deux scénarios utilisent le même modèle et le même explainer.

| Signal | Témoin | Perturbation synthétique |
|---|---:|---:|
| PSI maximal des contributions SHAP | 0,323 (`chol`) | 9,053 (`oldpeak`) |
| Contributions significatives au KS corrigé par Holm | 0 | 5 |
| Variables d’entrée signalées par Evidently | 2 sur 13 | 5 sur 13 |

![Rapport Evidently du scénario synthétique avec cinq variables d’entrée signalées](docs/captures/evidently.png)

Evidently compare les **entrées**. Le PSI et le test de Kolmogorov–Smirnov comparent aussi les **probabilités** et les **contributions SHAP**. Même dans le groupe témoin, quatre variables dépassent le seuil haut du PSI, tandis qu’aucune ne ressort au KS corrigé. Avec de petits effectifs, il faut donc examiner les distributions et les deux indicateurs ensemble. Dans la simulation, les probabilités dérivent également. Mesurer si les explications alertent plus tôt demanderait des données longitudinales labellisées.

Les fichiers JSON, CSV, PNG et HTML sont générés dans `reports/monitoring/`. Pour comparer une cohorte publique ou synthétique issue d’un CSV comportant les 13 champs Cleveland :

```bash
python -m monitoring.drift_report --scenario external --current-csv cohort.csv
```

Si le CSV contient une colonne `target` binaire, le rapport calcule aussi les performances sur cette cohorte.

## Rejouer les tests

```bash
python -m pytest -ra
python -m pytest -q tests/test_shap_consistency.py
```

Les tests réentraînent le modèle dans un espace temporaire. Ils vérifient notamment le classement des variables, l’additivité et la stabilité des explications après rechargement.

## Périmètre du projet

La probabilité concerne la maladie détectée dans le jeu Cleveland. Le prototype est pédagogique et une validation externe serait nécessaire avant tout usage clinique. Les contributions SHAP décrivent le calcul du modèle et l’API ne journalise pas le contenu des requêtes dans MLflow.

Code sous [Apache 2.0](LICENSE). Jeu Cleveland sous [CC BY 4.0](data/raw/LICENSE-CC-BY-4.0.txt).
