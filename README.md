# Pipeline MLOps explicable pour la prédiction du risque cardiaque

Projet académique sur les données publiques UCI Heart Disease, variante Cleveland. À partir de 13 variables, XGBoost estime la probabilité d'appartenance à la classe correspondant à une maladie détectée dans ce dataset. Cette sortie porte sur le diagnostic enregistré dans Cleveland. Le dataset ne permet pas d’estimer le risque futur ou de valider le modèle en clinique.

La question étudiée est la suivante. **La distribution des contributions SHAP peut-elle signaler un changement dans le comportement observé du modèle avant qu’une dégradation de performance soit visible ?** Avec une version fixe, la dérive SHAP décrit un changement dans la façon dont le modèle contribue aux décisions sur les observations qu’il reçoit. Cette surveillance peut fonctionner avant la disponibilité des labels. L’avance temporelle et la prédiction d’une baisse de performance restent des hypothèses à évaluer sur des cohortes longitudinales labellisées.

## Démarrage en trois commandes

Depuis la racine du projet, utiliser Python 3.12, idéalement dans un environnement virtuel actif.

```bash
python -m pip install -r requirements.txt
python -m src.models.train
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

La documentation interactive est disponible sur [Swagger UI](http://127.0.0.1:8000/docs). La copie publique Cleveland est fournie dans le dépôt. SQLite, les artefacts locaux MLflow et les rapports sont créés à l’exécution. L’installation vérifiée utilise Python 3.12.14. Les versions de NumPy, Pandas, SciPy, scikit-learn, XGBoost CPU, SHAP, MLflow, FastAPI, Pydantic, Evidently, Matplotlib et Pytest figurent dans [requirements.txt](requirements.txt). SQLAlchemy et Alembic sont épinglés pour assurer la compatibilité du backend de MLflow 2.19.

## Architecture

```text
UCI Cleveland → audit → séparation stratifiée → imputation apprise sur le train
                                             → XGBClassifier → évaluation du test
                                             → TreeExplainer → référence + importance globale
                                                             ↓
                                               MLflow Tracking + Model Registry
                                              ↙                  ↓              ↘
                                    API FastAPI            Tests SHAP          Monitoring
                                                        GitHub Actions      PSI / KS / Evidently
```

- `src/data/` valide la copie UCI, sépare les jeux et applique l’imputation.
- `src/models/` entraîne et évalue XGBoost, journalise le run et charge le bundle MLflow. `src/utils/config.py` centralise les paramètres.
- `src/explainability/` calcule, vérifie et résume les contributions locales et globales.
- `app.py` sert les prédictions explicables. `monitoring/drift_report.py` génère les rapports de dérive.
- `tests/` et `.github/workflows/ci.yml` contrôlent les entrées, les sorties et la fidélité du bundle.
- `runtime/` reçoit SQLite et les artefacts MLflow. `reports/` reçoit les exports générés. Les dossiers `data/processed/` et `artifacts/` sont réservés aux exports locaux éventuels. Les matrices de référence et l’explainer sont conservés dans MLflow.

## Dataset et prétraitement

La [copie locale](data/raw/README.md) contient 303 lignes et 14 colonnes. Son SHA-256 est contrôlé à chaque lecture. Les 164 lignes avec `num=0` deviennent la classe 0 et les 139 lignes avec `num` compris entre 1 et 4 deviennent la classe 1. Aucun doublon complet ou de caractéristiques n’a été relevé. Les valeurs `?` correspondent à quatre valeurs manquantes pour `ca` et deux pour `thal`. Toutes les lignes sont conservées. Les dimensions, codes, domaines numériques, types et distributions sont audités.

| Champ | Description et domaine API |
|---|---|
| `age` | Âge en années, entier 18–120 |
| `sex` | Sexe codé dans UCI, 0 ou 1 |
| `cp` | Type de douleur thoracique, 1–4 |
| `trestbps` | Pression artérielle au repos en mmHg, entier 50–300 |
| `chol` | Cholestérol sérique en mg/dL, entier 50–800 |
| `fbs` | Glycémie à jeun supérieure à 120 mg/dL, 0 ou 1 |
| `restecg` | ECG au repos, 0–2 |
| `thalach` | Fréquence cardiaque maximale, entier 30–260 |
| `exang` | Angine induite par l’effort, 0 ou 1 |
| `oldpeak` | Dépression ST induite par l’effort, nombre 0–10 |
| `slope` | Pente du segment ST, 1–3 |
| `ca` | Nombre de vaisseaux principaux, 0–3 ou `null` |
| `thal` | Code du test, 3, 6, 7 ou `null` |

La division 80/20 utilise une stratification et la graine 42. L’imputation utilise le mode des variables catégorielles et la médiane des variables continues, calculés exclusivement sur les 242 lignes du train. Tous les champs sont requis par l’API, avec `null` accepté uniquement pour `ca` et `thal`. Les domaines de validation sont des conventions d’entrée du projet. XGBoost traite les catégories numériques via des coupures sur leurs codes. L’ordre et les regroupements induits peuvent dépendre de ce codage, y compris pour les catégories nominales.

## Évaluation du modèle

Configuration prédéfinie. 120 arbres de profondeur maximale 2, taux d’apprentissage 0,05, sous-échantillonnage de lignes et de colonnes à 0,85, régularisation L2 de 2 et objectif `binary:logistic`. Le seuil par défaut est 0,5, modifiable avec `--threshold`. Toute modification du seuil est journalisée. Le test est isolé de l’entraînement, de l’imputation et du choix du seuil.

Résultats mesurés sur 61 observations de test, seuil 0,5. Run de démonstration `0f8655ba9693451e83d4d29219a839b1`, version Registry 1 dans cet environnement.

| Métrique | Score | Lecture |
|---|---:|---|
| Accuracy | 0,9016 | Proportion de décisions correctes |
| Precision | 0,8667 | Part des positifs prédits qui sont positifs |
| Recall / sensibilité | 0,9286 | Part des positifs détectés, 26 sur 28 |
| Spécificité | 0,8788 | Part des négatifs reconnus, 29 sur 33 |
| F1 | 0,8966 | Moyenne harmonique de précision et rappel |
| ROC-AUC | 0,9600 | Discrimination entre les classes à travers les seuils |
| PR-AUC / Average Precision | 0,9560 | Moyenne pondérée de la précision au fil du rappel |

Matrice de confusion, avec lignes réelles et colonnes prédites dans l’ordre 0, 1. `[[29, 4], [2, 26]]`. Les deux faux négatifs expliquent l’importance du rappel dans un scénario de dépistage. Une seule partition sur un petit dataset donne une estimation incertaine et spécifique à ce protocole. Les courbes ROC, précision-rappel et la matrice de confusion sont dans `reports/evaluation/<run_id>/` et dans les artefacts du run.

## Explications locales et globales

Le `TreeExplainer` de SHAP 0.46.0 utilise `tree_path_dependent` et `model_output="raw"`. La sortie binaire est la marge de la classe 1 en log-odds. La somme des 13 contributions et de la valeur de base reconstitue la marge. Sa sigmoïde reconstitue la probabilité de la classe 1. Une contribution positive augmente la marge et déplace la probabilité vers la classe 1. Une contribution négative a l’effet inverse. Une valeur SHAP de 0,24 est exprimée en log-odds.

L’API classe les facteurs de chaque observation par valeur absolue, conserve les signes et utilise l’ordre des colonnes Cleveland pour les égalités exactes. Le classement global agrège la moyenne de `abs(SHAP)` sur le train. Le CSV global contient aussi moyenne signée, dispersion et quantiles. Pour les ex æquo globaux, les contributions dont l’importance est à moins de `1e-6` du maximum du groupe sont ordonnées selon les colonnes Cleveland. Le run de référence donne `thal`, `ca`, puis `cp` au classement global.

## MLflow et traçabilité

```bash
mlflow ui --backend-store-uri "sqlite:///${PWD}/runtime/mlflow.db" --host 127.0.0.1 --port 5000
```

Dans l’expérience `cardiac-cleveland`, chaque run associe les hyperparamètres, le seuil, l’imputation, les métriques et la provenance du dataset à ces artefacts.

| Chemin dans le run | Contenu |
|---|---|
| `model/` | Flavor officiel MLflow XGBoost, modèle UBJSON et signature |
| `explainer/tree_explainer.pkl` | Objet `TreeExplainer` sérialisé avec `cloudpickle` |
| `shap/reference.npz` | Entrées du train après imputation, contributions originales, base, classement et partitions |
| `shap/global_importance.*` | Résumés tabulaire et graphique de TreeSHAP |
| `mlflow_shap_kernel/` | Exécution complémentaire de `mlflow.shap.log_explanation` sur huit lignes publiques du train, en marge brute |
| `data/dataset.json` | Empreinte, provenance, types, valeurs manquantes et indices des jeux |
| `manifest.json` | Versions, date UTC, configuration et empreintes du modèle, de l’explainer et de la référence |

L’API officielle `mlflow.shap.log_explainer` a été vérifiée contre MLflow 2.19.0. Avec XGBoost 2.1.4 et SHAP 0.46.0, son chemin de sérialisation native échoue car `TreeEnsemble` ne fournit pas `save()`. Le fallback enregistre l’objet complet via `cloudpickle`. Le chargement le récupère via MLflow, vérifie les empreintes, contrôle son type et compare les valeurs à un lot de référence avant de l’utiliser. `mlflow.shap.log_explanation` utilise KernelSHAP. Les analyses, l’API et le monitoring du projet utilisent exclusivement le TreeExplainer versionné. Charger uniquement des artefacts MLflow de confiance, car le format pickle peut exécuter du code au chargement.

Le Registry SQLite est activé par défaut. La version `cardiac-cleveland-xgboost` pointe vers son run et porte le tag `explainer_uri`. Pour un backend sans Registry, entraîner avec `--no-register` et sélectionner les versions via l’identifiant du run. `MLFLOW_TRACKING_URI` et éventuellement `MLFLOW_REGISTRY_URI` configurent un autre backend. Par défaut, l’API charge le run terminé le plus récent marqué `bundle_ready`. Fixer `CARDIAC_RUN_ID` ou `CARDIAC_MODEL_VERSION` pour épingler un bundle.

## API

`GET /health` retourne l’état `ready`, le run et ses versions. `POST /predict` valide les 13 champs, applique l’imputation du run, puis calcule la probabilité de la classe 1 et les contributions TreeSHAP pour la requête. Une requête invalide reçoit 422. Le code 503 indique un bundle indisponible et 500 une erreur d’inférence.

Exemple de requête avec des valeurs fictives.

```bash
curl -sS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"age":55,"sex":0,"cp":2,"trestbps":125,"chol":205,"fbs":0,"restecg":0,"thalach":150,"exang":0,"oldpeak":0.8,"slope":1,"ca":null,"thal":3}'
```

La réponse JSON contient `prediction` (0 ou 1), `risk_probability`, `threshold`, `model_version`, `explainer_version`, `run_id`, `shap_output_space` et `top_factors` (trois objets avec `feature`, `shap_value` et `impact`). Le champ `disclaimer` indique l’usage pédagogique. L’API n’enregistre ni les corps de requête ni les données patient dans MLflow.

## Monitoring

```bash
python -m monitoring.drift_report --scenario stable
python -m monitoring.drift_report --scenario synthetic
python -m monitoring.drift_report --scenario external --current-csv cohort.csv --model-version 1
```

Le scénario de contrôle `stable` compare 181 références à 61 observations tirées d’une partition distincte du train. Les deux cohortes appartiennent au train et servent à une démonstration hors production. Le scénario `synthetic` copie la cohorte courante, force `cp=4`, `thal=7` et `exang=1` sur environ 85 % des lignes selon un tirage déterministe, puis augmente `oldpeak` de 2 avec plafonnement. La référence reste inchangée et le test d’évaluation est exclu des deux scénarios. Le scénario externe attend un CSV avec les 13 en-têtes Cleveland et une colonne facultative `target` déjà binarisée. Utiliser des données publiques ou synthétiques.

- **Data drift** compare les distributions d’entrée après imputation avec Evidently. Le JSON de synthèse fournit séparément les taux de valeurs manquantes avant imputation.
- **Prediction drift** compare les probabilités par PSI et KS, et fournit la fraction de décisions positives au seuil du run.
- **Explanation drift** compare les distributions signées des SHAP par variable. Les mêmes objets modèle et explainer expliquent les deux cohortes. Le lot historique est aussi comparé aux valeurs archivées dans MLflow.

Le PSI utilise jusqu’à dix intervalles quantiles de référence par défaut (configurable via `--bins`), fusionne les bornes dupliquées et couvre les valeurs extrêmes. Pour une distribution constante, des intervalles séparent les valeurs inférieures, égales et supérieures à la constante. Les fréquences sont ramenées à un minimum de `1e-6` puis renormalisées. Seuils conventionnels par défaut de 0,10 et 0,25 pour modéré et important. KS utilise `ks_2samp` et le seuil 0,05 après correction de Holm sur les 13 tests SHAP. Le KS de la probabilité constitue une famille de taille un. Les seuils sont configurables par CLI. L’estimation est sensible aux effectifs et aux classes peu peuplées. Les ex æquo dans les contributions peuvent limiter la calibration des p-values KS. La correction réduit les faux positifs dus aux comparaisons multiples au sein d’une fenêtre.

Chaque dossier de sortie rassemble `report.json`, `shap_drift.csv`, `shap_distributions.png` et les rapports d’entrée HTML/JSON d’Evidently. Le rapport horodate les versions et échantillons, classe les signaux par PSI, fournit les p-values brutes et ajustées, et propose une investigation. Les métriques sur la cohorte courante sont calculées seulement quand des labels sont fournis.

### Résultats de démonstration observés

| Contrôle | Échantillon stable | Perturbation synthétique |
|---|---:|---:|
| PSI maximal parmi les SHAP | 0,323 (`chol`) | 9,053 (`oldpeak`) |
| Variables SHAP significatives au KS/Holm | 0 | 5 (`oldpeak`, `cp`, `exang`, `thal`, `age`) |
| PSI des probabilités | 0,143 | 4,468 |
| Variables d’entrée signalées par Evidently | 2 sur 13 | 5 sur 13 |

Dans le contrôle stable, quatre variables franchissent le seuil haut du PSI. Les différences d’échantillonnage et les faibles effectifs par intervalle suffisent ici à produire des alertes PSI. Le scénario synthétique modifie la distribution des contributions de variables perturbées et de variables liées par les interactions du modèle, comme `age`. En production, des changements de contributions peuvent également se compenser dans la somme, laissant la distribution des scores proche de la référence. L’expérience synthétique présentée fait aussi dériver les scores et ne mesure pas de délai d’avance. Une alerte demande une vérification de la collecte, du codage, du profil des cohortes et de plusieurs fenêtres, puis une validation avec des labels avant toute mise à jour.

## Tests et CI

```bash
python -m pip check
python -m pytest -ra
python -m pytest -q tests/test_shap_consistency.py
```

Pytest entraîne une fois par session sur la copie officielle, avec une base SQLite et des artefacts temporaires. Les contrôles couvrent les métriques, la validation API, les réponses 422/503/500, l’imputation, l’additivité, les contributions archivées (`atol=1e-6`, `rtol=1e-5`), les importances, le classement de référence et le rejet d’artefacts absents ou altérés. Les tests de monitoring exécutent réellement les scénarios stable, synthétique et externe et vérifient les rapports Evidently. GitHub Actions exécute ces contrôles à chaque push et pull request avec Python 3.12, sans serveur ni données externes à fournir.

## Confidentialité, biais et responsabilités

Ce prototype est pédagogique et dépourvu de validation clinique. La décision médicale relève d’un professionnel de santé. Cleveland est une petite cohorte historique. Le codage du sexe, la sélection des patients, les pratiques de collecte et les populations sous-représentées limitent la généralisation et peuvent introduire des biais. La calibration et l’équité par sous-groupe n’ont pas fait l’objet d’une validation clinique.

SHAP décrit des contributions du modèle. Les variables corrélées et les hypothèses de l’explainer peuvent modifier l’attribution. Une attribution n’établit aucune relation causale. Pour toute adaptation à un environnement réglementé, les exigences de confidentialité, de sécurisation des transferts, d’autorisation d’accès, de conservation et de journalisation doivent être définies avec les responsables du traitement. Les run IDs, empreintes et versions permettent de tracer les calculs sans identifiant patient.

Code sous [Apache 2.0](LICENSE). Jeu public Cleveland sous [CC BY 4.0](data/raw/LICENSE-CC-BY-4.0.txt).
