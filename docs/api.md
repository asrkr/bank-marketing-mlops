# API de prédiction (TP5)

## Résultats

Le modèle `@champion` du registre MLflow (version 2, HistGradientBoosting, seuil 0.1) est exporté dans `modele/` par `export.py`, puis servi par une API FastAPI (`api.py`).

| Requête | Code | Réponse |
|---|---:|---|
| `GET /health` | 200 | `{"statut": "ok", "version_modele": "2"}` |
| `POST /predict` (premier client de `bank-full.csv`) | 200 | `{"probabilite": 0.033, "appeler": false, "seuil": 0.1, "version_modele": "2"}` |
| `POST /predict` avec `"job": "pilote"` | 422 | `literal_error` sur `["body", "job"]` : la valeur doit faire partie de la liste des métiers connus |

Le PDF annonce 0.034 pour le premier client. Nous obtenons 0.033 car notre version 2 a été entraînée sur notre machine. La décision reste la même : ne pas appeler ce client.

Les 6 tests de `tests/test_api.py` passent, en local comme dans la CI.

### Q1 - Pourquoi charger le modèle dans `lifespan`, et pas au début de `predict` ?

`lifespan` s'exécute une seule fois, au démarrage du serveur. Le modèle est lu sur le disque et désérialisé par skops à ce moment-là, puis gardé en mémoire pour toutes les requêtes.

Si on le chargeait au début de `predict`, chaque requête relirait `model.skops` et `info.json`. Le temps de réponse augmenterait fortement, alors que l'objectif est de répondre en quelques millisecondes.

Ce choix a un autre avantage : si le modèle est absent ou illisible, le serveur échoue dès le démarrage, au lieu de renvoyer des erreurs à chaque requête une fois en production.

### Q2 - Pour `"job": "pilote"`, l'API répond 422. Le pipeline, lui, aurait donné une probabilité. Pourquoi l'erreur est-elle préférable ?

Le `OneHotEncoder` du pipeline ignore les catégories qu'il n'a jamais vues. Avec `"pilote"`, le modèle aurait donc calculé une probabilité comme si le client n'avait aucun métier, sans prévenir personne. Le conseiller aurait reçu une réponse d'apparence normale, mais fausse.

Le schéma Pydantic `Client` sert de contrat d'entrée : il refuse la requête avant qu'elle atteigne le modèle. Le message d'erreur indique le champ en cause (`job`), la valeur reçue (`pilote`) et les valeurs acceptées. Le problème est visible tout de suite, et l'application qui appelle l'API peut le corriger.

Une erreur claire vaut mieux qu'une prédiction fausse silencieuse.

### Q3 - Pourquoi `test_api.py` peut-il tourner dans la CI, alors que le registre MLflow n'y est pas ?

Les tests n'utilisent ni le registre (`mlflow.db`, `mlruns/`), ni le dossier `modele/`, ni `data/bank-full.csv`. Tous sont ignorés par Git et absents de la machine de la CI.

La fixture `client` entraîne un petit modèle sur l'échantillon `tests/data/bank_sample.csv`, qui est commité dans le dépôt. Elle l'enregistre au même format que le vrai (`model.skops` et `info.json`) dans un dossier temporaire, puis fait pointer l'API vers ce dossier (`api.DOSSIER = dossier`).

L'API ne dépend que de ces deux fichiers, et pas de MLflow : c'est justement le rôle d'`export.py`. Les tests vérifient donc le comportement de l'API (routes, codes de réponse, validation des entrées) sans avoir besoin du vrai modèle.

## Gunicorn (TP5 partie 2)

Gunicorn lance l'API avec plusieurs workers (`-k uvicorn.workers.UvicornWorker`). En tuant un worker (`kill 31140`), le maître l'a remplacé en 2 secondes par un nouveau (pid 31190), et `/health` a continué de répondre `{"statut":"ok"}`.

### Q1 - Avec `-w 4`, combien de copies du modèle sont en mémoire ? Que se passerait-il avec un modèle de 2 Go ?

Quatre copies : chaque worker est un processus Python complet, qui charge son propre modèle dans `lifespan` (on voit quatre fois `Application startup complete` dans le journal).

Avec un modèle de 2 Go, il faudrait environ 8 Go de mémoire rien que pour les modèles, sans compter Python et les bibliothèques. Sur un ordinateur portable, la machine risquerait de manquer de mémoire : elle ralentirait fortement, ou le système tuerait des workers. Plus le modèle est gros, moins on peut lancer de workers. Il faut alors choisir leur nombre selon la mémoire disponible, et pas seulement selon les cœurs.

### Q2 - La règle courante dit « 2 × cœurs + 1 workers ». Combien pour notre machine ?

`os.cpu_count()` renvoie 8 sur notre Mac : 2 × 8 + 1 = **17 workers**.

Avec notre modèle, qui est léger, c'est possible. Mais cette règle suppose que la mémoire suffit : avec un gros modèle, la limite viendrait de la mémoire (voir Q1), pas du processeur.
