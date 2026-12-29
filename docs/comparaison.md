# Comparaison des modèles et normalisations

## 1. Résultats de la validation croisée

La recherche des meilleurs hyperparamètres est effectuée sur le jeu
d'entraînement avec GridSearchCV, une validation croisée stratifiée
à 3 folds et la PR AUC comme métrique.

| Modèle | StandardScaler | RobustScaler | MinMaxScaler |
| --- | ---: | ---: | ---: |
| Logistic Regression | 0.3896 | 0.3897 | 0.3896 |
| HistGradientBoosting | **0.4278** | **0.4278** | **0.4278** |
| Random Forest | 0.4176 | 0.4175 | 0.4176 |
| KNN | 0.3318 | 0.3173 | 0.3449 |

## 2. Meilleurs hyperparamètres

Les meilleurs hyperparamètres obtenus sont identiques pour les trois normalisations.

| Modèle | Meilleurs hyperparamètres |
| --- | --- |
| Logistic Regression | `C=1.0` |
| HistGradientBoosting | `learning_rate=0.05`, `max_depth=None` |
| Random Forest | `max_depth=None`, `min_samples_leaf=5` |
| KNN | `n_neighbors=100` |

## 3. Analyse des résultats

### Q1 - Quel modèle la normalisation ne change pas ? Pourquoi (seuils, poids, distances) ?

HistGradientBoosting obtient exactement la même PR AUC (0.4278) pour les trois normalisations. RandomForest présente également des variations négligeables.

Ces deux modèles reposent sur des arbres de décision qui utilisent des seuils de séparation. La normalisation ne modifie pas l'ordre des valeurs d'une variable.

La régression logistique est théoriquement sensible à la normalisation, car celle-ci influence l'optimisation et la régularisation des poids. Cependant, les meilleurs scores obtenus sont quasiment identiques ici.

KNN est le modèle le plus sensible à la normalisation, avec une PR AUC allant de 0.3173 à 0.3449. En effet, il utilise les distances entre les observations pour déterminer les plus proches voisins.

### Q2 - Pourquoi KNN est-il le moins bon avec RobustScaler ?

L'analyse de `pdays` avec `describe()` sur le jeu d'entraînement donne les résultats suivants :

- Q1 = -1
- Médiane = -1
- Q3 = -1
- Maximum = 871

L'écart interquartile est donc nul (Q3 - Q1 = 0).

Pour éviter une division par zéro, RobustScaler utilise un facteur d'échelle égal à 1. La valeur maximale après transformation est donc de 872, contre environ 8.28 avec StandardScaler et 1 avec MinMaxScaler.

La variable `pdays` peut ainsi dominer le calcul des distances de KNN, ce qui explique ses moins bonnes performances avec RobustScaler (0.3173 contre 0.3449 avec MinMaxScaler).

### Q3 - En standard, le meilleur k de KNN est 100, le bord de la grille. Que faire ?

Il faut élargir la grille de recherche en ajoutant des valeurs supérieures à 100, par exemple 150, 200 et 300.

En effet, la PR AUC augmente avec le nombre de voisins testés :

- k = 25 : 0.3086
- k = 50 : 0.3267
- k = 100 : 0.3318

Il est donc possible qu'une valeur supérieure à 100 donne de meilleures performances. Il faut le vérifier par validation croisée sur le jeu d'entraînement.

### Q4 - Pourquoi chercher sur le train seulement, jamais sur la validation ni le test ?

La recherche d'hyperparamètres doit être réalisée uniquement sur le jeu d'entraînement pour éviter de biaiser l'évaluation.

Le jeu de validation est réservé au choix du modèle et du seuil de décision en fonction du coût métier.

Le jeu de test est conservé pour l'évaluation finale du modèle sur des données qui n'ont participé ni à son entraînement ni à sa sélection.

## Comparaison et sélection du modèle

| Rang | Modèle | `cout_val` (€) |
| :--- | :--- | :---: |
| 1 | **HistGradientBoosting (`hgb`)** | **28 800 €** |
| 2 | Random Forest (`rf`) | 29 655 € |
| 3 | Régression Logistique (`logreg`) | 32 165 € |
| 4 | K-Nearest Neighbors (`knn`) | 32 290 € |

### 1. Quel modèle choisissez-vous, et pourquoi ?

Je choisis le modèle **HistGradientBoosting (`hgb`)** pour les raisons suivantes :
* **Meilleure performance métier :** C'est le modèle qui minimise le coût métier sur le jeu de validation (`28 800 €`), générant une économie de `855 €` par rapport au deuxième meilleur modèle (`rf` à `29 655 €`) et de plus de `3 300 €` par rapport aux modèles linéaires ou par plus proches voisins (`logreg` et `knn`).
* **Adéquation aux données tabulaires :** Les algorithmes de gradient boosting sur histogrammes capturent efficacement les interactions non linéaires entre les variables (comme l'historique des contacts, l'âge ou le mois de campagne) tout en restant rapides à entraîner et à déployer en production.

### 2. Pourquoi choisir sur `cout_val` et pas sur `cout_test` ?

Il est impératif de sélectionner le modèle et son seuil de décision uniquement sur le jeu de validation (`cout_val`) afin d'**éviter la fuite de données (*data leakage*) et le surapprentissage sur le jeu de test** :
* **Préserver l'impartialité de l'évaluation finale :** Si l'on utilise `cout_test` pour comparer les modèles et choisir le gagnant, le jeu de test participe indirectement au processus de décision (modélisation). Son score devient alors optimiste et biaisé.
* **Mesurer la vraie capacité de généralisation :** Le jeu de test (`cout_test`) doit rester un « coffre-fort » ouvert une seule fois à la toute fin, uniquement sur le modèle retenu (`hgb`), pour obtenir une estimation honnête et non biaisée de ses performances réelles en production sur des clients jamais vus.

## Registre de modèles MLflow

Les quatre modèles sont entraînés avec StandardScaler et inscrits dans le registre MLflow sous le nom `bank-marketing`.

| Version | Modèle | Seuil | `cout_val` (€) | Alias |
| ---: | --- | ---: | ---: | --- |
| 1 | Logistic Regression | 0.10 | 32 185 | |
| 2 | HistGradientBoosting | 0.10 | **28 395** | `@champion` |
| 3 | Random Forest | 0.10 | 29 685 | `@challenger` |
| 4 | KNN | 0.10 | 32 620 | |

Les coûts obtenus diffèrent légèrement de ceux du TP3, mais le classement des modèles reste identique.

Le changement de modèle via `models:/bank-marketing@champion` donne une probabilité de souscription de 0.03313 (environ 3.31 %) pour le premier client du dataset.

### Q1 - Pourquoi l'API de la séance 5 chargera-t-elle @champion, et non version 2 ?

L'alias `@champion` permet de dissocier le code de l'API de la version du modèle utilisée en production.

Lorsqu'un meilleur modèle est sélectionné, il suffit de déplacer l'alias vers sa version dans le registre MLflow, sans modifier le code de chargement de l'API.

Cela facilite également le retour à une version précédente en cas de problème.

### Q2 - Pourquoi le challenger doit-il être un autre type de modèle ?

Deux modèles reposant sur le même algorithme peuvent présenter des faiblesses similaires.

Choisir un challenger d'un autre type permet de disposer d'une approche alternative si les performances du champion se dégradent.

Dans notre cas, HistGradientBoosting est le champion et Random Forest est le challenger.

## Dérive et réentraînement continu (CT)

### Résultats de la détection de dérive

Les 30 000 premiers clients constituent l'historique de référence. Les clients suivants sont répartis en trois lots dont les distributions sont comparées à celle de l'historique.

| Lot | PSI age | PSI balance | PSI campaign | Dérive |
|---|---|---|---|---|
| 1 | 0.083 | 0.066 | 0.077 | Non |
| 2 | 0.116 | 0.031 | 0.056 | Non |
| 3 | 0.346 | 0.353 | 0.281 | Oui |

Seul le troisième lot présente une dérive.

### Résultats du réentraînement

| Indicateur | Résultat |
|---|---:|
| Coût de l'ancien modèle | 43 100 € |
| Coût du nouveau modèle | 17 140 € |
| Économie réalisée | 25 960 € |
| Réduction du coût | 60.23 % |

Le nouveau modèle est enregistré dans MLflow en version 5 et reçoit l'alias `@champion`.

### Q1 - Le PSI de month vaut plus de 10 sur chaque lot. Pourquoi l'avoir exclu ?

La variable `month` présente naturellement des variations saisonnières. Les lots étant constitués dans l'ordre chronologique, ils ne couvrent pas nécessairement les mêmes mois que l'historique.

Inclure cette variable dans la détection de dérive risquerait donc de déclencher des réentraînements inutiles à chaque changement de période.

### Q2 - Quelle règle du contrat est violée par lot_3 ? Est-ce une erreur dans les données ou une dérive ?

Dans notre implémentation, le contrat de données accepte le troisième lot. Il vérifie notamment les types, les valeurs autorisées et les intervalles des variables, mais ne comporte pas de contrainte sur la proportion de souscriptions.

Le taux de souscription du troisième lot atteint 45.92 %, contre environ 11.7 % sur l'ensemble du dataset.

Cette variation traduit un changement de distribution de la cible, et non nécessairement une erreur dans les données.

Le sujet s'attendait à ce que le contrat refuse `lot_3`. Nous l'avons vérifié : `validate_bank_data` accepte ce lot, car notre contrat est plus tolérant (âge entre 18 et 100, `campaign` jusqu'à 100) et ne contrôle pas la répartition de la cible. Un contrat vérifie que les données sont *valides*, pas qu'elles ressemblent à l'historique : c'est le rôle du PSI. Pour bloquer ce type de changement dès le chargement, il faudrait ajouter une règle, par exemple sur le taux de `yes`.

### Q3 - Pourquoi ne pas juger le nouveau modèle sur tout lot_3 ?

Une moitié du troisième lot est utilisée pour entraîner le nouveau modèle. 

L'évaluer sur la totalité du lot reviendrait donc à mesurer en partie ses performances sur des données déjà vues pendant l'entraînement, ce qui biaiserait la comparaison.

L'autre moitié est réservée à l'évaluation commune des deux modèles afin de garantir une comparaison équitable.

### Q4 - Que compare-t-on, et quand y a-t-il dérive ?

Le PSI (Population Stability Index) mesure l'écart entre la distribution d'une variable dans l'historique et celle du dernier lot reçu.

On surveille les variables `age`, `balance` et `campaign`. Une dérive est détectée dès que le PSI d'au moins une de ces variables dépasse le seuil de 0.2.

Dans notre expérience, seul le troisième lot déclenche cette détection.

### Q5 - Quels modèles compare-t-on, sur quels clients, et quand le nouveau devient-il @champion ?

On entraîne deux modèles HistGradientBoosting :

- L'ancien modèle apprend uniquement sur les 30 000 clients de l'historique.
- Le nouveau modèle apprend sur l'historique, les deux premiers lots et une moitié du troisième lot.

Les deux modèles sont évalués sur l'autre moitié du troisième lot, avec le même seuil de décision de 0.1

Le nouveau modèle reçoit l'alias `@champion` uniquement si son coût métier est strictement inférieur à celui de l'ancien modèle. Dans le cas contraire, il reçoit l'alias `@challenger`.

### Q6 - Le modèle réentraîné a-t-il les mêmes hyperparamètres que le champion du TP3 ? Faut-il refaire la recherche à chaque entraînement ?

Non. Le champion du TP3 utilisait les hyperparamètres sélectionnés par GridSearchCV, notamment un `learning_rate` de 0.05.

Le réentraînement utilise directement `build_pipeline("hgb")`, sans transmettre les hyperparamètres optimisés. Il utilise donc les paramètres par défaut du pipeline.

Il n'est pas nécessaire de refaire systématiquement une recherche d'hyperparamètres à chaque réentraînement, car celle-ci représente un coût de calcul supplémentaire.

Cependant, une dérive importante ou une dégradation persistante des performances peut justifier une nouvelle optimisation.
