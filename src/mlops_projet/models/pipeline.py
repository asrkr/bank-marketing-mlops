from sklearn.compose import ColumnTransformer # une préparation par groupe de colonnes
from sklearn.ensemble import HistGradientBoostingClassifier # (+ rf, à ajouter)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold # plis pour le TargetEncoder
from sklearn.pipeline import Pipeline # enchaîne préparation puis modèle
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.preprocessing import RobustScaler, MinMaxScaler# à ajouter : RobustScaler et MinMaxScaler (sklearn.preprocessing)
from sklearn.neighbors import KNeighborsClassifier# à ajouter : KNeighborsClassifier, dans sklearn.neighbors (knn)
from sklearn.ensemble import RandomForestClassifier


# les 19 colonnes de build_features, chacune dans UN groupe ; pour voir leur type :
#print(build_features(load_bank_data().head()).dtypes)
NUMERIQUES = [
    "age",
    "balance",
    "day",
    "campaign",
    "pdays",
    "previous",
    "deja_contacte",
    "solde_negatif",
    "nb_contacts_total",
    "a_un_credit",
]
CATEGORIELLES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "poutcome",
    "tranche_age",
]
TAUX_MOIS = ["month"] # le mois → son taux de « oui » (taux_mois, séance 2)
MODELES = ["logreg", "hgb", "rf", "knn"] # à compléter : "rf", "knn"
SCALERS = {"standard": StandardScaler,"robust": RobustScaler,"minmax": MinMaxScaler,} # à compléter : "robust", "minmax"


def build_preprocessing(scaler: str = "standard") -> ColumnTransformer:
    """Préparation des colonnes : apprise sur le train seulement (au fit)."""
    if scaler not in SCALERS: # normalisation inconnue → on refuse
        raise ValueError(f"Normalisation inconnue : {scaler}")
    plis = StratifiedKFold(5, shuffle=True, random_state=42) # mêmes plis à chaque fit
    return ColumnTransformer([
        ("numeriques", SCALERS[scaler](), NUMERIQUES), # () crée l'objet
        ("categorielles", OneHotEncoder(handle_unknown="ignore", sparse_output=False), # 0/1, et une
        CATEGORIELLES), # catégorie jamais vue ne plante pas
        ("taux_mois", TargetEncoder(cv=plis), TAUX_MOIS), # appris sans fuite
    ])

def build_pipeline(model: str = "logreg", scaler: str = "standard",
    **params) -> Pipeline: # params = hyperparamètres du modèle
    if model == "logreg":
        classifier = LogisticRegression(max_iter=1000, **params) # linéaire
    elif model == "hgb":
        classifier = HistGradientBoostingClassifier(random_state=42, **params)
    # à compléter : "rf" → RandomForestClassifier(n_estimators=200,
    # min_samples_leaf=5, random_state=42, n_jobs=-1, **params)
    elif model == "rf":
        classifier = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1, **params)
    # à compléter : "knn" → KNeighborsClassifier(n_neighbors=50, **params)
    elif model == "knn":
        classifier = KNeighborsClassifier(n_neighbors=50, **params)
    else:
        raise ValueError(f"Modèle inconnu : {model}") # autre nom → erreur claire
    return Pipeline([("preparation", build_preprocessing(scaler)), # 1 : préparer
    ("modele", classifier)]) # 2 : prédire
