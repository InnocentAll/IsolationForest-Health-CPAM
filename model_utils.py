from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import pandas as pd

def train_isolation_forest(df, features, contamination=0.01):
    """
    Entraîne le modèle et retourne le DataFrame avec les scores.
    """
    # 1. Préparation des données (Scaling indispensable pour PCA/ML)
    X = df[features].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 2. Modélisation
    # Rappel : contamination = % de points que l'on s'attend à voir isolés
    model = IsolationForest(contamination=contamination, 
                            random_state=42, 
                            n_estimators=100)
    
    # predict() renvoie -1 pour les anomalies, 1 pour le normal
    df['anomaly_label'] = model.fit_predict(X_scaled)
    
    # decision_function : score borné. Plus c'est bas (négatif), plus c'est anormal.
    df['anomaly_score'] = model.decision_function(X_scaled)
    
    return df, model

def get_pca_projection(df, features):
    """
    Réduit les données à 2 dimensions pour l'affichage Streamlit.
    """
    X = df[features].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    pca = PCA(n_components=2)
    pca_results = pca.fit_transform(X_scaled)
    
    df['pca_1'] = pca_results[:, 0]
    df['pca_2'] = pca_results[:, 1]
    
    return df