import pandas as pd
import numpy as np

class AuditProcessor:
    def __init__(self):
        self.cols_finance = ['montant_rembourse', 'base_remboursement', 
                             'depassement_honoraire', 'coefficient_acte']

    def clean_financial_data(self, df):
        """Nettoyage des colonnes monétaires (gestion des virgules et points)."""
        for col in self.cols_finance:
            if col in df.columns:
                df[col] = (df[col].astype(str)
                           .str.replace('.', '', regex=False)
                           .str.replace(',', '.', regex=False))
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        return df

    def compute_business_metrics(self, df):
        """Calcul des indicateurs métier (Étape 2 de ta demande)."""
        # A. Longévité vs Périodicité (Exemple avec dates de parution)
        if 'date_debut' in df.columns and 'date_fin' in df.columns:
            df['date_debut'] = pd.to_datetime(df['date_debut'], errors='coerce')
            df['date_fin'] = pd.to_datetime(df['date_fin'], errors='coerce')
            df['longevite_jours'] = (df['date_fin'] - df['date_debut']).dt.days
        
        # B. Création de ratios de performance
        if 'montant_rembourse' in df.columns and 'nb_actes' in df.columns:
            # Éviter la division par zéro
            df['ratio_remboursement'] = df['montant_rembourse'] / df['nb_actes'].replace(0, 1)
            
        return df

    def get_heatmap_data(self, df, col_x='zone_diffusion', col_y='categorie'):
        """Prépare les données pour la Heatmap de cohérence."""
        if col_x in df.columns and col_y in df.columns:
            return pd.crosstab(df[col_x], df[col_y])
        return None