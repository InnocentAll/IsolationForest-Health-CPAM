import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import IsolationForest

# Configuration
st.set_page_config(page_title="Audit Intelligent", layout="wide")

st.title("🔍 Système d'Audit de Facturation")
st.markdown("---")

# --- SIDEBAR ---
st.sidebar.header("⚙️ Paramètres")
uploaded_file = st.sidebar.file_uploader("Charger le fichier de données", type="csv")

# Le rôle de ce curseur est de définir la sensibilité de l'IA (le % d'anomalies attendues)
contam = st.sidebar.slider("Sensibilité de détection (%)", 0.5, 10.0, 2.0) / 100

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file, sep=None, engine='python', encoding='latin1')
        
        # Nettoyage financier
        cols_fin = ['rem_mon', 'pre_rem_mon', 'dep_mon']
        for col in cols_fin:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', '.'), errors='coerce').fillna(0)

        t1, t2 = st.tabs(["📊 Analyse Métier", "🤖 Détection IA"])

        # --- ONGLET 1 ---
        with t1:
            st.header("Synthèse des Flux")
            
            k1, k2, k3 = st.columns(3)
            with k1: st.metric("Volume Remboursé", f"{df['rem_mon'].sum():,.2f} €".replace(',', ' '))
            with k2: st.metric("Nombre de Dossiers", f"{len(df):,}")
            with k3: st.metric("Dépassement Moyen", f"{df['dep_mon'].mean():.2f} €")

            st.markdown("---")
            col_l, col_r = st.columns(2)

            with col_l:
                st.subheader("💰 Top 10 des spécialités (Montants)")
                if 'l_exe_spe' in df.columns:
                    top_spe = df.groupby('l_exe_spe')['rem_mon'].sum().sort_values(ascending=True).tail(10).reset_index()
                    fig_bar = px.bar(top_spe, x='rem_mon', y='l_exe_spe', orientation='h', 
                                     color='rem_mon', color_continuous_scale='Blues')
                    st.plotly_chart(fig_bar, use_container_width=True)

            with col_r:
                st.subheader("🏥 Répartition des risques (maladie, maternité, at)")
                if 'l_asu_nat' in df.columns:
                    risk_dist = df.groupby('l_asu_nat')['rem_mon'].sum().reset_index()
                    fig_pie = px.pie(risk_dist, values='rem_mon', names='l_asu_nat', hole=0.5,
                                     color_discrete_sequence=px.colors.qualitative.Safe)
                    st.plotly_chart(fig_pie, use_container_width=True)

        # --- ONGLET 2 ---
        with t2:
            st.header("Verdict du Contrôle Automatique")
            
            features = df.select_dtypes(include=['number']).columns.tolist()
            # Nettoyage des colonnes techniques pour l'IA
            features = [f for f in features if f not in ['anomaly', 'anomaly_score']]

            if len(features) >= 2:
                # Calcul de l'IA (lié au curseur de la sidebar)
                model = IsolationForest(contamination=contam, random_state=42)
                df['anomaly'] = model.fit_predict(df[features])
                df['anomaly_score'] = model.decision_function(df[features])
                
                anomalies = df[df['anomaly'] == -1].sort_values(by='anomaly_score')
                
                st.warning(f"🎯 L'IA a identifié {len(anomalies)} dossiers atypiques (Seuil : {contam*100}%).")
                
                st.subheader("Dossiers à contrôler en priorité")
                st.dataframe(anomalies, use_container_width=True)
                
                csv = anomalies.to_csv(index=False).encode('utf-8')
                st.download_button("📥 Exporter la liste des suspects", csv, "audit_anomalies.csv")
            else:
                st.error("Données insuffisantes pour l'analyse IA.")

    except Exception as e:
        st.error(f"Erreur de lecture : {e}")
else:
    st.info("👋 En attente du fichier pour démarrer l'audit.")