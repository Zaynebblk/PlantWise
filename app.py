import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- 1. CONFIGURATION ---
st.set_page_config(page_title="PlantWise Dashboard", page_icon="🌱", layout="wide")

# --- 2. STYLE CSS AVANCÉ ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');
    
    html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
    .stApp { background-color: #f8faf8; }
    
    /* --- BARRE LATÉRALE ÉLARGIE --- */
    section[data-testid="stSidebar"] {
        width: 380px !important; /* ICI : J'ai élargi la barre à 380px */
        background-color: #FFFFFF;
        border-right: 1px solid #E8F5E9;
    }
    
    /* Bannière de titre */
    .main-header {
        background: linear-gradient(90deg, #1e5128, #4e944f);
        padding: 20px;
        border-radius: 15px;
        color: white;
        margin-bottom: 25px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }

    /* Style des Metrics (Les petits chiffres à droite) */
    div[data-testid="stMetric"] {
        background-color: white;
        padding: 10px;
        border-radius: 10px;
        border: 1px solid #E0E0E0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.8rem !important;
        color: #666;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.2rem !important;
        color: #2E7D32;
    }

    /* Carte de Résultat */
    .res-card {
        background: white;
        border-left: 8px solid #4CAF50;
        padding: 30px;
        border-radius: 15px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.05);
        margin-top: 20px;
    }
    
    .stButton>button {
        background-color: #1e5128;
        color: white;
        border-radius: 30px;
        padding: 15px;
        font-weight: 600;
        transition: 0.3s;
    }
    .stButton>button:hover { background-color: #4CAF50; border: none; transform: scale(1.02); }
    </style>
""", unsafe_allow_html=True)

# --- 3. CHARGEMENT DU MODÈLE ---
try:
    model = pickle.load(open('plantwise_model.pkl', 'rb'))
except FileNotFoundError:
    st.error("Modèle introuvable. Exécutez train_model.py d'abord.")
    st.stop()

# --- 4. SIDEBAR ---
with st.sidebar:
    st.image("PlantWise.png", width=250) # J'ai aussi légèrement agrandi l'image pour aller avec la largeur
    st.title("Configuration")
    st.write("Ajustez les paramètres de votre champ :")
    st.markdown("---")
    
    st.subheader("🧪 Analyse du Sol")
    N = st.slider("Azote (N)", 0, 150, 50)
    P = st.slider("Phosphore (P)", 0, 150, 50)
    K = st.slider("Potassium (K)", 0, 210, 50)
    ph = st.slider("Niveau de pH", 0.0, 14.0, 6.5, 0.1)
    
    st.subheader("🌦️ Météo")
    temperature = st.slider("Température (°C)", -10.0, 60.0, 25.0)
    humidity = st.slider("Humidité (%)", 0.0, 100.0, 70.0)
    rainfall = st.slider("Pluie (mm)", 0.0, 300.0, 100.0)

# --- 5. PAGE PRINCIPALE ---
st.markdown('<div class="main-header"><h1>PlantWise : Intelligence Agronomique</h1><p>Optimisation du rendement par Machine Learning</p></div>', unsafe_allow_html=True)

col_left, col_right = st.columns([1.5, 1])

with col_left:
    st.subheader("Analyse en temps réel")
    st.info("Ajustez les curseurs à gauche pour simuler les conditions de votre parcelle.")
    
    if st.button("GÉNÉRER LA RECOMMANDATION"):
        # Prediction
        data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        pred = model.predict(data)[0]
        
        st.markdown(f"""
            <div class="res-card">
                <p style="color: #666; margin: 0;">CULTURE RECOMMANDÉE</p>
                <h1 style="color: #1e5128; font-size: 50px; margin: 0;">{pred.upper()}</h1>
                <hr>
                <p style="font-size: 0.9rem;">Cette recommandation est basée sur une précision de modèle Random Forest entraîné sur votre dataset.</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Conseils dynamiques
        st.write("### 💡 Conseils d'expert")
        if ph < 5.5: st.warning("Votre sol est acide. Prévoyez un amendement calcaire pour le " + pred)
        if rainfall < 60: st.error("Besoin critique d'irrigation pour cette culture dans vos conditions actuelles.")
        if N > 100: st.success("Teneur en Azote idéale pour une croissance rapide.")

with col_right:
    st.markdown("### Synthèse des Données")
    
    # 1. Affichage des 7 paramètres sous forme de Metrics (Tableau de bord)
    st.caption("Paramètres Environnementaux")
    m1, m2, m3 = st.columns(3)
    m1.metric("Température", f"{temperature}°", "C")
    m2.metric("Humidité", f"{humidity}%", "")
    m3.metric("Pluie", f"{int(rainfall)}", "mm")
    
    st.caption("Composition du Sol")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("N", N)
    s2.metric("P", P)
    s3.metric("K", K)
    s4.metric("pH", ph)

    st.divider()

    # 2. Graphique en DONUT (Plus joli que les barres)
    st.markdown("**Équilibre N-P-K :**")
    
    # Création du graphique avec Matplotlib pour un contrôle total du design
    labels = ['Azote (N)', 'Phosphore (P)', 'Potassium (K)']
    sizes = [N, P, K]
    colors = ['#4CAF50', '#81C784', '#C8E6C9'] # Palette de verts
    
    # Vérification pour éviter un graphique vide si tout est à 0
    if sum(sizes) == 0:
        sizes = [1, 1, 1] # Valeurs par défaut pour afficher quelque chose
        
    fig, ax = plt.subplots(figsize=(4, 3))
    fig.patch.set_alpha(0) # Fond transparent
    
    # Création du donut
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, autopct='%1.1f%%', 
                                      startangle=90, colors=colors, pctdistance=0.85,
                                      textprops={'fontsize': 8, 'color': '#333'})
    
    # Cercle blanc au milieu pour faire l'effet "Donut"
    centre_circle = plt.Circle((0,0),0.70,fc='white')
    fig.gca().add_artist(centre_circle)
    
    ax.axis('equal')  
    st.pyplot(fig)