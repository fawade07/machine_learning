import streamlit as st
import joblib
import numpy as np
import pandas as pd
from PIL import Image
import warnings
from sklearn.exceptions import InconsistentVersionWarning

# Désactivation des warnings
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Configuration de la page
st.set_page_config(
    page_title="Prédiction Météo Sénégalaise",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===== CSS PERSONNALISÉ =====
st.markdown("""
<style>
    * {
        margin: 0;
        padding: 0;
        box-sizing: border-box;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    .main {
        background-color: #f5f7fa;
    }
    
    .main .block-container {
        padding-top: 1rem;
        max-width: 1200px;
    }
    
    .image-container {
        width: 100%;
        max-height: 200px;
        overflow: hidden;
        display: flex;
        justify-content: center;
        margin-bottom: 1.5rem;
    }
    
    .image-container img {
        object-fit: contain;
        max-height: 200px;
        border-radius: 8px;
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e3c72, #2a5298) !important;
        padding: 1.5rem !important;
    }
    
    .sidebar-title {
        color: white !important;
        font-size: 1.3rem !important;
        margin-bottom: 1.2rem !important;
        text-align: center;
        font-weight: 600;
    }
    
    .stSlider, .stNumberInput {
        background-color: rgba(255,255,255,0.95) !important;
        border-radius: 8px !important;
        padding: 10px !important;
    }
    
    .stSlider label, .stNumberInput label {
        font-weight: 500 !important;
        color: #333 !important;
        font-size: 14px !important;
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #1e3c72, #2a5298) !important;
        color: white !important;
        border-radius: 8px !important;
        padding: 10px 20px !important;
        font-size: 14px !important;
        width: 100%;
        margin: 1rem 0;
    }
    
    .stMetric {
        background: white !important;
        border-radius: 10px !important;
        padding: 1.2rem !important;
    }
    
    footer {
        text-align: center;
        padding: 1rem;
        margin-top: 1rem;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

# Chargement des artefacts
@st.cache_resource
def load_artefacts():
    try:
        model = joblib.load('model_KNN.pkl')
        scaler = joblib.load('model_scaler_KNN.pkl')
        
        if not hasattr(model, 'predict_proba'):
            st.error("Modèle invalide - méthode predict_proba manquante")
            st.stop()
            
        return model, scaler
    except Exception as e:
        st.error(f"ERREUR de chargement : {str(e)}\n\nVérifiez que :\n1. Les fichiers .pkl existent\n2. Ils sont dans le bon dossier\n3. Les versions de scikit-learn sont compatibles")
        st.stop()

model, scaler = load_artefacts()

# Affichage de l'image
try:
    image = Image.open('imdiourbel.png')
    st.image(image.resize((840, 300), Image.LANCZOS))
except FileNotFoundError:
    st.warning("Image non trouvée")

# Sidebar avec paramètres météo dans l'ordre spécifié
with st.sidebar:
    st.markdown("<h2 class='sidebar-title'>Paramètres Météo</h2>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        Humidite = st.number_input("Humidité (%)", 0, 100, 60)
        SLP = st.number_input("Pression (hPa)", 900.0, 1100.0, 1013.0)
        T = st.number_input("Température (T)", -10.0, 50.0, 25.0)
        T_mini = st.number_input("Temp min (T_mini)", -15.0, 40.0, 20.0)
        Vi_moyen = st.number_input("Vent moyen (km/h)", 0.0, 100.0, 15.0)
    
    with col2:
        VM = st.number_input("Vent max (km/h)", 0.0, 150.0, 25.0)
        T_maxi = st.number_input("Temp max (T_maxi)", -5.0, 55.0, 30.0)
        Precipitation = st.number_input("Précipitation (mm)", 0.0, 300.0, 0.0)
        V = st.number_input("Direction vent (°)", 0, 360, 180)
# Fonction de prédiction avec ordre exact comme spécifié
def predict():
    try:
        # Ordre exact: Humidité, SLP, T, T_mini, Vi_moyen, VM, T_maxi, Precipitation, V
        features = np.array([[
            Humidite, SLP, T, T_mini, Vi_moyen, 
            VM, T_maxi, Precipitation, V
        ]])
        
        # Debug
        st.session_state['features'] = features
        st.session_state['feature_names'] = [
            "Humidité", "SLP", "T", "T_mini", "Vi_moyen", 
            "VM", "T_maxi", "Precipitation", "V"
        ]
        
        features_scaled = scaler.transform(features)
        proba = model.predict_proba(features_scaled)[0]
        prediction = 1 if proba[1] > 0.3 else 0
        
        return prediction, proba
        
    except Exception as e:
        st.error(f"Erreur: {str(e)}")
        return None, [0.5, 0.5]

# Bouton de prédiction
if st.button("Prédire la probabilité de pluie"):
    prediction, proba = predict()
    
    if prediction is not None:
        col1, col2 = st.columns(2)
        
        with col1:
            risk_level = "Très élevée" if proba[1] > 0.7 else \
                        "Élevée" if proba[1] > 0.5 else \
                        "Modérée" if proba[1] > 0.3 else "Faible"
            
            st.metric("Probabilité de pluie", 
                     f"{proba[1]*100:.1f}%",
                     delta=risk_level,
                     delta_color="inverse")
            
            if prediction == 1:
                st.error("☔ PLUIE OU BRUME ATTENDUE")
                st.write("Conditions favorables :")
                st.write(f"- Humidité: {Humidite}%")
                st.write(f"- Précipitations: {Precipitation}mm")
                st.write(f"- Température: {T}°C")
            else:
                st.success("☀️ PAS DE PLUIE")
                st.write("Conditions actuelles :")
                st.write(f"- Humidité: {Humidite}%")
                st.write(f"- Précipitations: {Precipitation}mm")
                st.write(f"- Température: {T}°C")
        
        with col2:
            prob_df = pd.DataFrame({
                'Situation': ['Pas de pluie', 'Pluie ou brume'],
                'Probabilité': proba
            })
            st.bar_chart(prob_df.set_index('Situation'), use_container_width=True, color=['#FF5733'])

# Section debug
with st.expander("🔍 Diagnostics techniques"):
    if 'features' in st.session_state:
        st.write("**Features utilisées:**")
        st.dataframe(pd.DataFrame(
            st.session_state['features'],
            columns=st.session_state['feature_names']
        ))
    
    st.write("**Configuration du modèle:**")
    st.write(f"- Classes: {model.classes_}")
    if hasattr(model, 'n_neighbors'):
        st.write(f"- Nombre de voisins: {model.n_neighbors}")
    st.write(f"- Paramètres: {model.get_params()}")

# Pied de page
st.markdown("""
<footer>
    <p>Application développée par Groupe 6</p>
    <p>© 2025 Modèle météorologique Sénégal</p>
</footer>
""", unsafe_allow_html=True)