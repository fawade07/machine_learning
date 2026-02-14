#!/usr/bin/env python
# coding: utf-8

# 1) Définition du Problème
# Contexte :
# La région de Diourbel, située au Sénégal, a une économie fortement dépendante de l'agriculture et de l'élevage.
# Ces activités sont très sensibles aux conditions météorologiques, en particulier aux précipitations. 
# Une prévision précise de la pluie peut aider les agriculteurs, les éleveurs et les décideurs publics à mieux planifier 
# leurs activités, optimiser l'utilisation des ressources en eau et anticiper les risques de sécheresse ou d'inondation.
# 
# Problème :
# Actuellement, les prévisions météorologiques dans la région de Diourbel peuvent manquer de précision ou ne pas être
# facilement accessibles aux populations locales. 
# 
# 
# 2) Définition de l'Objectif Global et des Objectifs Spécifiques
# Objectif Global (But Principal) :
# Développer un modèle de prédiction fiable et interprétable capable de déterminer s'il va pleuvoir ou non dans la région de Diourbel dans un horizon temporel donné (ex : 24h à l'avance), afin d'aider les agriculteurs, les éleveurs et les planificateurs locaux à prendre des décisions éclairées.
# 
# Objectifs Spécifiques (Sous-Objectifs Mesurables) :
#  a- Collecte et Préparation des Données
#     Identifier et rassembler des données météorologiques historiques pertinentes pour Diourbel (température, humidité, pression, vent, précipitations, etc.).
#     Nettoyer les données (gestion des valeurs manquantes, outliers, normalisation si nécessaire).
# 
# b- Analyse Exploratoire des Données (EDA)
#    Étudier les corrélations entre les variables météorologiques et la pluie.
#    Identifier les saisons ou périodes critiques où la prédiction est plus difficile.
#    Visualiser les tendances (ex : distribution des jours de pluie vs non-pluie).
# 
# 

# In[2]:


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt  
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler


# In[3]:


data=pd.read_csv('/Users/apple/Documents/donnees_meteo_senegal.csv')
data.head(10)


# In[4]:


data.shape


# In[5]:


data['RA'].unique()


# In[6]:


valeurs_a_supprimer = ['0', '-', '1',  '2', '8', '20', '11', '6', '3', '12', '23', '14', '9', '5', '7']
data = data[~data['RA'].astype(str).isin(valeurs_a_supprimer)]
data = data[(data['SLP'] != '-') & (data['Precipitation'] != '-')]


# In[7]:


data['RA'].unique()


# In[8]:


data.shape


# In[9]:


data.info()


# In[10]:


data = data.drop(columns=['SN','VG','TS','Date'])


# In[11]:


data.isna().sum()


# In[12]:


RA_map = {'nan': 0, 'o': 1}
# Convertir en chaîne puis remplacer selon le mapping
data['RA'] = data['RA'].astype(str).map(RA_map).fillna(0).astype('category')
print(data['RA'].unique())



# In[13]:


data.info()


# In[14]:


# Liste des colonnes à convertir en float
colonnes_a_convertir = ['T','T_maxi','T_mini','Humidité','Vi_moyen','V','VM','Precipitation','SLP']
# Conversion des colonnes en float
data[colonnes_a_convertir] = data[colonnes_a_convertir].astype(float)


# In[15]:


data.head()


# In[16]:


# Boucle sur les colonnes numériques
for colonne in data.select_dtypes(include=['float']).columns:
    # Calcul des quantiles pour chaque colonne
    q1 = data[colonne].quantile(0.25)
    q3 = data[colonne].quantile(0.75)
    Iqr = q3 - q1
    
    # Limites des valeurs normales
    minvalue = q1 - 1.5 * Iqr
    maxvalue = q3 + 1.5 * Iqr
    
    # Remplacer les valeurs aberrantes par les limites
    data[colonne] = data[colonne].clip(lower=minvalue, upper=maxvalue)

# Affichage des boxplots pour vérifier
data.boxplot(figsize=(10, 6))
plt.title("Boxplot après gestion des valeurs aberrantes")
plt.show()


# In[17]:


features = ["Humidité", "SLP", "T", "T_mini", "Vi_moyen", "VM","T_maxi","Precipitation","V"]
X = data[features]
y = data["RA"]  # Cible binaire (1 = pluie, 0 = pas de pluie)


# In[18]:


data['RA'].value_counts()


# In[19]:


# 1. Créer un DataFrame à partir des value_counts
counts = data['RA'].value_counts().reset_index()
counts.columns = ['RA', 'Count']  # Renommer les colonnes

# 2. Afficher le barplot correctement
plt.figure(figsize=(6, 4))
sns.barplot(x='RA', y='Count', data=counts)
plt.title("Distribution des valeurs de RA")
plt.xlabel("RA (0: Pas de pluie, 1: Pluie ou bruine)")
plt.ylabel("Nombre d'occurrences")
plt.show()


# In[20]:


from sklearn.metrics import accuracy_score, f1_score


# In[21]:


# Diviser les données en train et test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Standardisation
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Application de SMOTE
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Définir les modèles optimisés avec GridSearchCV
param_grid_knn = {'n_neighbors': [3, 5, 7]}
knn = GridSearchCV(KNeighborsClassifier(), param_grid_knn, cv=5)
knn.fit(X_train_smote, y_train_smote)

param_grid_rf = {'n_estimators': [50, 100, 150]}
random_forest = GridSearchCV(RandomForestClassifier(random_state=42), param_grid_rf, cv=5)
random_forest.fit(X_train_smote, y_train_smote)

param_grid_svm = {'C': [0.1, 1, 10], 'kernel': ['rbf','poly','sigmoid','linear']}
svm = GridSearchCV(SVC(probability=True), param_grid_svm, cv=5)
svm.fit(X_train_smote, y_train_smote)


# Liste des modèles et leurs noms
models = {
    'KNN': knn.best_estimator_,
    'Random Forest': random_forest.best_estimator_,
    'SVM': svm.best_estimator_
}

# Évaluation individuelle
for name, model in models.items():
    y_pred = model.predict(X_test)
    print(f"{name}: Accuracy = {accuracy_score(y_test, y_pred):.4f}, F1 = {f1_score(y_test, y_pred):.4f}")
    print(f"la confusion matrix {name}:{confusion_matrix(y_test, y_pred)}")
    print(f" {name}:{classification_report(y_test, y_pred)}")





# In[27]:


import joblib

joblib.dump(knn.best_estimator_, 'model_knn.pkl')
joblib.dump(scaler, 'model_scaler.pkl')


# In[28]:


import streamlit as st
import numpy as np
import joblib
from PIL import Image

# Configurer la page
st.set_page_config(page_title="Prédiction RA - Modèle IA", layout="centered", page_icon="🌦️")

# Titre avec bannière
st.markdown("""
    <div style="background-color:#0A2647;padding:20px;border-radius:10px">
        <h2 style="color:white;text-align:center;">🌦️ Application IA de Prédiction de RA à partir de Données Météo</h2>
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
Cette application utilise des modèles de machine learning optimisés (KNN, Random Forest, SVM) avec **SMOTE** et **Standardisation** pour prédire la variable cible **RA** (0 ou 1) à partir de données météorologiques.

---
""")

# Charger les fichiers sauvegardés
model = joblib.load("model_knn.pkl")
scaler = joblib.load("model_scaler.pkl")

# Formulaire
st.header("📝 Saisir les données météorologiques :")
with st.form("input_form"):
    col1, col2 = st.columns(2)
    with col1:
        T = st.number_input("🌡️ Température Moyenne (T)", 0.0, 50.0, 28.0)
        T_maxi = st.number_input("🌡️ Température Max (T_maxi)", 0.0, 60.0, 36.0)
        T_mini = st.number_input("🌡️ Température Min (T_mini)", 0.0, 40.0, 20.0)
        SLP = st.number_input("🌬️ Pression SLP", 900.0, 1050.0, 1012.0)
        Humidite = st.number_input("💧 Humidité (%)", 0.0, 100.0, 40.0)
    with col2:
        Precipitation = st.number_input("☔ Précipitation (mm)", 0.0, 300.0, 0.0)
        Vi_moyen = st.number_input("🌬️ Vitesse Moyenne du Vent", 0.0, 50.0, 9.0)
        V = st.number_input("💨 Vitesse du Vent", 0.0, 50.0, 7.0)
        VM = st.number_input("💨 Vitesse Max du Vent", 0.0, 60.0, 11.0)

    submitted = st.form_submit_button("🎯 Prédire")

# Prediction
if submitted:
    input_data = np.array([[T, T_maxi, T_mini, SLP, Humidite, Precipitation, Vi_moyen, V, VM]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    proba = model.predict_proba(input_scaled)[0]

    st.markdown("""
    <div style="background-color:#DFF6FF;padding:15px;border-radius:10px">
        <h3 style="color:#06283D;text-align:center;">🔍 Résultat de la Prédiction :</h3>
        <p style="text-align:center;font-size:20px;">
            <strong>RA = {}</strong>
        </p>
        <p style="text-align:center;">Probabilité RA=0: <strong>{:.2f}</strong> | RA=1: <strong>{:.2f}</strong></p>
    </div>
    """.format(prediction, proba[0], proba[1]), unsafe_allow_html=True)

    st.markdown("""
    ---
    <div style="text-align:center;">
        <p style="font-size:14px;">Modèle hybride optimisé avec <code>GridSearchCV</code>, <code>SMOTE</code> et <code>StandardScaler</code>.</p>
    </div>
    """, unsafe_allow_html=True)

# Pied de page
st.markdown("""
    <hr style="border: 0.5px solid #ccc;">
    <div style="text-align:center;font-size:13px;">
        Réalisé dans le cadre du projet IA météo - UFR SATIC - Université Alioune Diop de Bambey
    </div>
    """, unsafe_allow_html=True)




# In[ ]:




