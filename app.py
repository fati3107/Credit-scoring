import joblib
import pandas as pd
import streamlit as st
from tensorflow import keras

@st.cache_resource  # charger le modèle une seule fois
def charger():
    return (keras.models.load_model("model.keras"),
            joblib.load("preprocess.joblib"))

model, prep = charger()
st.title("Credit Scoring : risque de défaut")
st.caption("Projet universitaire. Aide à la décision uniquement.")

v = {}
v["LIMIT_BAL"] = st.number_input("Crédit accordé (NT$)", 10000, 1000000, 100000, 10000)
v["SEX"] = st.selectbox("Sexe", [1, 2], format_func=lambda x: {1: "Homme", 2: "Femme"}[x])
v["AGE"] = st.number_input("Âge", 21, 79, 35)
edu = st.selectbox("Éducation", [1, 2, 3, 4], format_func=lambda x: {
    1: "Études supérieures", 2: "Université", 3: "Lycée", 4: "Autre"}[x])
mar = st.selectbox("Statut marital", [1, 2, 3], format_func=lambda x: {
    1: "Marié(e)", 2: "Célibataire", 3: "Autre"}[x])
for i in range(1, 5):
    v[f"EDUCATION_{i}"] = int(edu == i)
for i in range(1, 4):
    v[f"MARRIAGE_{i}"] = int(mar == i)

st.info("Statut : -2 et 0 = non documentés, -1 = payé à temps, 1 à 8 = mois de retard")
mois = ["Septembre", "Août", "Juillet", "Juin", "Mai", "Avril"]
pay = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
for i, (m, p) in enumerate(zip(mois, pay), start=1):
    with st.expander(m + " 2005"):
        v[p] = st.selectbox(f"Statut ({m})", list(range(-2, 9)), index=1)
        v[f"BILL_AMT{i}"] = st.number_input(f"Relevé ({m})", value=0, step=1000)
        v[f"PAY_AMT{i}"] = st.number_input(f"Montant payé ({m})", min_value=0, value=0, step=1000)

if st.button("Prédire"):
    ligne = pd.DataFrame([v])[prep["colonnes"]]
    score = float(model.predict(prep["scaler"].transform(ligne), verbose=0)[0, 0])
    st.metric("Score de risque", f"{score:.1%}")
    if score >= prep["seuil"]:
        st.error("Risque de défaut (Default)")
    else:
        st.success("Pas de risque détecté (Non-Default)")
    st.caption(f"Seuil de décision : {prep['seuil']:.0%}")
