#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import streamlit as st, pandas as pd, numpy as np, joblib, matplotlib.pyplot as plt

st.set_page_config(page_title="Yoomee - Churn", page_icon="📉", layout="wide")

@st.cache_resource
def load_model():
    # mets le vrai nom de ton modèle si tu l’as déjà exporté
    # sinon commente cette ligne et la partie "if model is not None"
    try:
        return joblib.load("models/xgb_churn.pkl")  # pipeline preprocess + modèle
    except Exception:
        return None

@st.cache_data
def load_sample():
    return pd.DataFrame({
        "montant_1ere_recharge":[5000,10000,8000],
        "montant_2eme_recharge":[0,6000,0],
        "absence_2e_recharge":[1,0,1],
        "tenure_jours":[12,45,7],
        "insatisfaction_detectee":[0,1,1],
        "raison_insatisfaction":["prix","réseau","autre"],
        "pack_initial":["STARTER_30Go","STARTER_60Go","STARTER_30Go"]
    })

st.title("📉 Prédiction du churn & suggestions d’actions (démo)")
st.caption("Charge un échantillon ou ton CSV. Si un modèle est fourni, il sera utilisé pour le scoring.")

mode = st.sidebar.radio("Données :", ["Échantillon fourni", "Uploader un CSV"])

if mode == "Échantillon fourni":
    df = load_sample()
else:
    f = st.sidebar.file_uploader("Dépose un CSV (colonnes attendues visibles ci-dessous)", type=["csv"])
    if f is None:
        st.stop()
    df = pd.read_csv(f)

st.subheader("Aperçu des données")
st.dataframe(df.head(20), use_container_width=True)

model = load_model()

if st.button("Prédire le churn"):
    if model is not None:
        proba = model.predict_proba(df)[:,1]
    else:
        # fallback si tu n’as pas encore mis le modèle : règle de scoring simple (juste pour la démo)
        proba = (
            0.3*df.get("absence_2e_recharge",0) +
            0.3*df.get("insatisfaction_detectee",0) +
            0.1*(df.get("montant_2eme_recharge",0)==0).astype(int) +
            0.3*(df.get("raison_insatisfaction","").astype(str).str.contains("réseau|prix", case=False)).astype(int)
        ).clip(0,1)

    out = df.copy()
    out["proba_churn_y1"] = proba
    out["levier_suggere"] = np.where(
        (out.get("absence_2e_recharge",0)==1) & (out["proba_churn_y1"]>=0.6),
        "Relance 2ᵉ",
        np.where(out.get("insatisfaction_detectee",0)==1,"Traitement insatisfaction","Révision offre/prix")
    )

    st.success("OK ✅")
    st.dataframe(out.sort_values("proba_churn_y1", ascending=False), use_container_width=True)

    fig, ax = plt.subplots()
    ax.hist(out["proba_churn_y1"], bins=15)
    ax.set_title("Distribution des probabilités de churn (Y1)")
    st.pyplot(fig)

    st.download_button("⬇️ Télécharger (CSV)", out.to_csv(index=False).encode("utf-8"),
                       file_name="predictions_churn.csv", mime="text/csv")

st.markdown("**Colonnes attendues (exemples)** : `montant_1ere_recharge`, `montant_2eme_recharge`, "
            "`absence_2e_recharge`, `tenure_jours`, `insatisfaction_detectee`, `raison_insatisfaction`, `pack_initial`.")

