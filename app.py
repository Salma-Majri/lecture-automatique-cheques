"""Banque Atlas — Lecture automatique des chèques (Jalons 1 à 4).

Placer ce fichier dans le dossier « jalon » : les modèles sont retrouvés automatiquement.
Lancer :  streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers

BASE = Path(__file__).resolve().parent
L_MAX, VIDE = 5, 10
PAD, DEB, FIN = 10, 11, 12
L_SEQ = L_MAX + 1
SEUIL_ALTERATION_J2 = 0.187
SEUIL_ALTERATION_J3 = 0.5

# ----------------------------------------------------------------------------------------------
# Fichiers
# ----------------------------------------------------------------------------------------------
FICHIERS = {
    "J1 · MLP final":               "**/mlp_final_*.keras",
    "J1 · MLP référence":           "**/mlp_reference_*.keras",
    "J2 · CNN retenu (5x5)":        "**/cnn_retenu*.keras",
    "J2 · détecteur d'altération":  "**/detecteur_alteration*.keras",
    "J2 · auto-encodeur":           "**/autoencodeur_debruiteur*.keras",
    "J3 · multitâche A":            "**/multitache_A.keras",
    "J3 · multitâche B (graine 0)": "**/multitache_B_final.keras",
    "J3 · multitâche B (graine 1)": "**/multitache_B_graine1.keras",
    "J3 · multitâche B (graine 2)": "**/multitache_B_graine2.keras",
    "J4 · GRU 128 (retenu)":        "**/GRU_128_lr_0.003.weights.h5",
    "J4 · LSTM 94":                 "**/LSTM_94_lr_0.003.weights.h5",
    "J4 · positions":               "**/positions.weights.h5",
    "J4 · résultats du test":       "**/resultats_test.json",
    "Exemples d'images":            "**/exemples.npz",
}


EXCLUS = {"venv", ".venv", "env", "site-packages", "__pycache__", ".git", ".streamlit", "node_modules"}


def chercher(motif):
    """glob récursif qui ignore l'environnement virtuel et les dossiers techniques."""
    return sorted(p for p in BASE.glob(motif)
                  if not (EXCLUS & set(p.relative_to(BASE).parts)))


def trouver(nom):
    trouves = chercher(FICHIERS[nom])
    return trouves[-1] if trouves else None


@keras.utils.register_keras_serializable(package="uc1")
class AjoutPosition(layers.Layer):
    def build(self, input_shape):
        self.pos = self.add_weight(shape=tuple(input_shape[1:]), initializer="random_normal", name="pos")

    def call(self, x):
        return x + self.pos


# ----------------------------------------------------------------------------------------------
# Jalon 4 : architecture
# ----------------------------------------------------------------------------------------------
def tronc_cnn(image):
    x = image
    for filtres, pool in ((32, (2, 2)), (64, (2, 2)), (64, (2, 1))):
        x = layers.Conv2D(filtres, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D(pool)(x)
    return x


def construire_seq2seq(cellule="gru", unites=128):
    image = keras.Input((32, 128, 1), name="image")
    carte = tronc_cnn(image)
    h, w, c = carte.shape[1:]
    colonnes = layers.Reshape((w, h * c))(layers.Permute((2, 1, 3))(carte))
    etats = layers.Bidirectional(layers.GRU(128, return_sequences=True))(colonnes)
    resume = layers.Concatenate()([etats[:, -1, :128], etats[:, 0, 128:]])
    n_etats = 1 if cellule == "gru" else 2
    inits = [layers.Dense(unites, activation="tanh")(resume) for _ in range(n_etats)]
    encodeur = keras.Model(image, inits, name="encodeur")

    jetons = keras.Input((L_SEQ,), dtype="int32", name="jetons")
    etats_in = [keras.Input((unites,)) for _ in range(n_etats)]
    emb = layers.Embedding(13, 32)(jetons)
    rnn = (layers.GRU if cellule == "gru" else layers.LSTM)(unites, return_sequences=True)
    y = rnn(emb, initial_state=etats_in)
    probs = layers.Dense(13, activation="softmax")(y)
    decodeur = keras.Model([jetons, *etats_in], probs, name="decodeur")

    sortie_enc = encodeur(image)
    if not isinstance(sortie_enc, (list, tuple)):
        sortie_enc = [sortie_enc]
    modele = keras.Model([image, jetons], decodeur([jetons, *sortie_enc]), name=f"seq2seq_{cellule}")
    return modele, encodeur, decodeur


def construire_positions():
    image = keras.Input((32, 128, 1), name="image")
    x = layers.Flatten()(tronc_cnn(image))
    x = layers.Dense(128, activation="relu")(x)
    sorties = {f"pos{k}": layers.Dense(11, activation="softmax", name=f"pos{k}")(x) for k in range(L_MAX)}
    return keras.Model(image, sorties, name="positions")


# ----------------------------------------------------------------------------------------------
# Chargement
# ----------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def charger_keras(chemin):
    return keras.models.load_model(chemin, compile=False, custom_objects={"AjoutPosition": AjoutPosition})


@st.cache_resource(show_spinner=False)
def charger_seq2seq(chemin, cellule, unites):
    modele, enc, dec = construire_seq2seq(cellule, unites)
    modele.load_weights(chemin)
    return enc, dec


@st.cache_resource(show_spinner=False)
def charger_positions(chemin):
    m = construire_positions()
    m.load_weights(chemin)
    return m


def modele(nom):
    chemin = trouver(nom)
    return charger_keras(str(chemin)) if chemin else None


# ----------------------------------------------------------------------------------------------
# Outils de lecture (inchangés)
# ----------------------------------------------------------------------------------------------
def sortie_dict(m, x):
    P = m(x, training=False)
    if isinstance(P, dict):
        return {k: np.asarray(v) for k, v in P.items()}
    noms = list(m.output.keys()) if isinstance(m.output, dict) else list(m.output_names)
    if not isinstance(P, (list, tuple)):
        P = [P]
    return {n: np.asarray(p) for n, p in zip(noms, P)}


def decoder_tetes(P, cle, ordre):
    probs = np.stack([P[cle(k)] for k in range(L_MAX)], axis=1)
    pred, mx = probs.argmax(-1), probs.max(-1)
    chiffres = lambda ligne: "".join(str(d) for d in ligne if d != VIDE)
    lus = [chiffres(l[::-1] if ordre == "unites" else l) for l in pred]
    return lus, mx.prod(-1)


def normaliser(X):
    X = np.asarray(X, "float32")
    flat = X.reshape(len(X), -1)
    bg = np.median(flat, axis=1)[:, None, None, None]
    hi = np.percentile(flat, 99.5, axis=1)[:, None, None, None]
    return np.clip((X - bg) / np.maximum(hi - bg, 1e-3), 0, 1).astype("float32")


def decoder_glouton(enc, dec, xb):
    inits = enc(xb, training=False)
    if not isinstance(inits, (list, tuple)):
        inits = [inits]
    n = len(xb)
    jetons = np.full((n, L_SEQ), PAD, "int32")
    jetons[:, 0] = DEB
    choisis = np.full((n, L_SEQ), PAD, "int64")
    pmax = np.zeros((n, L_SEQ))
    fini = np.zeros(n, bool)
    for t in range(L_SEQ):
        P = np.asarray(dec([tf.constant(jetons), *inits], training=False))[:, t]
        choisis[:, t], pmax[:, t] = P.argmax(-1), P.max(-1)
        if t + 1 < L_SEQ:
            jetons[:, t + 1] = choisis[:, t]
        fini |= choisis[:, t] >= 10
        if fini.all():
            break
    lus, confs = [], []
    for j in range(n):
        s, c = "", 1.0
        for t in range(L_SEQ):
            c *= pmax[j, t]
            if choisis[j, t] >= 10:
                break
            s += str(choisis[j, t])
        lus.append(s)
        confs.append(c)
    return lus, np.array(confs)


def seuil_json(nom_modele, cle):
    chemin = trouver(nom_modele)
    if chemin is None or not chemin.with_suffix(".json").exists():
        return None
    meta = json.loads(chemin.with_suffix(".json").read_text())
    return meta.get("metriques", {}).get(cle)


def lire_j1(x, nom):
    m = modele(nom)
    if m is None:
        return None
    P = sortie_dict(m, x[..., 0])
    lus, conf = decoder_tetes(P, lambda k: f"pos{k}", "unites")
    return {"lu": lus[0], "conf": float(conf[0]), "seuil": seuil_json(nom, "seuil_val")}


def lire_j2(x, scanner, debruiter):
    cnn = modele("J2 · CNN retenu (5x5)")
    if cnn is None:
        return None
    ae, det = modele("J2 · auto-encodeur"), modele("J2 · détecteur d'altération")
    xin, info = x, "image brute"
    if scanner == "B" and debruiter and ae is not None:
        xin, info = np.asarray(ae(x, training=False)), "débruitée par l'auto-encodeur"
    lus, conf = decoder_tetes(sortie_dict(cnn, xin), lambda k: f"pos_{k}", "gauche")
    alt = float(np.asarray(det(xin, training=False))[0, 0]) if det is not None else None
    return {"lu": lus[0], "conf": float(conf[0]), "seuil": None, "alt": alt,
            "seuil_alt": SEUIL_ALTERATION_J2, "info": info}


def lire_j3(x, scanner):
    noms = (["J3 · multitâche A"] if scanner == "A" else
            ["J3 · multitâche B (graine 0)", "J3 · multitâche B (graine 1)", "J3 · multitâche B (graine 2)"])
    mods = [m for m in (modele(n) for n in noms) if m is not None]
    if not mods:
        return None
    xn = normaliser(x)
    Ps = [sortie_dict(m, xn) for m in mods]
    P = {k: np.mean([p[k] for p in Ps], axis=0) for k in Ps[0]}
    lus, conf = decoder_tetes(P, lambda k: f"pos{k}", "gauche")
    alt = float(P["altere"][0, 0]) if "altere" in P else None
    info = f"normalisée · ensemble de {len(mods)} modèles" if len(mods) > 1 else "normalisée · modèle A"
    return {"lu": lus[0], "conf": float(conf[0]), "seuil": None, "alt": alt,
            "seuil_alt": SEUIL_ALTERATION_J3, "info": info}


def seuil_j4():
    chemin = trouver("J4 · résultats du test")
    return json.loads(chemin.read_text()).get("seuil_val") if chemin else None


def lire_j4(x, nom):
    chemin = trouver(nom)
    if chemin is None:
        return None
    if nom == "J4 · positions":
        P = sortie_dict(charger_positions(str(chemin)), x)
        lus, conf = decoder_tetes(P, lambda k: f"pos{k}", "unites")
    else:
        cellule, unites = ("gru", 128) if "GRU" in nom else ("lstm", 94)
        enc, dec = charger_seq2seq(str(chemin), cellule, unites)
        lus, conf = decoder_glouton(enc, dec, x)
    return {"lu": lus[0], "conf": float(conf[0]), "seuil": seuil_j4() if "GRU" in nom else None}


def preparer_image(fichier, inverser):
    im = np.asarray(Image.open(fichier).convert("L").resize((128, 32)), "float32") / 255.0
    if inverser == "auto":
        inverser = im.mean() > 0.5
    return (1.0 - im if inverser else im).astype("float32")


@st.cache_data(show_spinner=False)
def charger_exemples(chemin):
    d = np.load(chemin, allow_pickle=True)
    return {k: d[k] for k in d.files}


def lire_tout(x, scanner, debruiter, nom_j1, nom_j4):
    return {
        "Jalon 1 · MLP": lire_j1(x, nom_j1),
        "Jalon 2 · CNN": lire_j2(x, scanner, debruiter),
        "Jalon 3 · Multitâche": lire_j3(x, scanner),
        "Jalon 4 · Séquence": lire_j4(x, nom_j4),
    }


# ==============================================================================================
# DESIGN
# ==============================================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

:root{
  --bg:#0A0F1C; --surface:#121A2E; --surface2:#18233D; --line:rgba(148,163,184,.14);
  --text:#E8EEF9; --muted:#8B9BB8; --teal:#2DD4BF; --gold:#F5B942; --violet:#8B7CF6;
  --ok:#34D399; --warn:#FB923C; --bad:#F87171;
}

/* ---- on cache tout ce qui fait « Streamlit » ---- */
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], .stDeployButton, [data-testid="stAppDeployButton"]{display:none !important;}
header[data-testid="stHeader"]{background:transparent !important; height:0;}

html, body, [class*="css"], .stApp{font-family:'Inter',sans-serif !important; color:var(--text);}
.stApp{
  background:
    radial-gradient(900px 500px at 8% -10%, rgba(45,212,191,.13), transparent 60%),
    radial-gradient(800px 500px at 100% 0%, rgba(139,124,246,.14), transparent 55%),
    var(--bg);
}
.block-container{padding-top:1.4rem !important; max-width:1280px;}

/* ---- sidebar ---- */
section[data-testid="stSidebar"]{background:#0C1325 !important; border-right:1px solid var(--line);}
section[data-testid="stSidebar"] *{color:var(--text);}
.side-brand{display:flex; gap:.7rem; align-items:center; margin:.2rem 0 1.2rem;}
.side-logo{width:42px;height:42px;border-radius:12px;display:grid;place-items:center;font-size:1.3rem;
  background:linear-gradient(135deg,var(--teal),var(--violet)); box-shadow:0 8px 24px rgba(45,212,191,.25);}
.side-name{font-weight:800; letter-spacing:.2px; line-height:1.1;}
.side-sub{font-size:.72rem; color:var(--muted); letter-spacing:.12em; text-transform:uppercase;}
.side-title{font-size:.72rem; color:var(--muted); letter-spacing:.14em; text-transform:uppercase; margin:1rem 0 .3rem;}

/* ---- hero ---- */
.hero{
  position:relative; overflow:hidden; padding:2rem 2.2rem; border-radius:22px; margin-bottom:1.2rem;
  background:linear-gradient(135deg, rgba(45,212,191,.16), rgba(139,124,246,.18) 60%, rgba(245,185,66,.10));
  border:1px solid var(--line);
}
.hero:after{content:""; position:absolute; right:-60px; top:-60px; width:260px; height:260px; border-radius:50%;
  background:radial-gradient(circle, rgba(245,185,66,.25), transparent 65%);}
.hero-tag{display:inline-block; font-size:.72rem; letter-spacing:.16em; text-transform:uppercase; color:var(--teal);
  background:rgba(45,212,191,.12); padding:.28rem .7rem; border-radius:99px; border:1px solid rgba(45,212,191,.3);}
.hero h1{font-size:2.3rem; font-weight:800; margin:.7rem 0 .3rem; letter-spacing:-.02em; line-height:1.1;}
.hero h1 span{background:linear-gradient(90deg,var(--teal),var(--gold)); -webkit-background-clip:text; background-clip:text; color:transparent;}
.hero p{color:var(--muted); margin:0; max-width:720px; font-size:1rem;}

/* ---- navigation en « pills » ---- */
.st-key-nav div[role="radiogroup"], .st-key-src div[role="radiogroup"], .st-key-scn div[role="radiogroup"]{gap:.5rem; flex-wrap:wrap;}
.st-key-nav label, .st-key-src label, .st-key-scn label{
  background:var(--surface); border:1px solid var(--line); padding:.5rem 1.05rem; border-radius:99px;
  cursor:pointer; transition:all .15s ease; margin:0 !important;
}
.st-key-nav label:hover, .st-key-src label:hover, .st-key-scn label:hover{border-color:var(--teal); transform:translateY(-1px);}
.st-key-nav label > div:first-child, .st-key-src label > div:first-child, .st-key-scn label > div:first-child{display:none !important;}
.st-key-nav label p, .st-key-src label p, .st-key-scn label p{font-weight:600; font-size:.9rem; color:var(--muted);}
.st-key-nav label:has(input:checked), .st-key-src label:has(input:checked), .st-key-scn label:has(input:checked){
  background:linear-gradient(135deg,var(--teal),#22b3a0); border-color:transparent; box-shadow:0 6px 20px rgba(45,212,191,.28);}
.st-key-nav label:has(input:checked) p, .st-key-src label:has(input:checked) p, .st-key-scn label:has(input:checked) p{color:#04211D;}

/* ---- cartes résultats ---- */
.card{
  background:linear-gradient(180deg,var(--surface2),var(--surface)); border:1px solid var(--line);
  border-radius:20px; padding:1.25rem 1.2rem; height:100%;
  box-shadow:0 10px 30px rgba(0,0,0,.25); transition:transform .2s ease, border-color .2s ease;
}
.card:hover{transform:translateY(-3px); border-color:rgba(45,212,191,.45);}
.card-top{display:flex; justify-content:space-between; align-items:center; margin-bottom:.9rem;}
.card-title{font-size:.78rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; color:var(--muted);}
.card-dot{width:9px;height:9px;border-radius:50%;background:var(--teal);box-shadow:0 0 12px var(--teal);}
.amount{font-family:'JetBrains Mono',monospace; font-weight:700; font-size:2.2rem; letter-spacing:-.02em; line-height:1;}
.amount small{font-size:1rem; color:var(--gold); margin-left:.3rem; font-weight:600;}
.lbl{font-size:.7rem; letter-spacing:.12em; text-transform:uppercase; color:var(--muted); margin:1rem 0 .35rem;}
.bar{position:relative; height:9px; border-radius:99px; background:rgba(148,163,184,.15); overflow:visible;}
.bar-fill{height:100%; border-radius:99px; background:linear-gradient(90deg,var(--teal),var(--violet));}
.bar-mark{position:absolute; top:-5px; width:2px; height:19px; background:var(--gold); border-radius:2px;}
.bar-info{display:flex; justify-content:space-between; font-family:'JetBrains Mono',monospace; font-size:.74rem; color:var(--muted); margin-top:.45rem;}
.pill{display:inline-flex; align-items:center; gap:.4rem; padding:.32rem .75rem; border-radius:99px; font-size:.78rem; font-weight:600; margin-top:.2rem;}
.pill.ok{background:rgba(52,211,153,.13); color:var(--ok); border:1px solid rgba(52,211,153,.35);}
.pill.warn{background:rgba(251,146,60,.13); color:var(--warn); border:1px solid rgba(251,146,60,.35);}
.pill.bad{background:rgba(248,113,113,.13); color:var(--bad); border:1px solid rgba(248,113,113,.35);}
.pill.neutral{background:rgba(148,163,184,.1); color:var(--muted); border:1px solid var(--line);}
.note{font-size:.74rem; color:var(--muted); margin-top:.7rem;}
.verdict{margin-top:.9rem; padding-top:.8rem; border-top:1px dashed var(--line); font-size:.85rem; font-weight:600;}
.missing{color:var(--warn); font-size:.9rem; padding:1rem 0;}

/* ---- KPI ---- */
.kpi{background:var(--surface); border:1px solid var(--line); border-radius:18px; padding:1rem 1.2rem;}
.kpi .v{font-family:'JetBrains Mono',monospace; font-size:1.9rem; font-weight:700;}
.kpi .l{font-size:.72rem; color:var(--muted); letter-spacing:.1em; text-transform:uppercase;}

/* ---- widgets ---- */
.stButton > button, .stDownloadButton > button{
  background:linear-gradient(135deg,var(--teal),#22b3a0); color:#04211D; font-weight:700; border:0;
  border-radius:12px; padding:.6rem 1.4rem; box-shadow:0 8px 22px rgba(45,212,191,.25);}
.stButton > button:hover{filter:brightness(1.08); transform:translateY(-1px);}
[data-testid="stImage"] img{border-radius:14px; border:1px solid var(--line); box-shadow:0 10px 30px rgba(0,0,0,.35);}
[data-testid="stFileUploader"] section{background:var(--surface); border:1.5px dashed rgba(45,212,191,.4); border-radius:16px;}
[data-testid="stDataFrame"]{border-radius:14px; overflow:hidden; border:1px solid var(--line);}
.stSlider [role="slider"]{background:var(--teal) !important;}
h2, h3{letter-spacing:-.01em; font-weight:700 !important;}
hr{border-color:var(--line) !important;}
.sec{font-size:1.15rem; font-weight:700; margin:1.4rem 0 .6rem;}
.sec:before{content:""; display:inline-block; width:4px; height:1em; background:var(--teal); border-radius:3px; margin-right:.6rem; vertical-align:-2px;}
.footer{margin-top:2.5rem; text-align:center; color:var(--muted); font-size:.75rem; letter-spacing:.06em;}
</style>
"""


def hero(tag, titre_html, sous_titre):
    st.markdown(
        f'<div class="hero"><span class="hero-tag">{tag}</span><h1>{titre_html}</h1><p>{sous_titre}</p></div>',
        unsafe_allow_html=True)


def section(titre):
    st.markdown(f'<div class="sec">{titre}</div>', unsafe_allow_html=True)


def carte_html(titre, res, seuil_manuel, vrai=None):
    if res is None:
        return (f'<div class="card"><div class="card-top"><span class="card-title">{titre}</span></div>'
                f'<div class="missing">Modèle introuvable.<br>Voir « Diagnostic ».</div></div>')
    seuil = res["seuil"] if res["seuil"] is not None else seuil_manuel
    origine = "seuil notebook" if res["seuil"] is not None else "seuil manuel"
    auto = res["conf"] >= seuil
    lu = res["lu"] if res["lu"] else "—"
    pct = max(0.0, min(res["conf"], 1.0)) * 100
    mark = max(0.0, min(seuil, 1.0)) * 100
    pill = ('<span class="pill ok">● Traitement automatique</span>' if auto
            else '<span class="pill warn">● Vers un opérateur</span>')
    alt = ""
    if res.get("alt") is not None:
        if res["alt"] >= res["seuil_alt"]:
            alt = '<div class="lbl">Intégrité</div><span class="pill bad">⚠ Altération suspectée</span>'
        else:
            alt = '<div class="lbl">Intégrité</div><span class="pill ok">✓ Aucune altération</span>'
        alt += f'<div class="note">score {res["alt"]:.3f} · seuil {res["seuil_alt"]}</div>'
    info = f'<div class="note">{res["info"]}</div>' if res.get("info") else ""
    verdict = ""
    if vrai is not None:
        if res["lu"] == vrai:
            verdict = '<div class="verdict" style="color:var(--ok)">✓ Montant correct</div>'
        else:
            verdict = f'<div class="verdict" style="color:var(--bad)">✗ Erreur · réel : {vrai}</div>'
    return (
        f'<div class="card"><div class="card-top"><span class="card-title">{titre}</span><span class="card-dot"></span></div>'
        f'<div class="amount">{lu}<small>MAD</small></div>'
        f'<div class="lbl">Confiance</div>'
        f'<div class="bar"><div class="bar-fill" style="width:{pct:.2f}%"></div><div class="bar-mark" style="left:{mark:.2f}%"></div></div>'
        f'<div class="bar-info"><span>{res["conf"]:.4f}</span><span>{origine} {seuil:.3f}</span></div>'
        f'<div class="lbl">Décision</div>{pill}{alt}{info}{verdict}</div>'
    )


def afficher_cartes(res, seuil_manuel, vrai=None):
    for col, (titre, r) in zip(st.columns(4, gap="medium"), res.items()):
        col.markdown(carte_html(titre, r, seuil_manuel, vrai), unsafe_allow_html=True)


# ==============================================================================================
# PAGES
# ==============================================================================================
def page_lecture(p):
    hero("Analyse en direct", "Lire un chèque, <span>de l'image au montant</span>",
         "Téléversez un scan ou choisissez un exemple : les quatre générations de modèles lisent le montant "
         "en parallèle et décident s'il peut être traité automatiquement.")

    ex_chemin = trouver("Exemples d'images")
    choix = ["Téléverser une image"] + (["Exemple scanner A", "Exemple scanner B"] if ex_chemin else [])
    with st.container(key="src"):
        source = st.radio("Source", choix, horizontal=True, index=1 if ex_chemin else 0, label_visibility="collapsed")

    vrai, scanner, altere = None, "A", None
    if source.startswith("Exemple"):
        ex = charger_exemples(str(ex_chemin))
        scanner = source[-1]
        X, M = ex[f"{scanner}_X"], ex[f"{scanner}_montant"]
        i = st.slider("Numéro de l'exemple", 0, len(X) - 1, 0)
        img = X[i].astype("float32")
        img = img / 255.0 if img.max() > 1.5 else img
        vrai = str(M[i])
        if f"{scanner}_altere" in ex:
            altere = int(ex[f"{scanner}_altere"][i])
    else:
        c1, c2 = st.columns([1, 1], gap="large")
        with c1:
            st.markdown('<div class="lbl">Scanner d\'origine</div>', unsafe_allow_html=True)
            with st.container(key="scn"):
                scanner = st.radio("Scanner", ["A", "B"], horizontal=True, label_visibility="collapsed")
        with c2:
            inv = st.selectbox("Inversion des couleurs (encre claire sur fond sombre attendue)",
                               ["auto", "oui", "non"], index=0)
        fichier = st.file_uploader("Image du montant (png, jpg)", type=["png", "jpg", "jpeg"])
        if fichier is None:
            st.info("Déposez une image pour lancer la lecture.")
            return
        img = preparer_image(fichier, {"auto": "auto", "oui": True, "non": False}[inv])

    section("Image analysée")
    badges = f'<span class="pill neutral">Scanner {scanner}</span> '
    if vrai:
        badges += f'<span class="pill neutral">Montant réel : {vrai}</span> '
    if altere:
        badges += '<span class="pill bad">Chèque altéré</span>'
    st.markdown(badges, unsafe_allow_html=True)
    st.image(img, clamp=True, width=720)

    x = img[None, :, :, None].astype("float32")
    with st.spinner("Lecture en cours…"):
        res = lire_tout(x, scanner, p["debruiter"], p["j1"], p["j4"])
    section("Résultats par jalon")
    afficher_cartes(res, p["seuil"], vrai)
    st.markdown('<div class="note">Confiance = produit des probabilités maximales (Jalons 1 à 3) ; '
                'produit jusqu\'au jeton de fin (Jalon 4). Le trait doré marque le seuil de décision.</div>',
                unsafe_allow_html=True)


def page_exemples(p):
    hero("Validation rapide", "Évaluer sur <span>les exemples</span>",
         "Passe tous les exemples du scanner choisi dans les quatre modèles. Indicatif seulement : "
         "les chiffres de référence sont ceux des notebooks.")
    ex_chemin = trouver("Exemples d'images")
    if not ex_chemin:
        st.info("Ajoutez `exemples.npz` (voir `make_exemples.py`).")
        return
    ex = charger_exemples(str(ex_chemin))
    with st.container(key="scn"):
        scanner = st.radio("Scanner", ["A", "B"], horizontal=True, label_visibility="collapsed")
    X, M = ex[f"{scanner}_X"], [str(m) for m in ex[f"{scanner}_montant"]]
    st.markdown(f'<div class="note">{len(X)} images disponibles pour le scanner {scanner}.</div>', unsafe_allow_html=True)
    if st.button("Lancer l'évaluation"):
        bons = {}
        barre = st.progress(0.0)
        for i, (img, vrai) in enumerate(zip(X, M)):
            img = img.astype("float32")
            img = img / 255.0 if img.max() > 1.5 else img
            res = lire_tout(img[None, :, :, None], scanner, p["debruiter"], p["j1"], p["j4"])
            for nom, r in res.items():
                bons.setdefault(nom, []).append(None if r is None else r["lu"] == vrai)
            barre.progress((i + 1) / len(X))
        tab = pd.DataFrame({"Montants exacts": {k: (np.mean(v) if v[0] is not None else np.nan) for k, v in bons.items()}})
        cols = st.columns(len(tab), gap="medium")
        for col, (nom, v) in zip(cols, tab["Montants exacts"].items()):
            val = "—" if pd.isna(v) else f"{v*100:.0f} %"
            col.markdown(f'<div class="kpi"><div class="l">{nom}</div><div class="v">{val}</div></div>', unsafe_allow_html=True)
        section("Comparaison")
        st.bar_chart(tab, color="#2DD4BF")


def lire_resultats():
    lignes = {
        "Jalon 1 · MLP final":   {"A exact": 0.0972, "A auto": 0.005, "AUC alt. A": None, "B exact": None},
        "Jalon 2 · CNN 5×5":     {"A exact": 0.4600, "A auto": None, "AUC alt. A": 0.9927, "B exact": 0.4223},
        "Jalon 3 · multitâche":  {"A exact": 0.614, "A auto": None, "AUC alt. A": None, "B exact": None},
        "Jalon 4 · GRU 128":     {"A exact": 0.7756, "A auto": 0.2362, "AUC alt. A": None, "B exact": None},
    }
    chemin = trouver("J4 · résultats du test")
    if chemin:
        r = json.loads(chemin.read_text())
        lignes["Jalon 4 · GRU 128"].update({"A exact": r.get("exact_test"), "A auto": r.get("auto_test_courbe")})
    csv = next(iter(chercher("**/bilan_test.csv")), None)
    if csv is not None:
        for _, l in pd.read_csv(csv).iterrows():
            e, v = str(l.iloc[0]), l.iloc[1]
            if "Lire le montant (B)" in e:
                lignes["Jalon 3 · multitâche"]["B exact"] = v
            elif "altérations (A)" in e:
                lignes["Jalon 3 · multitâche"]["AUC alt. A"] = v
    return pd.DataFrame(lignes).T


def page_resultats():
    hero("Bilan", "Résultats <span>des quatre jalons</span>",
         "Performances mesurées sur l'ensemble de test (utilisé une seule fois) comparées aux cibles du projet.")
    tab = lire_resultats()
    cibles = pd.DataFrame({"A exact": [0.85], "A auto": [0.40], "AUC alt. A": [0.95], "B exact": [0.70]}, index=["Cible"])

    meilleur = tab["A exact"].astype(float)
    nom_best = meilleur.idxmax()
    k = st.columns(4, gap="medium")
    kpis = [("Meilleur modèle", nom_best.split("·")[1].strip()),
            ("Exactitude (A)", f"{meilleur.max()*100:.1f} %"),
            ("Cible", "85 %"),
            ("Écart à la cible", f"{(meilleur.max()-0.85)*100:+.1f} pt")]
    for col, (l, v) in zip(k, kpis):
        col.markdown(f'<div class="kpi"><div class="l">{l}</div><div class="v">{v}</div></div>', unsafe_allow_html=True)

    section("Tableau comparatif")
    st.dataframe(pd.concat([tab, cibles]).astype(float).style.format("{:.3f}", na_rep="—"), use_container_width=True)
    st.markdown('<div class="note">— : non mesuré dans ce jalon.</div>', unsafe_allow_html=True)

    section("Exactitude du montant selon le jalon (test, scanner A)")
    st.bar_chart(tab["A exact"].astype(float), color="#8B7CF6")

    figures = chercher("**/*.png")
    if figures:
        section("Figures des notebooks")
        nom = st.selectbox("Figure", [f.relative_to(BASE).as_posix() for f in figures], label_visibility="collapsed")
        st.image(str(BASE / nom))


def page_fichiers():
    hero("Technique", "Diagnostic <span>du système</span>",
         "État des modèles détectés et versions des bibliothèques.")
    lignes = []
    for nom in FICHIERS:
        c = trouver(nom)
        lignes.append({"Élément": nom, "Statut": "✅ Trouvé" if c else "❌ Manquant",
                       "Fichier": c.relative_to(BASE).as_posix() if c else ""})
    st.dataframe(pd.DataFrame(lignes), hide_index=True, use_container_width=True)
    st.markdown(f'<span class="pill neutral">TensorFlow {tf.__version__}</span> '
                f'<span class="pill neutral">Keras {keras.__version__}</span>', unsafe_allow_html=True)
    st.markdown('<div class="note">Modèles entraînés avec TensorFlow 2.21 / Keras 3.13 (Colab). '
                'Déploiement sous TensorFlow 2.22 (Python 3.14), testé compatible.</div>', unsafe_allow_html=True)


# ==============================================================================================
def main():
    st.set_page_config(page_title="Banque Atlas · Lecture des chèques", page_icon="🏦",
                       layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown('<div class="side-brand"><div class="side-logo">🏦</div><div>'
                    '<div class="side-name">Banque Atlas</div><div class="side-sub">Lecture des chèques</div>'
                    '</div></div>', unsafe_allow_html=True)
        st.markdown('<div class="side-title">Modèles</div>', unsafe_allow_html=True)
        j1 = st.selectbox("Jalon 1", ["J1 · MLP final", "J1 · MLP référence"])
        j4 = st.selectbox("Jalon 4", ["J4 · GRU 128 (retenu)", "J4 · LSTM 94", "J4 · positions"])
        st.markdown('<div class="side-title">Réglages</div>', unsafe_allow_html=True)
        debruiter = st.checkbox("Scanner B : débruiter (auto-encodeur)", value=True)
        seuil = st.slider("Seuil de confiance manuel", 0.0, 1.0, 0.90, 0.01,
                          help="Utilisé pour les modèles sans seuil défini dans le notebook.")
    p = {"j1": j1, "j4": j4, "debruiter": debruiter, "seuil": seuil}

    with st.container(key="nav"):
        page = st.radio("Navigation", ["Lire un chèque", "Évaluer", "Résultats", "Diagnostic"],
                        horizontal=True, label_visibility="collapsed")
    st.write("")

    if page == "Lire un chèque":
        page_lecture(p)
    elif page == "Évaluer":
        page_exemples(p)
    elif page == "Résultats":
        page_resultats()
    else:
        page_fichiers()

    st.markdown('<div class="footer">BANQUE ATLAS · ÉTUDE DE CAS 1 · LECTURE AUTOMATIQUE DES CHÈQUES</div>',
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
