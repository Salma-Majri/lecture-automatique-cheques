# 🧾 Lecture automatique des chèques — Banque Atlas

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3-D00000?logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![Pillow](https://img.shields.io/badge/Pillow-PIL-2D7DD2)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-CNN%20%7C%20GRU%20%7C%20LSTM-8B7CF6)

Application **Streamlit** qui lit automatiquement le montant manuscrit des chèques et décide s'il peut être traité automatiquement ou envoyé à un opérateur, selon la confiance du modèle.

quatre jalons, quatre générations de modèles de deep learning, comparés dans une même interface.

> 🎓 Projet réalisé dans le cadre du module **Advanced Artificial Intelligence** (M2 SDIA, année universitaire 2026–2027), sous la direction du **Pr Soufiane HAMIDA**.

###  [Ouvrir l'application en ligne](https://lecture-automatique-cheques-majrisalma.streamlit.app/)

---

## Aperçu

| Lire un chèque | Exemple du scanner A |
|:---:|:---:|
| ![Téléversement](screenshots/1.jpg) | ![Exemple scanner A](screenshots/2.jpg) |

**Résultats des 4 jalons côte à côte**

![Résultats par jalon](screenshots/3.jpg)

| Évaluation rapide | Bilan des jalons |
|:---:|:---:|
| ![Évaluer](screenshots/4.jpg) | ![Résultats](screenshots/5.jpg) |

---

## Contexte

La banque fictive **Banque Atlas** traite chaque jour des dizaines de milliers de chèques. Le montant en chiffres, écrit à la main dans un champ cadré à droite, doit être lu automatiquement. Lorsque la machine n'est pas assez sûre d'elle, le chèque part vers un opérateur.

**Objectif de la banque** : automatiser le plus possible, sans dépasser **1 % d'erreur** sur les chèques traités automatiquement.

Deux difficultés supplémentaires :

- **Chèques altérés** : un fraudeur ajoute un chiffre devant le montant ou retouche un chiffre existant, avec un tracé légèrement différent.
- **Nouveau scanner** : les images sont plus pâles, floues et portent un motif de sécurité. Seules **600 images** de ce scanner sont étiquetées.

---

## Données

| Fichier | Contenu |
|---|---|
| `uc1_domaineA.npz` | Scanner de référence (A) : 15 000 / 3 000 / 5 000 images (entraînement / validation / test) |
| `uc1_domaineB.npz` | Nouveau scanner (B) : 600 / 400 / 3 000 images |

- Images en niveaux de gris de **32 × 128 pixels** (encre claire sur fond sombre).
- Chaque image est accompagnée du montant écrit (1 à 5 chiffres), d'un indicateur d'altération et du type d'altération.
- Les chiffres proviennent de **MNIST** ; les montants, leur mise en page, les altérations et les défauts du scanner sont **simulés**.
- Les ensembles sont imposés et n'ont aucune image de chiffre en commun.

---

## Cibles du cahier des charges

| Exigence | Mesure (ensemble de test) | Cible |
|---|---|:---:|
| Lire le montant (scanner A) | Part des montants entièrement exacts | ≥ 0,85 |
| Automatiser (scanner A) | Part des chèques traités automatiquement avec au moins 99 % de lectures exactes | ≥ 0,40 |
| Détecter les altérations (scanner A) | AUC | ≥ 0,95 |
| Lire le montant (scanner B) | Part des montants entièrement exacts | ≥ 0,70 |

Le taux d'automatisation se calcule en triant les chèques par confiance décroissante : c'est la plus grande part traitée automatiquement telle qu'au moins 99 % de ces lectures soient exactes.

---

## Les 4 jalons

| Jalon | Modèle | Rôle |
|---|---|---|
| **1** | MLP | Modèle de référence : cinq têtes softmax (une par position, 11 classes dont « position vide ») |
| **2** | CNN 5×5 + auto-encodeur + détecteur | Lecture du montant, débruitage du scanner B et détection d'altération |
| **3** | Multitâche | Lecture + détection d'altération en un seul réseau, ensemble de 3 modèles pour le scanner B |
| **4** | Seq2seq GRU / LSTM | Encodeur CNN + décodeur récurrent qui génère le montant chiffre par chiffre |

---

## Ce que l'application affiche

Pour chaque chèque :

- le **montant lu** ;
- la **confiance** (produit des probabilités maximales) comparée au **seuil de décision** ;
- la **décision** : traitement automatique ou envoi à un opérateur ;
- l'**intégrité** : altération suspectée ou non (Jalons 2 et 3).

---

## Résultats (ensemble de test, scanner A)

| Modèle | Exactitude du montant | Cible | Taux d'automatisation | Cible |
|---|:---:|:---:|:---:|:---:|
| Jalon 1 · MLP final | 0,097 | 0,85 | 0,005 | 0,40 |
| Jalon 2 · CNN 5×5 | 0,460 | 0,85 | — | 0,40 |
| Jalon 3 · Multitâche | 0,614 | 0,85 | — | 0,40 |
| **Jalon 4 · GRU 128** | **0,776** | 0,85 | **0,236** | 0,40 |

Détection d'altération (AUC, scanner A) : 0,993 (Jalon 2) et 0,992 (Jalon 3), pour une cible de 0,95.

Les cibles décrivent le système final : elles ne sont pas exigées à la fin de chaque jalon. L'exactitude progresse à chaque génération de modèle (de 0,097 avec le MLP à 0,776 avec le GRU). — : non mesuré dans ce jalon.

---

## Fonctionnalités de l'application

- **Lire un chèque** : téléverser une image ou choisir un exemple (scanner A ou B).
- **Évaluer** : passer tous les exemples dans les quatre modèles et comparer l'exactitude.
- **Résultats** : tableau comparatif avec les cibles du projet et figures des notebooks.
- **Diagnostic** : état des modèles détectés et versions de TensorFlow / Keras.

---

## Encadrement

**Pr Soufiane HAMIDA** · M2 SDIA, Advanced Artificial Intelligence, 2026–2027

## Auteure

**Salma Majri** **Fatima zahra Massane** 
