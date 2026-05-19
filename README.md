# 🛡️ Système de Détection de Fraude Bancaire - MLOps & Flask

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-3.x-lightgrey.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange.svg)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-green.svg)

## 📖 Description du Projet
Ce projet est une application web complète (Full-Stack & MLOps). Elle permet de détecter automatiquement les transactions bancaires frauduleuses en temps réel. 

Face à un jeu de données de transactions par carte de crédit hautement déséquilibré (seulement 0,17% de fraudes), le pipeline intègre des techniques avancées de rééchantillonnage et exploite un modèle de Machine Learning robuste pour sécuriser les opérations bancaires.

## ✨ Fonctionnalités Principales
* **API RESTful :** Moteur d'inférence en temps réel pour évaluer les transactions.
* **Interface Agent Bancaire :** Formulaire de saisie ergonomique et intuitif basé sur Bootstrap 5.
* **Dashboard Administrateur :** Visualisation dynamique (Chart.js) des statistiques globales et de l'historique en direct.
* **Explicabilité de l'IA (XAI) :** Intégration de **SHAP** (SHapley Additive exPlanations) pour décrypter la "boîte noire" du modèle et afficher les 3 facteurs principaux justifiant chaque alerte.
* **Persistance des données :** Journalisation sécurisée de toutes les transactions et prédictions via SQLite et SQLAlchemy.
* **Seuil d'Alerte Personnalisé :** Optimisation du seuil de détection (30%) pour minimiser les faux négatifs, conformément aux exigences métier bancaires.

## 📊 Performances du Modèle
Le modèle a été entraîné sur le célèbre dataset *Credit Card Fraud Detection* (Kaggle).
* **Algorithme :** Random Forest Classifier
* **Gestion du déséquilibre :** SMOTE (Synthetic Minority Over-sampling Technique) appliqué **uniquement** sur les données d'entraînement.
* **Métrique Principale (AUC-ROC) :** **0.9604** *(Dépasse l'exigence initiale de > 0.95)*
* **Rappel (Recall) :** ~0.83

## 📂 Architecture du Projet
```text
fraud_detection/
│
├── app/                        # Application Web Flask
│   ├── models/                 # Modèles de base de données et wrapper ML
│   │   ├── db_models.py        # Schéma SQLite (SQLAlchemy)
│   │   ├── fraud_detector.py   # Classe d'inférence avec intégration SHAP
│   │   ├── saved_model.pkl     # Modèle Random Forest sérialisé
│   │   └── scaler.pkl          # StandardScaler sérialisé
│   ├── templates/              # Interfaces Utilisateur (HTML/Jinja2)
│   │   ├── index.html          # Portail d'analyse des fraudes
│   │   └── admin.html          # Dashboard des statistiques
│   ├── __init__.py             # Factory pattern Flask
│   └── routes.py               # Endpoints RESTful
│
├── ml/                         # Pipeline Machine Learning
│   ├── preprocess.py           # Nettoyage, Stratified Split et SMOTE
│   ├── train.py                # Entraînement et évaluation du modèle
│   └── evaluate.py             # Script de génération de la courbe AUC-ROC
│
├── data/                       # Données brutes (Non incluses sur Git)
│   └──creditcard.csv           # Données brutes (Non incluses sur Git)
```
## 🚀 Instructions d'Installation

```bash
git clone <ton_lien_github_ici>
cd fraud_detection

# Créer et activer l'environnement virtuel
python3 -m venv venv
source venv/bin/activate  # Sur Windows : venv\Scripts\activate.bat

# Installer les dépendances
pip install --upgrade pip
pip install -r requirements.txt

# Lancer l'application
python run.py