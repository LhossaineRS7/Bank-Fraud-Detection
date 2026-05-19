import joblib
import matplotlib.pyplot as plt
import os
from sklearn.metrics import roc_curve, auc
from ml.preprocess import load_and_preprocess_data


def main():
    # 1. Define paths safely
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, 'data', 'creditcard.csv')
    model_path = os.path.join(base_dir, 'app', 'models', 'saved_model.pkl')
    output_graph_path = os.path.join(base_dir, 'courbe_auc_roc.png')

    print("1. Chargement et prétraitement des données de test...")
    # Using your existing preprocessing pipeline to keep data split identical
    _, X_test, _, y_test = load_and_preprocess_data(csv_path)

    print("2. Chargement du modèle Random Forest...")
    model = joblib.load(model_path)

    print("3. Calcul des probabilités et des taux de faux/vrais positifs...")
    # Get probabilities for the positive class (Fraud)
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    print(f"-> Valeur AUC-ROC calculée : {roc_auc:.4f}")

    print("4. Génération de la courbe ROC...")
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'Random Forest (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Classifieur Aléatoire (AUC = 0.50)')

    # Styling to look professional for your Master's report
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Taux de Faux Positifs (FPR)')
    plt.ylabel('Taux de Vrais Positifs (TPR)')
    plt.title('Courbe ROC - Système de Détection de Fraude')
    plt.legend(loc="lower right")
    plt.grid(True, linestyle='--', alpha=0.6)

    # Save the file to disk
    plt.savefig(output_graph_path, dpi=300, bbox_inches='tight')
    print(f"✅ Succès ! Graphique sauvegardé sous : {output_graph_path}")


if __name__ == '__main__':
    main()