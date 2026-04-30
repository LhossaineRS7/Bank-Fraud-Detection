import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
# We import the pipeline we just built!
from preprocess import load_and_preprocess_data

def train_and_evaluate():
    print("1. Executing Preprocessing Pipeline (SMOTE might take a minute)...")
    # Using paths relative to the root project directory
    X_train, X_test, y_train, y_test = load_and_preprocess_data('data/creditcard.csv')

    print("\n2. Initializing Random Forest Classifier...")
    # n_estimators=50 for a good balance of speed and accuracy during development.
    # n_jobs=-1 tells the model to use all your computer's CPU cores to train faster.
    rf_model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)

    print("3. Training the model on the SMOTE-balanced training data...")
    rf_model.fit(X_train, y_train)

    print("4. Evaluating the model on the UNSEEN, real test data...")
    # The model makes hard predictions (0 or 1)
    y_pred = rf_model.predict(X_test)
    # The model calculates the probability of fraud (0.0 to 1.0) - needed for AUC-ROC
    y_prob = rf_model.predict_proba(X_test)[:, 1]

    print("\n=========================================")
    print("      MODEL EVALUATION METRICS           ")
    print("=========================================")
    # These are the exact metrics required by the Étape 2 specification
    print(f"Précision (Precision): {precision_score(y_test, y_pred):.4f}")
    print(f"Rappel (Recall):       {recall_score(y_test, y_pred):.4f}")
    print(f"F1-score:              {f1_score(y_test, y_pred):.4f}")
    print(f"AUC-ROC:               {roc_auc_score(y_test, y_prob):.4f}")
    print("\nMatrice de Confusion (Confusion Matrix):")
    print(confusion_matrix(y_test, y_pred))
    print("=========================================")

    print("\n5. Serializing and saving the model...")
    # Ensuring the directory exists
    os.makedirs('app/models', exist_ok=True)
    # Saving the model using joblib as required
    joblib.dump(rf_model, 'app/models/saved_model.pkl')
    print("Success: Model saved to 'app/models/saved_model.pkl'.")

if __name__ == "__main__":
    train_and_evaluate()