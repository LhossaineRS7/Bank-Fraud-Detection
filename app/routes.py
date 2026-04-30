from flask import Blueprint, request, jsonify, render_template
from app import detector

# Create a blueprint for our routes
bp = Blueprint('main', __name__)


@bp.route('/')
def index():
    """Renders the main input form (we will build this HTML next)."""
    return render_template('index.html')


@bp.route('/predict', methods=['POST'])
def predict():
    """Endpoint POST /predict retournant la probabilité de fraude en JSON"""
    try:
        # In a real app, data comes from the form or JSON request
        data = request.get_json() if request.is_json else request.form

        # Extract features (In our test, we'll just mock V1-V28 with zeros if they are missing)
        amount = float(data.get('amount', 0.0))
        time = float(data.get('time', 0.0))

        # Extract V1 to V28, defaulting to 0.0 for testing
        pca_features = [float(data.get(f'V{i}', 0.0)) for i in range(1, 29)]

        # Run the model!
        result = detector.predict(amount, time, pca_features)

        return jsonify(result), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 400