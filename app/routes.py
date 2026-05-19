from flask import Blueprint, request, jsonify, render_template
from app import detector
from app.models.db_models import db, TransactionLog  # Added imports

bp = Blueprint('main', __name__)


@bp.route('/')
def index():
    return render_template('index.html')


@bp.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json() if request.is_json else request.form

        amount = float(data.get('amount', 0.0))
        time = float(data.get('time', 0.0))
        pca_features = [float(data.get(f'V{i}', 0.0)) for i in range(1, 29)]

        # 1. Run the model
        result = detector.predict(amount, time, pca_features)

        # 2. Save the transaction and prediction to the SQLite Database
        new_log = TransactionLog(
            amount=amount,
            time_feature=time,
            fraud_probability=result['fraud_probability'],
            is_fraud=result['is_fraud']
        )
        db.session.add(new_log)
        db.session.commit()  # Save to disk

        return jsonify(result), 200

    except Exception as e:
        print(f"❌ ERREUR API: {str(e)}")
        return jsonify({"error": str(e)}), 400


# Let's also quickly add the History endpoint required by the project!
@bp.route('/history', methods=['GET'])
def history():
    """Endpoint GET /history listant les 50 dernières prédictions"""
    # Fetch the last 50 logs from the database, ordered by newest first
    logs = TransactionLog.query.order_by(TransactionLog.timestamp.desc()).limit(50).all()
    return jsonify([log.to_dict() for log in logs]), 200


@bp.route('/stats', methods=['GET'])
def stats():
    """Endpoint GET /stats affichant les statistiques du modèle"""
    # Count records in our SQLite database
    total = TransactionLog.query.count()
    frauds = TransactionLog.query.filter_by(is_fraud=True).count()
    normals = total - frauds

    return jsonify({
        "total_transactions": total,
        "frauds_detected": frauds,
        "normals_detected": normals,
        "fraud_rate_percentage": round((frauds / total * 100), 2) if total > 0 else 0
    }), 200


@bp.route('/admin')
def admin_dashboard():
    """Dashboard admin pour visualiser les statistiques"""
    return render_template('admin.html')