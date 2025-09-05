

from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
import os
import sys
import json
from datetime import datetime, timedelta
import joblib

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import custom modules
from utils.preprocessing import (
    extract_features, create_daily_employee_features,
    calculate_employee_baselines, calculate_anomaly_features, identify_anomalies
)
from models.anomaly_models import UnsupervisedAnomalyDetector, SupervisedAnomalyDetector

app = Flask(__name__)

# Global variables
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data_files')
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')

# Load models
def load_models():
    """Load trained models."""
    models = {}
    
    # Check if models exist
    unsupervised_path = os.path.join(MODELS_DIR, 'unsupervised_model.pkl')
    supervised_path = os.path.join(MODELS_DIR, 'supervised_model.pkl')
    
    if os.path.exists(unsupervised_path):
        models['unsupervised'] = joblib.load(unsupervised_path)
    
    if os.path.exists(supervised_path):
        models['supervised'] = joblib.load(supervised_path)
    
    return models

# Load employee data
def load_employee_data():
    """Load employee data."""
    employees_path = os.path.join(DATA_DIR, 'employees.csv')
    
    if os.path.exists(employees_path):
        return pd.read_csv(employees_path)
    else:
        return None

# Routes
@app.route('/')
def index():
    """Render the home page."""
    return render_template('index.html')

@app.route('/api/anomalies', methods=['GET'])
def get_anomalies():
    """Get all detected anomalies."""
    anomalies_path = os.path.join(RESULTS_DIR, 'detailed_anomalies.csv')
    
    if os.path.exists(anomalies_path):
        anomalies_df = pd.read_csv(anomalies_path)
        
        # Convert to JSON
        anomalies = anomalies_df.to_dict(orient='records')
        
        return jsonify({
            'status': 'success',
            'data': anomalies,
            'count': len(anomalies)
        })
    else:
        return jsonify({
            'status': 'error',
            'message': 'No anomalies found. Please run the anomaly detection system first.'
        }), 404

@app.route('/api/anomalies/summary', methods=['GET'])
def get_anomaly_summary():
    """Get summary of detected anomalies."""
    summary_path = os.path.join(RESULTS_DIR, 'anomaly_summary.csv')
    
    if os.path.exists(summary_path):
        summary_df = pd.read_csv(summary_path)
        
        # Convert to JSON
        summary = summary_df.to_dict(orient='records')
        
        return jsonify({
            'status': 'success',
            'data': summary
        })
    else:
        return jsonify({
            'status': 'error',
            'message': 'No anomaly summary found. Please run the anomaly detection system first.'
        }), 404

@app.route('/api/anomalies/employee/<employee_id>', methods=['GET'])
def get_employee_anomalies(employee_id):
    """Get anomalies for a specific employee."""
    anomalies_path = os.path.join(RESULTS_DIR, 'detailed_anomalies.csv')
    
    if os.path.exists(anomalies_path):
        anomalies_df = pd.read_csv(anomalies_path)
        
        # Filter by employee ID
        employee_anomalies = anomalies_df[anomalies_df['employee_id'] == employee_id]
        
        if len(employee_anomalies) > 0:
            # Convert to JSON
            anomalies = employee_anomalies.to_dict(orient='records')
            
            return jsonify({
                'status': 'success',
                'data': anomalies,
                'count': len(anomalies)
            })
        else:
            return jsonify({
                'status': 'success',
                'data': [],
                'count': 0,
                'message': f'No anomalies found for employee {employee_id}.'
            })
    else:
        return jsonify({
            'status': 'error',
            'message': 'No anomalies found. Please run the anomaly detection system first.'
        }), 404

@app.route('/api/detect', methods=['POST'])
def detect_anomalies():
    """Detect anomalies in new badge events."""
    try:
        # Get data from request
        data = request.json
        
        if not data or 'badge_events' not in data:
            return jsonify({
                'status': 'error',
                'message': 'No badge events provided.'
            }), 400
        
        # Load models
        models = load_models()
        if not models:
            return jsonify({
                'status': 'error',
                'message': 'No trained models found. Please run the anomaly detection system first.'
            }), 500
        
        # Load employee data
        employees_df = load_employee_data()
        if employees_df is None:
            return jsonify({
                'status': 'error',
                'message': 'No employee data found. Please run the anomaly detection system first.'
            }), 500
        
        # Convert badge events to DataFrame
        badge_events_df = pd.DataFrame(data['badge_events'])
        
        # Convert timestamp to datetime
        badge_events_df['timestamp'] = pd.to_datetime(badge_events_df['timestamp'])
        
        # Convert hire_date to datetime
        employees_df['hire_date'] = pd.to_datetime(employees_df['hire_date'])
        
        # Preprocess data
        merged_data = extract_features(badge_events_df, employees_df)
        daily_features = create_daily_employee_features(merged_data)
        
        # Load employee baselines if available, otherwise calculate them
        baselines_path = os.path.join(DATA_DIR, 'employee_baselines.csv')
        if os.path.exists(baselines_path):
            employee_baselines = pd.read_csv(baselines_path)
            # Convert datetime columns
            datetime_cols = ['typical_entry_time', 'typical_exit_time']
            for col in datetime_cols:
                if col in employee_baselines.columns:
                    employee_baselines[col] = pd.to_datetime(employee_baselines[col])
        else:
            employee_baselines = calculate_employee_baselines(daily_features)
        
        # Calculate anomaly features
        anomaly_features = calculate_anomaly_features(daily_features, employee_baselines)
        
        # Detect anomalies using rule-based approach
        anomalies_df = identify_anomalies(anomaly_features)
        
        # Use ML models for additional detection
        if 'unsupervised' in models:
            # Select features for model
            feature_columns = [
                'entry_time_zscore', 'exit_time_zscore', 'duration_zscore',
                'entry_count_deviation', 'exit_count_deviation', 'missing_pairs',
                'rapid_entries', 'is_weekend', 'tenure_days'
            ]
            
            # Prepare data
            X = anomaly_features[feature_columns]
            
            # Predict anomalies
            unsupervised_predictions = models['unsupervised'].predict(X)
            unsupervised_scores = models['unsupervised'].decision_function(X)
            
            # Add to results
            anomalies_df['unsupervised_anomaly'] = unsupervised_predictions
            anomalies_df['unsupervised_score'] = unsupervised_scores
        
        if 'supervised' in models:
            # Select features for model
            feature_columns = [
                'entry_time_zscore', 'exit_time_zscore', 'duration_zscore',
                'entry_count_deviation', 'exit_count_deviation', 'missing_pairs',
                'rapid_entries', 'is_weekend', 'tenure_days'
            ]
            
            # Prepare data
            X = anomaly_features[feature_columns]
            
            # Predict anomalies
            supervised_predictions = models['supervised'].predict(X)
            supervised_probabilities = models['supervised'].predict_proba(X)[:, 1]
            
            # Add to results
            anomalies_df['supervised_anomaly'] = supervised_predictions
            anomalies_df['supervised_probability'] = supervised_probabilities
        
        # Filter anomalies
        detected_anomalies = anomalies_df[anomalies_df['is_anomaly'] == True].copy()
        
        # Prepare response
        if len(detected_anomalies) > 0:
            # Convert datetime columns to string for JSON serialization
            for col in detected_anomalies.select_dtypes(include=['datetime64']).columns:
                detected_anomalies[col] = detected_anomalies[col].astype(str)
            
            # Convert to JSON
            anomalies = detected_anomalies.to_dict(orient='records')
            
            return jsonify({
                'status': 'success',
                'data': anomalies,
                'count': len(anomalies),
                'message': f'Found {len(anomalies)} anomalies.'
            })
        else:
            return jsonify({
                'status': 'success',
                'data': [],
                'count': 0,
                'message': 'No anomalies detected.'
            })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Error detecting anomalies: {str(e)}'
        }), 500

@app.route('/api/employees', methods=['GET'])
def get_employees():
    """Get all employees."""
    employees_path = os.path.join(DATA_DIR, 'employees.csv')
    
    if os.path.exists(employees_path):
        employees_df = pd.read_csv(employees_path)
        
        # Convert to JSON
        employees = employees_df.to_dict(orient='records')
        
        return jsonify({
            'status': 'success',
            'data': employees,
            'count': len(employees)
        })
    else:
        return jsonify({
            'status': 'error',
            'message': 'No employee data found. Please run the anomaly detection system first.'
        }), 404

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates'), exist_ok=True)
    
    # Create static directory if it doesn't exist
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static'), exist_ok=True)
    
    # Run the app
    app.run(host='0.0.0.0', port=57119, debug=True)

