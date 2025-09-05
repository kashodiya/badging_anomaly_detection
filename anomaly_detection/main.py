

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Import custom modules
from anomaly_detection.data.generate_data import generate_and_save_data
from anomaly_detection.utils.preprocessing import (
    load_data, extract_features, create_daily_employee_features,
    calculate_employee_baselines, calculate_anomaly_features, identify_anomalies
)
from anomaly_detection.models.anomaly_models import (
    train_unsupervised_model, train_supervised_model,
    UnsupervisedAnomalyDetector, SupervisedAnomalyDetector
)

def setup_directories():
    """Create necessary directories for the project."""
    directories = [
        'data_files',
        'models',
        'results',
        'visualizations'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        
    print("Directories created successfully.")

def generate_data():
    """Generate synthetic badge data for anomaly detection."""
    print("Generating synthetic badge data...")
    employees, badge_events = generate_and_save_data()
    print(f"Data generation complete. {len(employees)} employees and {len(badge_events)} badge events generated.")
    
    return employees, badge_events

def preprocess_data(badge_events_df, employees_df):
    """Preprocess the data and extract features for anomaly detection."""
    print("Preprocessing data and extracting features...")
    
    # Extract features
    merged_data = extract_features(badge_events_df, employees_df)
    
    # Create daily employee features
    daily_features = create_daily_employee_features(merged_data)
    
    # Calculate employee baselines
    employee_baselines = calculate_employee_baselines(daily_features)
    
    # Calculate anomaly features
    anomaly_features = calculate_anomaly_features(daily_features, employee_baselines)
    
    print(f"Preprocessing complete. {len(daily_features)} daily records processed.")
    
    return merged_data, daily_features, employee_baselines, anomaly_features

def detect_anomalies(anomaly_features_df, threshold=2.5):
    """Detect anomalies using rule-based approach."""
    print("Detecting anomalies using rule-based approach...")
    
    # Identify anomalies
    anomalies_df = identify_anomalies(anomaly_features_df, threshold=threshold)
    
    # Count anomalies
    num_anomalies = anomalies_df['is_anomaly'].sum()
    anomaly_rate = num_anomalies / len(anomalies_df) * 100
    
    print(f"Anomaly detection complete. {num_anomalies} anomalies detected ({anomaly_rate:.2f}%).")
    
    return anomalies_df

def train_models(anomaly_features_df, anomalies_df):
    """Train machine learning models for anomaly detection."""
    print("Training machine learning models...")
    
    # Select features for model training
    feature_columns = [
        'entry_time_zscore', 'exit_time_zscore', 'duration_zscore',
        'entry_count_deviation', 'exit_count_deviation', 'missing_pairs',
        'rapid_entries', 'is_weekend', 'tenure_days'
    ]
    
    # Prepare data for model training
    X = anomaly_features_df[feature_columns]
    y = anomalies_df['is_anomaly']
    
    # Train unsupervised model
    unsupervised_model, unsupervised_results = train_unsupervised_model(
        X, model_path='models/unsupervised_model.pkl'
    )
    
    # Train supervised model
    supervised_model, supervised_results, evaluation = train_supervised_model(
        X, y, model_path='models/supervised_model.pkl'
    )
    
    print("Model training complete.")
    print(f"Unsupervised model detected {unsupervised_results['unsupervised_anomaly'].sum()} anomalies.")
    print(f"Supervised model detected {supervised_results['supervised_anomaly'].sum()} anomalies.")
    print(f"Supervised model evaluation:")
    print(f"  Accuracy: {evaluation['classification_report']['accuracy']:.4f}")
    # Get the key for the positive class (could be '1' or 'True')
    pos_class = str(True) if str(True) in evaluation['classification_report'] else '1'
    
    print(f"  Precision: {evaluation['classification_report'][pos_class]['precision']:.4f}")
    print(f"  Recall: {evaluation['classification_report'][pos_class]['recall']:.4f}")
    print(f"  F1-score: {evaluation['classification_report'][pos_class]['f1-score']:.4f}")
    
    return unsupervised_model, supervised_model, unsupervised_results, supervised_results, evaluation

def generate_visualizations(anomalies_df, unsupervised_results, supervised_results, supervised_model=None):
    """Generate visualizations for anomaly detection results."""
    print("Generating visualizations...")
    
    # Create visualizations directory
    os.makedirs('visualizations', exist_ok=True)
    
    # 1. Anomaly distribution by type
    plt.figure(figsize=(12, 6))
    anomaly_counts = anomalies_df[anomalies_df['is_anomaly']]['anomaly_type'].value_counts()
    sns.barplot(x=anomaly_counts.index, y=anomaly_counts.values)
    plt.title('Anomaly Distribution by Type')
    plt.xlabel('Anomaly Type')
    plt.ylabel('Count')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('visualizations/anomaly_distribution.png')
    
    # 2. Anomaly score distribution
    plt.figure(figsize=(12, 6))
    sns.histplot(anomalies_df['anomaly_score'], bins=20, kde=True)
    plt.title('Anomaly Score Distribution')
    plt.xlabel('Anomaly Score')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig('visualizations/anomaly_score_distribution.png')
    
    # 3. Comparison of detection methods
    plt.figure(figsize=(12, 6))
    
    # Create a new dataframe for comparison
    comparison_df = pd.DataFrame({
        'Rule-based': anomalies_df['is_anomaly'],
        'Unsupervised': unsupervised_results['unsupervised_anomaly'],
        'Supervised': supervised_results['supervised_anomaly']
    })
    
    # Calculate counts
    comparison_counts = comparison_df.sum()
    
    sns.barplot(x=comparison_counts.index, y=comparison_counts.values)
    plt.title('Comparison of Anomaly Detection Methods')
    plt.xlabel('Method')
    plt.ylabel('Number of Anomalies Detected')
    plt.tight_layout()
    plt.savefig('visualizations/detection_method_comparison.png')
    
    # 4. Feature importance for supervised model
    if hasattr(supervised_model, 'feature_importances_'):
        plt.figure(figsize=(12, 6))
        feature_importance = supervised_model.feature_importances_
        feature_importance.sort_values().plot(kind='barh')
        plt.title('Feature Importance for Anomaly Detection')
        plt.xlabel('Importance')
        plt.tight_layout()
        plt.savefig('visualizations/feature_importance.png')
    
    print("Visualizations generated successfully.")

def generate_reports(anomalies_df, unsupervised_results, supervised_results, evaluation):
    """Generate reports for anomaly detection results."""
    print("Generating reports...")
    
    # Create results directory
    os.makedirs('results', exist_ok=True)
    
    # 1. Anomaly summary report
    anomaly_summary = pd.DataFrame({
        'Anomaly Type': anomalies_df[anomalies_df['is_anomaly']]['anomaly_type'].value_counts().index,
        'Count': anomalies_df[anomalies_df['is_anomaly']]['anomaly_type'].value_counts().values
    })
    
    anomaly_summary.to_csv('results/anomaly_summary.csv', index=False)
    
    # 2. Detailed anomalies report
    detailed_anomalies = anomalies_df[anomalies_df['is_anomaly']].copy()
    detailed_anomalies = detailed_anomalies[[
        'employee_id', 'date', 'anomaly_type', 'anomaly_score',
        'first_entry_time', 'last_exit_time', 'duration_minutes',
        'num_entries', 'num_exits', 'missing_pairs', 'rapid_entries',
        'is_weekend', 'department', 'access_level'
    ]]
    
    detailed_anomalies.to_csv('results/detailed_anomalies.csv', index=False)
    
    # 3. Model comparison report
    comparison_df = pd.DataFrame({
        'Rule-based': anomalies_df['is_anomaly'],
        'Unsupervised': unsupervised_results['unsupervised_anomaly'],
        'Supervised': supervised_results['supervised_anomaly']
    })
    
    # Calculate agreement between methods
    agreement_matrix = pd.DataFrame(index=['Rule-based', 'Unsupervised', 'Supervised'], 
                                   columns=['Rule-based', 'Unsupervised', 'Supervised'])
    
    for i in agreement_matrix.index:
        for j in agreement_matrix.columns:
            if i == j:
                agreement_matrix.loc[i, j] = 1.0
            else:
                agreement = (comparison_df[i] == comparison_df[j]).mean()
                agreement_matrix.loc[i, j] = agreement
    
    agreement_matrix.to_csv('results/model_agreement.csv')
    
    # 4. Supervised model evaluation report
    # Get the key for the positive class (could be '1' or 'True')
    pos_class = str(True) if str(True) in evaluation['classification_report'] else '1'
    
    eval_report = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-score'],
        'Value': [
            evaluation['classification_report']['accuracy'],
            evaluation['classification_report'][pos_class]['precision'],
            evaluation['classification_report'][pos_class]['recall'],
            evaluation['classification_report'][pos_class]['f1-score']
        ]
    })
    
    eval_report.to_csv('results/supervised_model_evaluation.csv', index=False)
    
    print("Reports generated successfully.")

def main():
    """Main function to run the anomaly detection system."""
    print("Starting badge data anomaly detection system...")
    
    # Setup directories
    setup_directories()
    
    # Check if data exists, if not generate it
    if not os.path.exists('data_files/badge_events.csv') or not os.path.exists('data_files/employees.csv'):
        employees_df, badge_events_df = generate_data()
    else:
        # Load existing data
        badge_events_df, employees_df = load_data('data_files/badge_events.csv', 'data_files/employees.csv')
    
    # Preprocess data
    merged_data, daily_features, employee_baselines, anomaly_features = preprocess_data(badge_events_df, employees_df)
    
    # Detect anomalies using rule-based approach
    anomalies_df = detect_anomalies(anomaly_features)
    
    # Train models
    unsupervised_model, supervised_model, unsupervised_results, supervised_results, evaluation = train_models(
        anomaly_features, anomalies_df
    )
    
    # Generate visualizations
    generate_visualizations(anomalies_df, unsupervised_results, supervised_results, supervised_model)
    
    # Generate reports
    generate_reports(anomalies_df, unsupervised_results, supervised_results, evaluation)
    
    print("Anomaly detection system completed successfully.")

if __name__ == "__main__":
    main()

