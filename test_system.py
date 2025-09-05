

#!/usr/bin/env python3

import os
import pandas as pd
import matplotlib.pyplot as plt
from anomaly_detection.data.generate_data import generate_and_save_data
from anomaly_detection.utils.preprocessing import (
    load_data, extract_features, create_daily_employee_features,
    calculate_employee_baselines, calculate_anomaly_features, identify_anomalies
)

def test_data_generation():
    """Test data generation."""
    print("Testing data generation...")
    employees, badge_events = generate_and_save_data()
    print(f"Generated {len(employees)} employees and {len(badge_events)} badge events.")
    return employees, badge_events

def test_preprocessing(badge_events_df, employees_df):
    """Test data preprocessing."""
    print("Testing data preprocessing...")
    
    # Extract features
    merged_data = extract_features(badge_events_df, employees_df)
    print(f"Extracted features from {len(merged_data)} badge events.")
    
    # Create daily employee features
    daily_features = create_daily_employee_features(merged_data)
    print(f"Created {len(daily_features)} daily employee features.")
    
    # Calculate employee baselines
    employee_baselines = calculate_employee_baselines(daily_features)
    print(f"Calculated baselines for {len(employee_baselines)} employees.")
    
    # Calculate anomaly features
    anomaly_features = calculate_anomaly_features(daily_features, employee_baselines)
    print(f"Calculated anomaly features for {len(anomaly_features)} daily records.")
    
    return merged_data, daily_features, employee_baselines, anomaly_features

def test_anomaly_detection(anomaly_features_df):
    """Test anomaly detection."""
    print("Testing anomaly detection...")
    
    # Identify anomalies
    anomalies_df = identify_anomalies(anomaly_features_df)
    
    # Count anomalies
    num_anomalies = anomalies_df['is_anomaly'].sum()
    anomaly_rate = num_anomalies / len(anomalies_df) * 100
    
    print(f"Detected {num_anomalies} anomalies ({anomaly_rate:.2f}%).")
    
    # Print anomaly types
    anomaly_types = anomalies_df[anomalies_df['is_anomaly']]['anomaly_type'].value_counts()
    print("Anomaly types:")
    for anomaly_type, count in anomaly_types.items():
        print(f"  {anomaly_type}: {count}")
    
    return anomalies_df

def test_visualization(anomalies_df):
    """Test visualization."""
    print("Testing visualization...")
    
    # Create a simple bar chart of anomaly types
    plt.figure(figsize=(10, 6))
    anomaly_counts = anomalies_df[anomalies_df['is_anomaly']]['anomaly_type'].value_counts()
    anomaly_counts.plot(kind='bar')
    plt.title('Anomaly Distribution by Type')
    plt.xlabel('Anomaly Type')
    plt.ylabel('Count')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('test_visualization.png')
    print("Saved visualization to test_visualization.png")

def main():
    """Main function."""
    print("Starting test of anomaly detection system...")
    
    # Test data generation
    employees_df, badge_events_df = test_data_generation()
    
    # Test preprocessing
    merged_data, daily_features, employee_baselines, anomaly_features = test_preprocessing(
        badge_events_df, employees_df
    )
    
    # Test anomaly detection
    anomalies_df = test_anomaly_detection(anomaly_features)
    
    # Test visualization
    test_visualization(anomalies_df)
    
    print("Test completed successfully.")

if __name__ == "__main__":
    main()

