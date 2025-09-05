
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def load_data(badge_events_path, employees_path):
    """Load badge events and employee data from CSV files."""
    badge_events = pd.read_csv(badge_events_path)
    employees = pd.read_csv(employees_path)
    
    # Convert timestamp to datetime
    badge_events['timestamp'] = pd.to_datetime(badge_events['timestamp'])
    
    # Convert hire_date to datetime
    employees['hire_date'] = pd.to_datetime(employees['hire_date'])
    
    return badge_events, employees

def extract_features(badge_events_df, employees_df):
    """Extract features from badge events for anomaly detection."""
    # Merge badge events with employee data
    merged_data = badge_events_df.merge(employees_df, on='employee_id', how='left')
    
    # Extract time-based features
    merged_data['date'] = merged_data['timestamp'].dt.date
    merged_data['day_of_week'] = merged_data['timestamp'].dt.dayofweek
    merged_data['is_weekend'] = merged_data['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    merged_data['hour'] = merged_data['timestamp'].dt.hour
    merged_data['minute'] = merged_data['timestamp'].dt.minute
    
    # Define work hours
    merged_data['is_work_hours'] = merged_data['hour'].apply(lambda x: 1 if 8 <= x <= 18 else 0)
    merged_data['is_after_hours'] = merged_data['hour'].apply(lambda x: 1 if x >= 19 or x <= 6 else 0)
    
    # Calculate employee tenure at the time of badge event
    # Ensure hire_date is datetime
    merged_data['hire_date'] = pd.to_datetime(merged_data['hire_date'])
    
    # Calculate tenure days using a different approach
    merged_data['tenure_days'] = merged_data.apply(
        lambda row: (row['timestamp'].date() - row['hire_date'].date()).days,
        axis=1
    )
    
    return merged_data

def create_daily_employee_features(merged_data):
    """Create daily features for each employee."""
    # Group by employee and date
    daily_features = []
    
    for (emp_id, date), group in merged_data.groupby(['employee_id', 'date']):
        # Get entry and exit times
        entry_events = group[group['event_type'] == 'entry']
        exit_events = group[group['event_type'] == 'exit']
        
        # Skip if no entry or exit events
        if len(entry_events) == 0 or len(exit_events) == 0:
            continue
        
        # Calculate features
        first_entry = entry_events['timestamp'].min()
        last_exit = exit_events['timestamp'].max()
        
        # Duration in the building
        duration_minutes = (last_exit - first_entry).total_seconds() / 60
        
        # Count of entries and exits
        num_entries = len(entry_events)
        num_exits = len(exit_events)
        
        # Check for missing pairs (entry without exit or vice versa)
        missing_pairs = abs(num_entries - num_exits)
        
        # Check for rapid successive entries (potential tailgating)
        entry_timestamps = sorted(entry_events['timestamp'].tolist())
        rapid_entries = 0
        for i in range(1, len(entry_timestamps)):
            time_diff = (entry_timestamps[i] - entry_timestamps[i-1]).total_seconds()
            if time_diff < 10:  # Less than 10 seconds between entries
                rapid_entries += 1
        
        # Get employee info
        employee_info = group.iloc[0]
        
        daily_features.append({
            'employee_id': emp_id,
            'date': date,
            'first_entry_time': first_entry,
            'last_exit_time': last_exit,
            'duration_minutes': duration_minutes,
            'num_entries': num_entries,
            'num_exits': num_exits,
            'missing_pairs': missing_pairs,
            'rapid_entries': rapid_entries,
            'is_weekend': employee_info['is_weekend'],
            'department': employee_info['department'],
            'access_level': employee_info['access_level'],
            'tenure_days': employee_info['tenure_days']
        })
    
    return pd.DataFrame(daily_features)

def calculate_employee_baselines(daily_features_df):
    """Calculate baseline behavior for each employee."""
    # Group by employee
    employee_baselines = []
    
    for emp_id, group in daily_features_df.groupby('employee_id'):
        # Filter out weekends for baseline calculation
        weekday_data = group[group['is_weekend'] == 0]
        
        if len(weekday_data) == 0:
            continue
        
        # Calculate typical entry and exit times
        typical_entry_time = weekday_data['first_entry_time'].median()
        typical_exit_time = weekday_data['last_exit_time'].median()
        
        # Calculate typical duration
        typical_duration = weekday_data['duration_minutes'].median()
        
        # Calculate standard deviations
        entry_time_std = weekday_data['first_entry_time'].std().total_seconds() / 60  # in minutes
        exit_time_std = weekday_data['last_exit_time'].std().total_seconds() / 60  # in minutes
        duration_std = weekday_data['duration_minutes'].std()
        
        # Calculate typical number of entries and exits
        typical_entries = weekday_data['num_entries'].median()
        typical_exits = weekday_data['num_exits'].median()
        
        employee_baselines.append({
            'employee_id': emp_id,
            'typical_entry_time': typical_entry_time,
            'typical_exit_time': typical_exit_time,
            'typical_duration': typical_duration,
            'entry_time_std': entry_time_std,
            'exit_time_std': exit_time_std,
            'duration_std': duration_std,
            'typical_entries': typical_entries,
            'typical_exits': typical_exits,
            'weekend_access_rate': group['is_weekend'].mean()
        })
    
    return pd.DataFrame(employee_baselines)

def calculate_anomaly_features(daily_features_df, employee_baselines_df):
    """Calculate anomaly features by comparing daily behavior to baselines."""
    # Merge daily features with baselines
    merged = daily_features_df.merge(employee_baselines_df, on='employee_id', how='left')
    
    # Calculate deviations from typical behavior
    merged['entry_time_deviation_minutes'] = merged.apply(
        lambda row: (row['first_entry_time'] - row['typical_entry_time']).total_seconds() / 60 
        if pd.notnull(row['typical_entry_time']) else np.nan, 
        axis=1
    )
    
    merged['exit_time_deviation_minutes'] = merged.apply(
        lambda row: (row['last_exit_time'] - row['typical_exit_time']).total_seconds() / 60 
        if pd.notnull(row['typical_exit_time']) else np.nan, 
        axis=1
    )
    
    merged['duration_deviation'] = merged['duration_minutes'] - merged['typical_duration']
    
    # Calculate z-scores
    merged['entry_time_zscore'] = merged.apply(
        lambda row: row['entry_time_deviation_minutes'] / row['entry_time_std'] 
        if row['entry_time_std'] > 0 else 0, 
        axis=1
    )
    
    merged['exit_time_zscore'] = merged.apply(
        lambda row: row['exit_time_deviation_minutes'] / row['exit_time_std'] 
        if row['exit_time_std'] > 0 else 0, 
        axis=1
    )
    
    merged['duration_zscore'] = merged.apply(
        lambda row: row['duration_deviation'] / row['duration_std'] 
        if row['duration_std'] > 0 else 0, 
        axis=1
    )
    
    # Calculate entry/exit count anomalies
    merged['entry_count_deviation'] = merged['num_entries'] - merged['typical_entries']
    merged['exit_count_deviation'] = merged['num_exits'] - merged['typical_exits']
    
    # Weekend anomaly (accessing on weekend when typically doesn't)
    merged['weekend_anomaly'] = merged.apply(
        lambda row: 1 if row['is_weekend'] == 1 and row['weekend_access_rate'] < 0.1 else 0, 
        axis=1
    )
    
    return merged

def identify_anomalies(anomaly_features_df, threshold=2.5):
    """Identify anomalies based on calculated features and thresholds."""
    # Create a copy of the dataframe
    anomalies_df = anomaly_features_df.copy()
    
    # Flag anomalies based on z-scores
    anomalies_df['is_entry_time_anomaly'] = np.abs(anomalies_df['entry_time_zscore']) > threshold
    anomalies_df['is_exit_time_anomaly'] = np.abs(anomalies_df['exit_time_zscore']) > threshold
    anomalies_df['is_duration_anomaly'] = np.abs(anomalies_df['duration_zscore']) > threshold
    
    # Flag anomalies based on entry/exit counts
    anomalies_df['is_entry_count_anomaly'] = np.abs(anomalies_df['entry_count_deviation']) >= 2
    anomalies_df['is_exit_count_anomaly'] = np.abs(anomalies_df['exit_count_deviation']) >= 2
    
    # Flag missing pairs anomaly
    anomalies_df['is_missing_pairs_anomaly'] = anomalies_df['missing_pairs'] > 0
    
    # Flag tailgating anomaly
    anomalies_df['is_tailgating_anomaly'] = anomalies_df['rapid_entries'] > 0
    
    # Calculate overall anomaly score
    anomalies_df['anomaly_score'] = (
        anomalies_df['is_entry_time_anomaly'].astype(int) * 1 +
        anomalies_df['is_exit_time_anomaly'].astype(int) * 1 +
        anomalies_df['is_duration_anomaly'].astype(int) * 1 +
        anomalies_df['is_entry_count_anomaly'].astype(int) * 2 +
        anomalies_df['is_exit_count_anomaly'].astype(int) * 2 +
        anomalies_df['is_missing_pairs_anomaly'].astype(int) * 3 +
        anomalies_df['is_tailgating_anomaly'].astype(int) * 3 +
        anomalies_df['weekend_anomaly'].astype(int) * 2
    )
    
    # Flag as anomaly if score is above 0
    anomalies_df['is_anomaly'] = anomalies_df['anomaly_score'] > 0
    
    # Categorize anomaly types
    conditions = [
        (anomalies_df['is_entry_time_anomaly'] | anomalies_df['is_exit_time_anomaly']),
        (anomalies_df['is_missing_pairs_anomaly']),
        (anomalies_df['is_tailgating_anomaly']),
        (anomalies_df['weekend_anomaly'] == 1),
        (anomalies_df['is_duration_anomaly'])
    ]
    
    choices = [
        'Unusual Entry/Exit Time',
        'Missing Entry/Exit Pair',
        'Potential Tailgating',
        'Weekend Access',
        'Unusual Duration'
    ]
    
    anomalies_df['anomaly_type'] = np.select(conditions, choices, default='Multiple Issues')
    
    return anomalies_df
