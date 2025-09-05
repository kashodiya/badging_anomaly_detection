
import pandas as pd
import numpy as np
import datetime
import random
import os

def generate_employee_data(num_employees=50):
    """Generate employee data with IDs, names, departments, and access levels."""
    departments = ['IT', 'HR', 'Finance', 'Marketing', 'Operations', 'R&D', 'Sales', 'Executive']
    access_levels = ['Basic', 'Standard', 'Extended', 'Admin', 'Executive']
    
    employees = []
    for i in range(1, num_employees + 1):
        emp_id = f"EMP{i:04d}"
        first_names = ['John', 'Jane', 'Michael', 'Emily', 'David', 'Sarah', 'Robert', 'Lisa', 
                      'William', 'Emma', 'James', 'Olivia', 'Daniel', 'Sophia', 'Matthew', 'Ava']
        last_names = ['Smith', 'Johnson', 'Williams', 'Jones', 'Brown', 'Davis', 'Miller', 'Wilson',
                     'Moore', 'Taylor', 'Anderson', 'Thomas', 'Jackson', 'White', 'Harris', 'Martin']
        
        first_name = random.choice(first_names)
        last_name = random.choice(last_names)
        department = random.choice(departments)
        access_level = random.choice(access_levels)
        
        employees.append({
            'employee_id': emp_id,
            'first_name': first_name,
            'last_name': last_name,
            'department': department,
            'access_level': access_level,
            'hire_date': datetime.date(2020, random.randint(1, 12), random.randint(1, 28))
        })
    
    return pd.DataFrame(employees)

def generate_normal_badge_events(employees_df, start_date, end_date, anomaly_rate=0.05):
    """Generate normal badge events for employees."""
    date_range = pd.date_range(start=start_date, end=end_date)
    badge_events = []
    
    for _, employee in employees_df.iterrows():
        emp_id = employee['employee_id']
        
        # Define typical work schedule (9 AM - 5 PM)
        typical_entry_hour = 9
        typical_exit_hour = 17
        
        # Generate badge events for each workday
        for date in date_range:
            # Skip weekends
            if date.weekday() >= 5:  # 5 = Saturday, 6 = Sunday
                continue
                
            # Normal entry time (around 9 AM with some variation)
            entry_variation = np.random.normal(0, 20)  # Standard deviation of 20 minutes
            entry_time = datetime.datetime.combine(
                date.date(), 
                datetime.time(typical_entry_hour, 0)
            ) + datetime.timedelta(minutes=entry_variation)
            
            # Normal exit time (around 5 PM with some variation)
            exit_variation = np.random.normal(0, 20)  # Standard deviation of 20 minutes
            exit_time = datetime.datetime.combine(
                date.date(), 
                datetime.time(typical_exit_hour, 0)
            ) + datetime.timedelta(minutes=exit_variation)
            
            # Add entry event
            badge_events.append({
                'employee_id': emp_id,
                'timestamp': entry_time,
                'event_type': 'entry',
                'location': 'Main Entrance',
                'device_id': 'DEV001'
            })
            
            # Add exit event
            badge_events.append({
                'employee_id': emp_id,
                'timestamp': exit_time,
                'event_type': 'exit',
                'location': 'Main Entrance',
                'device_id': 'DEV001'
            })
    
    return pd.DataFrame(badge_events)

def inject_anomalies(badge_events_df, employees_df, anomaly_rate=0.05):
    """Inject various types of anomalies into the badge events."""
    badge_events = badge_events_df.copy()
    
    # 1. Unusual Entry/Exit Patterns
    num_anomalies = int(len(badge_events) * anomaly_rate)
    anomaly_indices = np.random.choice(len(badge_events), num_anomalies, replace=False)
    
    for idx in anomaly_indices:
        anomaly_type = random.choice([
            'unusual_time', 'missing_exit', 'multiple_entries', 
            'weekend_access', 'after_hours', 'tailgating'
        ])
        
        if anomaly_type == 'unusual_time':
            # Change entry/exit time to unusual hours
            if badge_events.loc[idx, 'event_type'] == 'entry':
                # Very early entry (3-5 AM)
                new_hour = random.randint(3, 5)
            else:
                # Very late exit (10 PM - 1 AM)
                new_hour = random.randint(22, 25) % 24
                
            old_timestamp = badge_events.loc[idx, 'timestamp']
            new_timestamp = old_timestamp.replace(hour=new_hour)
            badge_events.loc[idx, 'timestamp'] = new_timestamp
            
        elif anomaly_type == 'missing_exit':
            # Remove exit event
            if badge_events.loc[idx, 'event_type'] == 'exit':
                badge_events = badge_events.drop(idx)
                
        elif anomaly_type == 'multiple_entries':
            # Add multiple entries in quick succession
            if badge_events.loc[idx, 'event_type'] == 'entry':
                timestamp = badge_events.loc[idx, 'timestamp']
                employee_id = badge_events.loc[idx, 'employee_id']
                
                # Add 2-3 more entries within 5 minutes
                for i in range(random.randint(2, 3)):
                    new_entry = badge_events.loc[idx].copy()
                    new_entry['timestamp'] = timestamp + datetime.timedelta(minutes=i+1)
                    badge_events = pd.concat([badge_events, pd.DataFrame([new_entry])], ignore_index=True)
                    
        elif anomaly_type == 'weekend_access':
            # Change date to weekend
            old_timestamp = badge_events.loc[idx, 'timestamp']
            # Find the next Saturday
            days_until_saturday = (5 - old_timestamp.weekday()) % 7
            new_timestamp = old_timestamp + datetime.timedelta(days=days_until_saturday)
            badge_events.loc[idx, 'timestamp'] = new_timestamp
            
        elif anomaly_type == 'after_hours':
            # Access during late night hours
            old_timestamp = badge_events.loc[idx, 'timestamp']
            new_timestamp = old_timestamp.replace(hour=random.randint(23, 24) % 24, 
                                                minute=random.randint(0, 59))
            badge_events.loc[idx, 'timestamp'] = new_timestamp
            
        elif anomaly_type == 'tailgating':
            # Multiple entries with same badge in quick succession
            if badge_events.loc[idx, 'event_type'] == 'entry':
                timestamp = badge_events.loc[idx, 'timestamp']
                employee_id = badge_events.loc[idx, 'employee_id']
                
                # Add 2-3 more entries within 10 seconds (suggesting tailgating)
                for i in range(random.randint(2, 3)):
                    new_entry = badge_events.loc[idx].copy()
                    new_entry['timestamp'] = timestamp + datetime.timedelta(seconds=i*3)
                    badge_events = pd.concat([badge_events, pd.DataFrame([new_entry])], ignore_index=True)
    
    # 2. Unauthorized Building Access (terminated employees still accessing)
    # Select a few employees to be "terminated"
    num_terminated = max(1, int(len(employees_df) * 0.05))
    terminated_employees = np.random.choice(employees_df['employee_id'].values, num_terminated)
    
    # Add some entries for terminated employees
    for emp_id in terminated_employees:
        # Get a random date from the dataset
        random_date = badge_events['timestamp'].sample(1).iloc[0].date()
        # Add entry after termination date
        termination_date = random_date - datetime.timedelta(days=random.randint(5, 20))
        
        # Add unauthorized access events after termination
        for _ in range(random.randint(1, 3)):
            unauthorized_date = termination_date + datetime.timedelta(days=random.randint(1, 10))
            unauthorized_time = datetime.datetime.combine(
                unauthorized_date,
                datetime.time(random.randint(18, 23), random.randint(0, 59))
            )
            
            unauthorized_entry = {
                'employee_id': emp_id,
                'timestamp': unauthorized_time,
                'event_type': 'entry',
                'location': 'Main Entrance',
                'device_id': 'DEV001'
            }
            
            badge_events = pd.concat([badge_events, pd.DataFrame([unauthorized_entry])], ignore_index=True)
    
    # Sort by timestamp
    badge_events = badge_events.sort_values('timestamp').reset_index(drop=True)
    
    return badge_events

def generate_and_save_data():
    """Generate and save all necessary data for the anomaly detection system."""
    # Create data directory if it doesn't exist
    os.makedirs('data_files', exist_ok=True)
    
    # Generate employee data
    print("Generating employee data...")
    employees = generate_employee_data(num_employees=50)
    employees.to_csv('data_files/employees.csv', index=False)
    
    # Generate badge events
    print("Generating badge events...")
    start_date = '2024-01-01'
    end_date = '2024-03-31'
    badge_events = generate_normal_badge_events(employees, start_date, end_date)
    
    # Inject anomalies
    print("Injecting anomalies...")
    badge_events_with_anomalies = inject_anomalies(badge_events, employees)
    badge_events_with_anomalies.to_csv('data_files/badge_events.csv', index=False)
    
    print(f"Data generation complete. Files saved to data_files/")
    print(f"Total employees: {len(employees)}")
    print(f"Total badge events: {len(badge_events_with_anomalies)}")
    
    return employees, badge_events_with_anomalies

if __name__ == "__main__":
    generate_and_save_data()
