

# Badge Anomaly Detection System

A comprehensive system for detecting anomalies in employee electronic badging data using machine learning and rule-based approaches.

## Overview

This system is designed to identify unusual patterns and potential security issues in employee badge access data. It can detect various types of anomalies, including:

1. **Unusual Entry/Exit Patterns** - Employees with significantly different entry/exit times compared to their typical patterns
2. **Unauthorized Building Access** - Access attempts during unusual hours or by terminated employees
3. **Tailgating Detection** - Multiple entries in quick succession suggesting unauthorized access
4. **Weekend/After-Hours Access** - Unusual access during weekends or after normal business hours
5. **Missing Entry/Exit Pairs** - Instances where an employee has an entry without a corresponding exit (or vice versa)

## System Architecture

The system consists of the following components:

- **Data Generation** - Creates synthetic badge data for demonstration purposes
- **Data Preprocessing** - Extracts features from raw badge data
- **Anomaly Detection** - Uses both rule-based and machine learning approaches
- **Web Interface** - Provides a dashboard for monitoring and investigating anomalies
- **API** - Allows programmatic access to the anomaly detection system

## Technologies Used

- **Python** - Core programming language
- **Pandas & NumPy** - Data manipulation and analysis
- **Scikit-learn** - Machine learning models for anomaly detection
- **Flask** - Web framework for the API and dashboard
- **Bootstrap & Chart.js** - Frontend components for the dashboard

## Getting Started

### Prerequisites

- Python 3.8+
- pip package manager

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/badge-anomaly-detection.git
cd badge-anomaly-detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Generate synthetic data:
```bash
python -m anomaly_detection.main
```

4. Start the web server:
```bash
python -m anomaly_detection.api.app
```

5. Access the dashboard at http://localhost:51474

## Usage

### Running the Anomaly Detection System

To run the complete anomaly detection pipeline:

```bash
python -m anomaly_detection.main
```

This will:
1. Generate synthetic badge data (if not already present)
2. Preprocess the data and extract features
3. Detect anomalies using rule-based approach
4. Train machine learning models for anomaly detection
5. Generate visualizations and reports

### Using the API

The system provides a REST API for programmatic access:

- `GET /api/anomalies` - Get all detected anomalies
- `GET /api/anomalies/summary` - Get summary of detected anomalies
- `GET /api/anomalies/employee/{employee_id}` - Get anomalies for a specific employee
- `POST /api/detect` - Detect anomalies in new badge events
- `GET /api/employees` - Get all employees

Example API request:

```bash
curl -X POST -H "Content-Type: application/json" -d '{
  "badge_events": [
    {
      "employee_id": "EMP0001",
      "timestamp": "2024-01-01T03:15:00",
      "event_type": "entry",
      "location": "Main Entrance",
      "device_id": "DEV001"
    },
    {
      "employee_id": "EMP0001",
      "timestamp": "2024-01-01T12:30:00",
      "event_type": "exit",
      "location": "Main Entrance",
      "device_id": "DEV001"
    }
  ]
}' http://localhost:51474/api/detect
```

## Anomaly Detection Methods

The system uses multiple approaches to detect anomalies:

### 1. Rule-Based Detection

- Compares employee behavior to their historical patterns
- Calculates z-scores for entry times, exit times, and duration
- Identifies missing entry/exit pairs and rapid successive entries
- Flags weekend access for employees who don't typically work weekends

### 2. Unsupervised Learning

- Uses Isolation Forest and DBSCAN algorithms
- Identifies outliers in the feature space without requiring labeled data
- Effective for detecting novel anomaly patterns

### 3. Supervised Learning

- Uses Random Forest classifier
- Requires labeled anomaly data for training
- Provides probability scores and feature importance

## Customization

### Adjusting Anomaly Thresholds

You can adjust the sensitivity of the anomaly detection by modifying the threshold parameter in the `identify_anomalies` function:

```python
# More sensitive (detects more anomalies)
anomalies_df = identify_anomalies(anomaly_features, threshold=2.0)

# Less sensitive (detects fewer anomalies)
anomalies_df = identify_anomalies(anomaly_features, threshold=3.0)
```

### Adding New Anomaly Types

To add new anomaly types, modify the `inject_anomalies` function in `generate_data.py` and the `identify_anomalies` function in `preprocessing.py`.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- This system was developed as a demonstration of anomaly detection techniques for employee badge data
- The data used is synthetic and generated for demonstration purposes only

