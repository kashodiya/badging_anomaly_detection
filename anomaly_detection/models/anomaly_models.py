

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

class UnsupervisedAnomalyDetector:
    """Unsupervised anomaly detection model using Isolation Forest and DBSCAN."""
    
    def __init__(self, contamination=0.05, n_estimators=100, random_state=42):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.isolation_forest = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_state
        )
        self.dbscan = DBSCAN(eps=0.5, min_samples=5)
        self.scaler = StandardScaler()
        
    def fit(self, X):
        """Fit the model to the data."""
        # Select numerical features only
        numerical_features = X.select_dtypes(include=['float64', 'int64']).columns
        X_numerical = X[numerical_features]
        
        # Scale the data
        X_scaled = self.scaler.fit_transform(X_numerical)
        
        # Fit Isolation Forest
        self.isolation_forest.fit(X_scaled)
        
        # Fit DBSCAN
        self.dbscan.fit(X_scaled)
        
        return self
    
    def predict(self, X):
        """Predict anomalies in the data."""
        # Select numerical features only
        numerical_features = X.select_dtypes(include=['float64', 'int64']).columns
        X_numerical = X[numerical_features]
        
        # Scale the data
        X_scaled = self.scaler.transform(X_numerical)
        
        # Predict with Isolation Forest
        # Isolation Forest returns 1 for inliers and -1 for outliers
        # Convert to 0 for normal and 1 for anomaly
        if_predictions = (self.isolation_forest.predict(X_scaled) == -1).astype(int)
        
        # Predict with DBSCAN
        # DBSCAN assigns -1 to outliers and cluster labels (0, 1, 2, ...) to inliers
        # Convert to 0 for normal and 1 for anomaly
        dbscan_predictions = (self.dbscan.fit_predict(X_scaled) == -1).astype(int)
        
        # Combine predictions (if either model predicts anomaly, consider it an anomaly)
        combined_predictions = np.logical_or(if_predictions, dbscan_predictions).astype(int)
        
        return combined_predictions
    
    def decision_function(self, X):
        """Get anomaly scores for the data."""
        # Select numerical features only
        numerical_features = X.select_dtypes(include=['float64', 'int64']).columns
        X_numerical = X[numerical_features]
        
        # Scale the data
        X_scaled = self.scaler.transform(X_numerical)
        
        # Get anomaly scores from Isolation Forest
        # Lower scores indicate more anomalous instances
        scores = -self.isolation_forest.decision_function(X_scaled)
        
        return scores
    
    def save_model(self, model_path):
        """Save the model to disk."""
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(self, model_path)
        
    @classmethod
    def load_model(cls, model_path):
        """Load the model from disk."""
        return joblib.load(model_path)


class SupervisedAnomalyDetector:
    """Supervised anomaly detection model using Random Forest."""
    
    def __init__(self, n_estimators=100, random_state=42):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            class_weight='balanced'
        )
        self.scaler = StandardScaler()
        self.feature_importances_ = None
        
    def fit(self, X, y):
        """Fit the model to the data."""
        # Select numerical features only
        numerical_features = X.select_dtypes(include=['float64', 'int64']).columns
        X_numerical = X[numerical_features]
        
        # Scale the data
        X_scaled = self.scaler.fit_transform(X_numerical)
        
        # Fit the model
        self.model.fit(X_scaled, y)
        
        # Store feature importances
        self.feature_importances_ = pd.Series(
            self.model.feature_importances_,
            index=numerical_features
        ).sort_values(ascending=False)
        
        return self
    
    def predict(self, X):
        """Predict anomalies in the data."""
        # Select numerical features only
        numerical_features = X.select_dtypes(include=['float64', 'int64']).columns
        X_numerical = X[numerical_features]
        
        # Scale the data
        X_scaled = self.scaler.transform(X_numerical)
        
        # Predict
        predictions = self.model.predict(X_scaled)
        
        return predictions
    
    def predict_proba(self, X):
        """Get probability estimates for anomalies."""
        # Select numerical features only
        numerical_features = X.select_dtypes(include=['float64', 'int64']).columns
        X_numerical = X[numerical_features]
        
        # Scale the data
        X_scaled = self.scaler.transform(X_numerical)
        
        # Get probabilities
        probabilities = self.model.predict_proba(X_scaled)
        
        return probabilities
    
    def evaluate(self, X, y):
        """Evaluate the model on test data."""
        # Select numerical features only
        numerical_features = X.select_dtypes(include=['float64', 'int64']).columns
        X_numerical = X[numerical_features]
        
        # Scale the data
        X_scaled = self.scaler.transform(X_numerical)
        
        # Predict
        predictions = self.model.predict(X_scaled)
        
        # Calculate metrics
        report = classification_report(y, predictions, output_dict=True)
        conf_matrix = confusion_matrix(y, predictions)
        
        return {
            'classification_report': report,
            'confusion_matrix': conf_matrix,
            'predictions': predictions
        }
    
    def save_model(self, model_path):
        """Save the model to disk."""
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(self, model_path)
        
    @classmethod
    def load_model(cls, model_path):
        """Load the model from disk."""
        return joblib.load(model_path)


def train_unsupervised_model(features_df, model_path=None):
    """Train an unsupervised anomaly detection model."""
    # Initialize the model
    model = UnsupervisedAnomalyDetector(contamination=0.05)
    
    # Select features for training
    numerical_features = features_df.select_dtypes(include=['float64', 'int64']).columns
    X = features_df[numerical_features]
    
    # Fit the model
    model.fit(X)
    
    # Save the model if path is provided
    if model_path:
        model.save_model(model_path)
    
    # Get predictions
    predictions = model.predict(X)
    scores = model.decision_function(X)
    
    # Add predictions and scores to the dataframe
    result_df = features_df.copy()
    result_df['unsupervised_anomaly'] = predictions
    result_df['unsupervised_score'] = scores
    
    return model, result_df


def train_supervised_model(features_df, labels, test_size=0.3, model_path=None):
    """Train a supervised anomaly detection model."""
    # Initialize the model
    model = SupervisedAnomalyDetector()
    
    # Select features for training
    numerical_features = features_df.select_dtypes(include=['float64', 'int64']).columns
    X = features_df[numerical_features]
    y = labels
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    # Fit the model
    model.fit(X_train, y_train)
    
    # Save the model if path is provided
    if model_path:
        model.save_model(model_path)
    
    # Evaluate the model
    evaluation = model.evaluate(X_test, y_test)
    
    # Get predictions for all data
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]  # Probability of anomaly class
    
    # Add predictions and probabilities to the dataframe
    result_df = features_df.copy()
    result_df['supervised_anomaly'] = predictions
    result_df['supervised_probability'] = probabilities
    
    return model, result_df, evaluation

