import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

import numpy as np
import joblib

class ModelTrainer:

    def __init__(self):

        self.dataset_path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "dataset",
            "processed",
            "cleaned_car_data.csv"
        )
        self.model_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "saved_models",
        "car_price_model.pkl"
    )
    

        self.data = None   
        self.X = None
        self.y = None 
        self.X_train = None
        self.X_test = None

        self.y_train = None
        self.y_test = None
        self.model = None
        self.y_pred = None
    def load_dataset(self):
        """
        Load the processed dataset.
        """

        try:

            self.data = pd.read_csv(self.dataset_path)

            print("=" * 60)
            print("Processed Dataset Loaded Successfully")
            print("=" * 60)

            print(f"Rows    : {self.data.shape[0]}")
            print(f"Columns : {self.data.shape[1]}")

            return self.data

        except Exception as error:

            print("Error Loading Dataset")
            print(error)
    def select_features(self):
        """
        Select input features and target variable.
        """

        print("\n" + "=" * 60)
        print("Selecting Features & Target")
        print("=" * 60)

        # Input Features
        self.X = self.data.drop(columns=["selling_price"])

        # Target Variable
        self.y = self.data["selling_price"]

        print("\nInput Features (X):")
        print(self.X.columns.tolist())

        print("\nTarget Variable (y):")
        print(self.y.name)

        print("\nNumber of Features:", self.X.shape[1])
        print("Number of Records :", self.X.shape[0])
    def split_dataset(self):
        """
        Split the dataset into training and testing sets.
        """

        print("\n" + "=" * 60)
        print("Train-Test Split")
        print("=" * 60)

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X,
            self.y,
            test_size=0.20,
            random_state=42
        )

        print(f"\nTraining Samples : {len(self.X_train)}")
        print(f"Testing Samples  : {len(self.X_test)}")

        print("\nTraining Shape")
        print(self.X_train.shape)

        print("\nTesting Shape")
        print(self.X_test.shape)
    def train_model(self):
        """
        Train the Linear Regression model.
        """

        print("\n" + "=" * 60)
        print("Training Linear Regression Model")
        print("=" * 60)

        # Create model
        self.model = LinearRegression()

        # Train the model
        self.model.fit(self.X_train, self.y_train)

        print("\nModel trained successfully!")

        print("\nModel Information")
        print("-" * 40)

        print("Intercept:")
        print(self.model.intercept_)

        print("\nNumber of Coefficients:")
        print(len(self.model.coef_))
    def evaluate_model(self):
        """
        Evaluate the trained Linear Regression model.
        """

        print("\n" + "=" * 60)
        print("Model Evaluation")
        print("=" * 60)

        # Predict on test data
        self.y_pred = self.model.predict(self.X_test)

        # Calculate metrics
        r2 = r2_score(self.y_test, self.y_pred)

        mae = mean_absolute_error(
            self.y_test,
            self.y_pred
        )

        mse = mean_squared_error(
            self.y_test,
            self.y_pred
        )

        rmse = np.sqrt(mse)

        print(f"R² Score : {r2:.4f}")
        print(f"MAE      : {mae:.2f}")
        print(f"MSE      : {mse:.2f}")
        print(f"RMSE     : {rmse:.2f}")
    def save_model(self):
        """
        Save the trained Linear Regression model.
        """

        print("\n" + "=" * 60)
        print("Saving Trained Model")
        print("=" * 60)

        joblib.dump(self.model, self.model_path)

        print(f"\nModel Saved Successfully!")
        print(f"Location: {self.model_path}")
if __name__ == "__main__":

    trainer = ModelTrainer()

    trainer.load_dataset()
    trainer.select_features()
    trainer.split_dataset()
    trainer.train_model()
    trainer.evaluate_model()
    trainer.save_model()