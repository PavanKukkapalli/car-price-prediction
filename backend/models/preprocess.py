import os
import re
import pandas as pd
from datetime import datetime
from sklearn.preprocessing import LabelEncoder
import joblib



class DataPreprocessor:

    def __init__(self):
        """Initialize dataset paths."""

        self.raw_data_path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "dataset",
            "raw",
            "Car details v3.csv"
        )

        self.processed_data_path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "dataset",
            "processed",
            "cleaned_car_data.csv"
        )

        self.data = None
        self.encoders = {}
    

    def load_data(self):
        """
        Load the raw dataset.
        """

        try:
            self.data = pd.read_csv(self.raw_data_path)

            print("=" * 60)
            print("Dataset Loaded Successfully")
            print("=" * 60)
            print(f"Rows    : {self.data.shape[0]}")
            print(f"Columns : {self.data.shape[1]}")

            return self.data

        except FileNotFoundError:
            print("Dataset file not found.")
            print(self.raw_data_path)

        except Exception as error:
            print("Error while loading dataset:")
            print(error)
    def remove_duplicates(self):
            """
            Remove duplicate rows from the dataset.
            """

            before = self.data.shape[0]

            self.data.drop_duplicates(inplace=True)

            after = self.data.shape[0]

            removed = before - after

            print("=" * 60)
            print("Duplicate Removal")
            print("=" * 60)
            print(f"Rows Before : {before}")
            print(f"Rows After  : {after}")
            print(f"Removed     : {removed}")
    def clean_numeric_columns(self):
        """
        Clean columns containing text and extract numeric values.
        """

        print("\n" + "=" * 60)
        print("Cleaning Numeric Columns")
        print("=" * 60)

        # Mileage
        self.data["mileage"] = self.data["mileage"].astype(str).str.extract(r'(\d+\.?\d*)')

        # Engine
        self.data["engine"] = self.data["engine"].astype(str).str.extract(r'(\d+)')

        # Max Power
        self.data["max_power"] = self.data["max_power"].astype(str).str.extract(r'(\d+\.?\d*)')

        # Torque
        self.data["torque"] = self.data["torque"].astype(str).str.extract(r'(\d+\.?\d*)')

        # Convert to numeric
        self.data["mileage"] = pd.to_numeric(self.data["mileage"], errors="coerce")
        self.data["engine"] = pd.to_numeric(self.data["engine"], errors="coerce")
        self.data["max_power"] = pd.to_numeric(self.data["max_power"], errors="coerce")
        self.data["torque"] = pd.to_numeric(self.data["torque"], errors="coerce")

        print("Numeric columns cleaned successfully.")
    def handle_missing_values(self):
        """
        Fill missing values in the dataset.
        """

        print("\n" + "=" * 60)
        print("Handling Missing Values")
        print("=" * 60)

        print("\nMissing Values Before:")
        print(self.data.isnull().sum())

        # Numerical columns
        numerical_columns = [
            "mileage",
            "engine",
            "max_power",
            "torque",
            "seats"
        ]

        # Fill numerical columns with median
        for column in numerical_columns:
            if column in self.data.columns:
                self.data[column] = self.data[column].fillna(
                    self.data[column].median()
                )

        # Categorical columns
        categorical_columns = [
            "fuel",
            "seller_type",
            "transmission",
            "owner"
        ]

        # Fill categorical columns with mode
        for column in categorical_columns:
            if column in self.data.columns:
                self.data[column] = self.data[column].fillna(
                    self.data[column].mode()[0]
                )

        print("\nMissing Values After:")
        print(self.data.isnull().sum())

        print("\nMissing values handled successfully.")

    def feature_engineering(self):
        """
        Create new features for the model.
        """

        print("\n" + "=" * 60)
        print("Feature Engineering")
        print("=" * 60)

        current_year = datetime.now().year

        # Create Car Age
        self.data["car_age"] = current_year - self.data["year"]

        print("Feature Created : car_age")

        print("\nSample Data:")

        print(
            self.data[
                ["year", "car_age"]
            ].head()
        )
    def encode_features(self):
        """
        Encode categorical columns using LabelEncoder.
        """

        print("\n" + "=" * 60)
        print("Encoding Categorical Features")
        print("=" * 60)

        categorical_columns = [
            "fuel",
            "seller_type",
            "transmission",
            "owner",
            "name"
        ]

        for column in categorical_columns:

            if column in self.data.columns:

                encoder = LabelEncoder()

                self.data[column] = encoder.fit_transform(
                    self.data[column].astype(str)
                )

                self.encoders[column] = encoder

                print(f"{column} encoded successfully.")
    def save_processed_data(self):
        """
        Save processed dataset and label encoders.
        """

        print("\n" + "=" * 60)
        print("Saving Processed Dataset")
        print("=" * 60)

        # Save cleaned dataset
        self.data.to_csv(
            self.processed_data_path,
            index=False
        )

        print(f"Dataset Saved : {self.processed_data_path}")

        # Save all encoders
        for column, encoder in self.encoders.items():

            encoder_path = os.path.join(
                os.path.dirname(__file__),
                "..",
                "saved_models",
                f"{column}_encoder.pkl"
            )

            joblib.dump(encoder, encoder_path)

            print(f"{column} encoder saved.")

        print("\nPreprocessing Completed Successfully.")

if __name__ == "__main__":

    preprocessor = DataPreprocessor()

    preprocessor.load_data()
    preprocessor.remove_duplicates()
    preprocessor.clean_numeric_columns()
    preprocessor.handle_missing_values()
    preprocessor.feature_engineering()
    preprocessor.encode_features()
    preprocessor.save_processed_data()