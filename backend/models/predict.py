import os
import joblib
import pandas as pd

class CarPricePredictor:

    def __init__(self):

        self.model_path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "saved_models",
            "car_price_model.pkl"
        )

        self.model = None
    def load_model(self):

        self.model = joblib.load(self.model_path)

        print("=" * 60)
        print("Model Loaded Successfully")
        print("=" * 60)
    def predict(self):

        sample = pd.DataFrame([
            {
                "name": 120,
                "year": 2020,
                "km_driven": 40000,
                "fuel": 3,
                "seller_type": 1,
                "transmission": 1,
                "owner": 0,
                "mileage": 20.5,
                "engine": 1197,
                "max_power": 83,
                "torque": 114,
                "seats": 5,
                "car_age": 6
            }
        ])

        prediction = self.model.predict(sample)

        print("\nPredicted Selling Price")
        print("-" * 40)
        print(f"₹ {prediction[0]:,.2f}")
if __name__ == "__main__":

    predictor = CarPricePredictor()

    predictor.load_model()

    predictor.predict()