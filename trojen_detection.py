import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
import numpy as np

# Load features of new design
new_data = pd.read_csv("new_features.csv").values

# Load scaler and model (fit scaler on training data and save with joblib if needed)
scaler = StandardScaler()
scaler.fit(pd.read_csv("dataset.csv").iloc[:, :-1].values)  # Fit on original data
new_data_scaled = scaler.transform(new_data)

model = load_model("trojan_detector_model.h5")
prediction = model.predict(new_data_scaled)
predicted_class = np.argmax(prediction, axis=1)

print("Trojan Detected!" if predicted_class[0] == 1 else "No Trojan Detected.")