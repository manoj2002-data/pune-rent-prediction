# Pune Rent Prediction
Help renters estimate fair monthly rent across Pune neighborhoods.

## Results (5-fold CV)
| Model | MAE | RMSE |
|---|---|---|
| LinearRegression | ₹3,376 | ₹4,447 |
| Ridge | ₹3,376 | ₹4,447 |
| RandomForest | ₹2,905 | ₹3,633 |

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Dataset: 1,200 listings, 10 areas, features: Area, BHK, Sqft, Bathrooms, Furnishing, Age, Floor.
