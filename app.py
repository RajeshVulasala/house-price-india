from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Load model and scaler
model = joblib.load("House Price India.pkl")
scaler = joblib.load("scaler.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        # Get form data
        input_data = {
            "number of bedrooms": [float(request.form["bedrooms"])],
            "number of bathrooms": [float(request.form["bathrooms"])],
            "living area": [float(request.form["living_area"])],
            "lot area": [float(request.form["lot_area"])],
            "number of floors": [float(request.form["floors"])],
            "waterfront present": [1 if request.form.get("waterfront") else 0],
            "number of views": [float(request.form["views"])],
            "condition of the house": [float(request.form["condition"])],
            "grade of the house": [float(request.form["grade"])],
            "Area of the house(excluding basement)": [float(request.form["area_excl_basement"])],
            "Area of the basement": [float(request.form["basement_area"])],
            "Built Year": [float(request.form["built_year"])],
            "Renovation Year": [float(request.form["renovation_year"])],
            "Postal Code": [float(request.form["postal_code"])],
            "Lattitude": [float(request.form["latitude"])],
            "Longitude": [float(request.form["longitude"])],
            "living_area_renov": [float(request.form["living_area_renov"])],
            "lot_area_renov": [float(request.form["lot_area_renov"])],
            "Number of schools nearby": [float(request.form["schools_nearby"])],
            "Distance from the airport": [float(request.form["airport_distance"])]
        }

        # Convert to DataFrame
        input_df = pd.DataFrame(input_data)

        # Scale and predict
        input_scaled = scaler.transform(input_df)
        price = model.predict(input_scaled)[0]

        return render_template("index.html", prediction=f"Predicted Price: ₹{price:,.2f}")
    
    return render_template("index.html", prediction=None)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))  # Use PORT env variable, default to 5000
    app.run(host="0.0.0.0", port=port, debug=False)  # debug=False for production