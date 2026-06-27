from flask import Flask, request, render_template
from src.pipeline.predict_pipeline import PredictPipeline, CarData

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = CarData(
            year         = int(request.form.get("year")),
            km_driven    = int(request.form.get("km_driven")),
            fuel         = request.form.get("fuel"),
            seller_type  = request.form.get("seller_type"),
            transmission = request.form.get("transmission"),
            owner        = request.form.get("owner"),
            mileage      = float(request.form.get("mileage")),
            engine       = float(request.form.get("engine")),
            max_power    = float(request.form.get("max_power")),
            seats        = int(request.form.get("seats")),
        )
        df       = data.get_data_as_dataframe()
        pipeline = PredictPipeline()
        price    = pipeline.predict(df)

        # selling_price in the dataset is in INR (not lakhs)
        price_lakhs    = price / 100_000
        price_display  = f"₹ {price_lakhs:.2f} Lakhs  (~₹ {price:,.0f})"

        return render_template("index.html", prediction=price_display)

    except Exception as e:
        return render_template("index.html", prediction=f"Error: {str(e)}")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
