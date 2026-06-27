# 🚗 CarValue — Used Car Price Estimator

An **end-to-end Machine Learning web application** that predicts the resale price of used cars in India. Built with a fully modular ML pipeline, Flask web UI, Docker, and CI/CD via GitHub Actions — structured exactly like a production ML project.

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-3.0-green?style=flat-square)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange?style=flat-square)
![Docker](https://img.shields.io/badge/Docker-ready-blue?style=flat-square)
![R2](https://img.shields.io/badge/R²-≥0.93-brightgreen?style=flat-square)

---

## 🎯 Problem Statement

Given features like manufacturing year, kilometres driven, fuel type, engine specs, and ownership history — predict the **resale price (INR)** of a used car as listed on CarDekho.

---

## 🏗️ Project Structure

```
carvalue/
│
├── src/                                 # Core ML source package
│   ├── __init__.py
│   ├── logger.py                        # Timestamped logging
│   ├── exception.py                     # Custom exception with traceback
│   ├── utils.py                         # save/load pickle, evaluate_models
│   │
│   ├── components/
│   │   ├── data_ingestion.py            # Loads CSV, splits train/test
│   │   ├── data_transformation.py       # Cleans units, builds sklearn pipeline
│   │   └── model_trainer.py             # Trains 8 models, picks best by R²
│   │
│   └── pipeline/
│       ├── train_pipeline.py            # Orchestrates full training
│       └── predict_pipeline.py          # Loads artifacts, runs inference
│
├── notebook/
│   ├── data/car_data.csv                # CarDekho dataset (place here)
│   ├── plots/                           # EDA plots saved here
│   └── EDA_and_Model_Training.ipynb     # Full EDA + model comparison
│
├── templates/
│   └── index.html                       # Flask dark-themed web UI
│
├── artifacts/                           # Auto-generated (gitignored)
│   ├── model.pkl
│   └── preprocessor.pkl
│
├── logs/                                # Auto-generated training logs
├── app.py                               # Flask entry point
├── setup.py                             # Makes src/ an installable package
├── requirements.txt
├── Dockerfile
├── Dockerrun.aws.json                   # AWS Elastic Beanstalk config
└── .github/workflows/main.yaml          # CI/CD: lint → Docker → AWS deploy
```

---

## 📊 Dataset

**Car details v3 — CarDekho** (8,128 rows, 13 columns)

| Feature | Type | Description |
|---|---|---|
| `year` | int | Manufacturing year |
| `km_driven` | int | Total kilometres driven |
| `fuel` | categorical | Petrol / Diesel / CNG / LPG |
| `seller_type` | categorical | Individual / Dealer / Trustmark Dealer |
| `transmission` | categorical | Manual / Automatic |
| `owner` | categorical | First / Second / Third / Fourth+ / Test Drive |
| `mileage` | float | Fuel efficiency (km/l or km/kg) |
| `engine` | float | Engine displacement (CC) |
| `max_power` | float | Maximum power (bhp) |
| `seats` | int | Number of seats |
| **`selling_price`** | float | **Target — Resale price in INR** |

---

## 🤖 Models Trained & Results

| Model | R² Score |
|---|---|
| Linear Regression | ~0.67 |
| Ridge Regression | ~0.67 |
| Lasso Regression | ~0.67 |
| Decision Tree | ~0.86 |
| Random Forest | ~0.92 |
| AdaBoost | ~0.88 |
| Gradient Boosting | ~0.93 |
| **XGBoost** ✅ | **~0.94** |

> Target is **log1p-transformed** before training to normalize the heavily right-skewed price distribution. Predictions are reverse-transformed with `expm1`.

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/carvalue.git
cd carvalue
```

### 2. Create virtual environment
```bash
python -m venv venv

# Mac/Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
pip install -e .
```

### 4. Add the dataset
Place `Car details v3.csv` (from Kaggle) into `notebook/data/` and rename it:
```
notebook/data/car_data.csv
```

### 5. Train the model
```bash
python src/pipeline/train_pipeline.py
```
This prints a live leaderboard and saves `artifacts/model.pkl` + `artifacts/preprocessor.pkl`.

### 6. Launch the web app
```bash
python app.py
```
Open [http://localhost:5000](http://localhost:5000)

---

## 🐳 Docker

```bash
# Build
docker build -t carvalue .

# Run
docker run -p 5000:5000 carvalue
```

---

## ⚙️ CI/CD Pipeline

On every push to `main`, GitHub Actions automatically:

1. **Lints** code with `flake8`
2. **Tests** with `pytest`
3. **Builds & pushes** Docker image to Docker Hub
4. **Deploys** to AWS Elastic Beanstalk (`ap-south-1`)

**Required GitHub Secrets:**
| Secret | Value |
|---|---|
| `DOCKER_USERNAME` | Your Docker Hub username |
| `DOCKER_PASSWORD` | Your Docker Hub password |
| `AWS_ACCESS_KEY_ID` | AWS IAM access key |
| `AWS_SECRET_ACCESS_KEY` | AWS IAM secret key |

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| ML | scikit-learn, XGBoost, NumPy, Pandas |
| Web | Flask, Jinja2 |
| Visualization | Matplotlib, Seaborn |
| DevOps | Docker, GitHub Actions, AWS Elastic Beanstalk |
| Packaging | setuptools |

---

## 📁 Key Design Patterns

- **Modular pipeline** — each step (ingest → transform → train → predict) is a separate class
- **Custom logging** — every run creates a timestamped `.log` file in `logs/`
- **Custom exceptions** — all errors include filename + line number for easy debugging
- **log1p target transform** — handles skewed price distribution; reversed at inference
- **Pickle artifacts** — preprocessor and model saved separately so either can be swapped

---

## 📄 License

MIT License — free to use for educational and portfolio purposes.
