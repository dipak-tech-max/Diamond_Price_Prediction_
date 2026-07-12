# 💎 Diamond Price Prediction

An end-to-end machine learning project that predicts the market price of a diamond from its physical and quality attributes — carat, cut, color, clarity, and dimensions. The project covers the full pipeline: exploratory data analysis, data ingestion, preprocessing, model training and selection, and a Flask web app ("**Facet**") for interactive price appraisal.

## Overview

Diamond pricing depends on a mix of numerical measurements (carat weight, depth, table, length, width, height) and categorical grading attributes (cut, color, clarity). This project builds a regression pipeline that learns these relationships from ~194,000 historical diamond records and serves predictions through a web interface.

The codebase is organized as a modular ML pipeline rather than a single notebook — each stage (ingestion, transformation, training, inference) is a separate, reusable component, following the structure commonly used in production-style ML projects.

## Features

- **End-to-end pipeline** — data ingestion → train/test split → preprocessing → model training → persisted artifacts, all runnable with one command
- **Multiple regression models compared automatically** — Linear Regression, Ridge, Lasso, ElasticNet, and Decision Tree, with the best performer (by R² score) selected and saved by the production training pipeline
- **Custom preprocessing pipeline** — median imputation and scaling for numerical features, ordinal encoding (respecting the true quality ranking of cut/color/clarity) and scaling for categorical features, built with `scikit-learn` `Pipeline` and `ColumnTransformer`
- **Web application** — a Flask app with a styled landing page and an input form where users can enter a diamond's attributes and get an instant price estimate
- **Custom logging and exception handling** — every pipeline stage logs progress to file, and errors are wrapped in a custom exception class that captures the file name and line number for easier debugging
- **Exploratory notebooks** — separate notebooks for EDA and model experimentation, preserved alongside the production code

## Tech Stack

| Layer | Tools |
|---|---|
| Language | Python |
| Data handling | pandas, NumPy |
| Machine learning | scikit-learn |
| Visualization (EDA) | seaborn, matplotlib |
| Web framework | Flask |
| Model persistence | pickle |

## Project Structure

```
Diamond_Price_Prediction_/
├── application.py                  # Flask app entry point
├── requirements.txt
├── setup.py
├── artifacts/                      # Generated at runtime
│   ├── raw.csv
│   ├── train.csv
│   ├── test.csv
│   ├── preprocessor.pkl
│   └── model.pkl
├── notebooks/
│   ├── Data/gemstone.csv           # Source dataset
│   ├── EDA.ipynb                   # Exploratory data analysis
│   └── Model_Training.ipynb        # Model experimentation
├── src/
│   ├── components/
│   │   ├── data_ingestion.py       # Reads raw data, creates train/test split
│   │   ├── data_transformation.py  # Builds preprocessing pipeline
│   │   └── model_trainer.py        # Trains and evaluates candidate models
│   ├── pipelines/
│   │   ├── training_pipelines.py   # Orchestrates the training pipeline
│   │   └── prediction_pipelines.py # Loads artifacts and serves predictions
│   ├── logger.py                   # Centralized logging configuration
│   ├── exception.py                # Custom exception handling
│   └── utils.py                    # Shared helpers (save/load objects, evaluation)
└── templates/
    ├── index.html                  # Landing page
    └── form.html                   # Prediction input form
```

## Dataset

The dataset (`gemstone.csv`) contains diamond records with the following attributes:

| Feature | Description |
|---|---|
| `carat` | Weight of the diamond |
| `cut` | Quality of the cut (Fair, Good, Very Good, Premium, Ideal) |
| `color` | Diamond color grade, from D (best) to J |
| `clarity` | Clarity grade (I1, SI2, SI1, VS2, VS1, VVS2, VVS1, IF) |
| `depth` | Total depth percentage |
| `table` | Width of the top facet relative to the widest point |
| `x`, `y`, `z` | Length, width, and depth in mm |
| `price` | Target variable — price in USD |

Categorical grades are ordinal-encoded using their true quality order rather than arbitrary label encoding, since a diamond's grade scale is inherently ranked.

## Model Experimentation & Results

Before settling on the production pipeline, a wider set of regressors was tested in `notebooks/Model_Training.ipynb` to compare performance on the held-out test set:

| Model | R² Score | RMSE | MAE |
|---|---|---|---|
| Linear Regression | 93.69% | 1013.90 | 674.03 |
| Ridge Regression | 93.69% | 1013.91 | 674.06 |
| Lasso Regression | 93.69% | 1013.88 | 675.07 |
| ElasticNet | 85.56% | 1533.42 | 1060.74 |
| Support Vector Regressor (RBF) | 77.22% | 1926.19 | 850.82 |
| Decision Tree | 95.70% | 837.14 | 423.88 |
| Gradient Boosting | 97.66% | 617.53 | 331.91 |
| **Random Forest** | **97.72%** | **609.96** | **311.53** |

**Random Forest came out on top** in this notebook comparison, with the lowest error and highest R² score, closely followed by Gradient Boosting.

However, the **production pipeline** (`src/components/model_trainer.py`) currently trains and compares only `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, and `DecisionTreeRegressor` — it doesn't yet include Random Forest, Gradient Boosting, or SVR. Among these, **Decision Tree** is the strongest of the models actually wired into `model.pkl` generation. Adding Random Forest and Gradient Boosting to the production model dictionary is a natural next step, since the notebook results show they meaningfully outperform the current candidates.

## Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
git clone https://github.com/dipak-tech-max/Diamond_Price_Prediction_.git
cd Diamond_Price_Prediction_

python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Train the model

This runs the full pipeline — data ingestion, preprocessing, and model training — and generates the artifacts (`preprocessor.pkl`, `model.pkl`) needed for prediction:

```bash
python src/pipelines/training_pipelines.py
```

### Run the web app

```bash
python application.py
```

Then open `http://localhost:5000` in your browser, navigate to the prediction form, enter a diamond's attributes, and get an estimated price.

## How It Works

1. **Data Ingestion** — reads the raw dataset, saves a copy to `artifacts/raw.csv`, and splits it into train/test sets (70/30).
2. **Data Transformation** — builds a `ColumnTransformer` with two pipelines: numerical features are median-imputed and standard-scaled, while categorical features are mode-imputed, ordinal-encoded by quality rank, and scaled. The fitted preprocessor is saved as `preprocessor.pkl`.
3. **Model Training** — trains five regression models on the transformed data, evaluates each on R² score, and persists the best-performing model as `model.pkl`.
4. **Prediction** — the Flask app collects user input via a form, wraps it as a `CustomData` object, converts it into a DataFrame, and passes it through the saved preprocessor and model to return a price estimate.

## Roadmap

- [ ] Bring Random Forest and Gradient Boosting into the production `ModelTrainer` (they outperform every model currently wired into the pipeline)
- [ ] Add hyperparameter tuning (GridSearchCV / Optuna) for the selected model
- [ ] Log RMSE and MAE (not just R²) in the production training report, matching the notebook's evaluation
- [ ] Containerize the app with Docker
- [ ] Add a REST API endpoint for programmatic predictions (in addition to the HTML form)
- [ ] Deploy to a cloud platform (Render, AWS, or Hugging Face Spaces)

## Author

**Dipak Kumar**

## License

This project is available for educational and personal use. Feel free to fork and build on it.
