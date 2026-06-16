# House Price Prediction — Zameen.com (Islamabad)


---

## Project Structure

```
.
├── scraper/
│   ├── zameen_scraper.py        # Live web scraper for Zameen.com Islamabad
│   └── synthetic_generator.py   # Fallback data generator (Cloudflare-safe)
├── data/
│   └── zameen_islamabad.csv     # Output of the scraper / generator
├── src/
│   ├── preprocessing.py         # Cleaning, feature engineering, train/test split
│   └── train_models.py          # Train all 6 models + save best pipeline
├── models/
│   └── best_model.pkl           # Persisted best pipeline (joblib)
├── outputs/
│   ├── model_comparison.csv     # MAE / MSE / RMSE / R² per model
│   └── test_predictions.csv     # Predicted vs actual on the test set
├── report/
│   └── Final_Report.docx        # Submission report
├── dashboard.py                 # Streamlit UI (predict / compare / explore)
├── main.py                      # CLI wrapper for the whole pipeline
├── requirements.txt
└── README.md
```

---


```bash
# 1) install
pip install -r requirements.txt

# 2) get a dataset
python scraper/zameen_scraper.py --pages 20      # live scrape (preferred)
python scraper/synthetic_generator.py --rows 400 # synthetic fallback

# 3) train all 6 models
python src/train_models.py

# 4) launch the dashboard
streamlit run dashboard.py
```

Or with the wrapper:

```bash
python main.py scrape       # scrape Zameen.com
python main.py train        # train all models
python main.py dashboard    # launch Streamlit
```

---

## Web Scraping

`scraper/zameen_scraper.py` scrapes Islamabad listings from
`https://www.zameen.com/Homes/Islamabad-3-{page}.html`.

**Features extracted:**

- Price (target) — parsed from "1.5 Crore" / "85 Lakh" strings
- Area — parsed from "10 Marla" / "1 Kanal" / "Sq. Ft." and normalised to sqft
- City, Bedrooms, Bathrooms, Location, Property Type
- Built_Year, Parking_Spaces, Servant_Quarters, Store_Rooms, Kitchens,
  Drawing_Rooms (from each listing's detail page)

**Robustness features:**
- Rotating User-Agent headers
- Retry with exponential backoff on HTTP 403 / 429
- Multiple fallback CSS selectors (Zameen updates their markup occasionally)
- Polite delay between requests (`--delay`)

**If Zameen blocks the scraper:** Cloudflare returns HTTP 403 in ~90% of plain
requests-based scraping attempts. Use the synthetic generator as a calibrated
fallback — it produces a realistic Islamabad dataset (location tiers, marla
sizes, depreciation, type multipliers) so the rest of the pipeline still works.

---

##  Preprocessing

`src/preprocessing.py`:

1. Drop duplicates
2. Drop rows with missing target
3. Coerce numeric types
4. Clip absurd values (Price PKR 1M–5B, Area 200–50 000 sqft)
5. Feature engineering: `House_Age = 2026 − Built_Year`
6. Remove price outliers (5th–95th percentile per property type)
7. ColumnTransformer:
   - **numeric** → median imputation + StandardScaler
   - **categorical** → most-frequent imputation + OneHotEncoder

---

##  Models

All 6 models required by the assignment, wrapped in a single sklearn `Pipeline`
(`preprocessor → model`) so prediction is one call:

| Model              | Library      |
|--------------------|--------------|
| Linear Regression  | scikit-learn |
| Decision Tree      | scikit-learn |
| Random Forest      | scikit-learn |
| Gradient Boosting  | scikit-learn |
| XGBoost            | xgboost      |
| CatBoost           | catboost     |

The best model (highest R² on the test set) is saved to
`models/best_model.pkl` along with its feature columns and the
location/property-type lists for the Streamlit form.

---

## Evaluation

Metrics on the held-out test set (`outputs/model_comparison.csv`):

- **MAE** — Mean Absolute Error
- **MSE** — Mean Squared Error
- **RMSE** — Root Mean Squared Error
- **R²** — Coefficient of determination

The Streamlit "Model Comparison" page renders these as bar charts plus a
predicted-vs-actual scatter for the best model.

---

##  Streamlit Dashboard

`streamlit run dashboard.py`

- **Predict Price** — interactive form (area, bedrooms, bathrooms, location,
  built year, parking, etc.) → estimated price + uncertainty range
- **Model Comparison** — sortable metrics table + R²/RMSE/MAE bar charts +
  predicted-vs-actual scatter
- **Data Explorer** — dataset stats, price distribution, avg price by
  location/type, numeric correlations

---

##  Submission Checklist (as per assignment PDF)

- [x] **Python scraper code** — `scraper/zameen_scraper.py`
- [x] **CSV dataset** — `data/zameen_islamabad.csv`
- [x] **Machine learning training code** — `src/preprocessing.py`, `src/train_models.py`
- [x] **Final report** — `report/Final_Report.docx`
- [x] **Bonus: end-to-end prediction system** — `dashboard.py`

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: xgboost` / `catboost` | `pip install xgboost catboost` |
| Scraper returns 0 rows | Zameen is blocking. Use `python scraper/synthetic_generator.py` |
| Streamlit shows "No trained model found" | Run `python src/train_models.py` first |
| Want a different city | Edit `BASE_URL` in `scraper/zameen_scraper.py` |
