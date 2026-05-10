# 🏠 Real Estate Investment Advisor

## Project Overview
Predict if a property is a **Good Investment** and its **Future Price after 5 Years**  
using Machine Learning + Streamlit + MLflow.

---

## 📁 Project Files
| File | What it does |
|------|-------------|
| `india_housing_prices.csv` | Dataset (2,50,000 rows) |
| `eda.py` | EDA - generates 20 charts |
| `train_models.py` | Preprocesses data + trains 9 models + logs to MLflow |
| `app.py` | Streamlit web app for predictions |
| `requirements.txt` | All required packages |

---

## ▶️ How to Run (Step by Step)

### Step 1: Install packages
```bash
pip install -r requirements.txt
```

### Step 2: Run EDA (generates plots in `eda_plots/` folder)
```bash
python eda.py
```

### Step 3: Train Models (trains 9 models, saves best ones)
```bash
python train_models.py
```

### Step 4: Open MLflow UI to see all experiment results
```bash
mlflow ui
# Then open: http://localhost:5000
```

### Step 5: Run the Streamlit App
```bash
streamlit run app.py
# Then open: http://localhost:8501
```

---

## 🤖 Models Trained

### Classification (Target: Good_Investment)
| Model | Metric |
|-------|--------|
| Logistic Regression | Accuracy, F1, AUC |
| Decision Tree | Accuracy, F1, AUC |
| Random Forest | Accuracy, F1, AUC |
| Gradient Boosting | Accuracy, F1, AUC |

### Regression (Target: Future_Price_5Y)
| Model | Metric |
|-------|--------|
| Linear Regression | RMSE, MAE, R² |
| Ridge Regression | RMSE, MAE, R² |
| Decision Tree | RMSE, MAE, R² |
| Random Forest | RMSE, MAE, R² |
| Gradient Boosting | RMSE, MAE, R² |

---

## 🧠 Target Variables
- **Good_Investment**: 1 if Price ≤ median AND Price_per_SqFt ≤ median
- **Future_Price_5Y**: Current Price × (1.08)^5 (8% annual growth)

---

## 📊 EDA Questions Covered (20 Questions)
1. Distribution of Property Prices
2. Distribution of Property Sizes
3. Price per SqFt by Property Type
4. Size vs Price Relationship
5. Outliers in Price/Size
6. Avg Price per SqFt by State
7. Avg Property Price by City
8. Median Age by Locality
9. BHK Distribution across Cities
10. Top 5 Expensive Localities
11. Correlation Heatmap
12. Schools vs Price per SqFt
13. Hospitals vs Price per SqFt
14. Price by Furnished Status
15. Price by Facing Direction
16. Owner Type Distribution
17. Availability Status Distribution
18. Parking Space vs Price
19. Amenities vs Price per SqFt
20. Public Transport vs Price

---

## 🛠️ Tech Stack
Python | Pandas | Scikit-learn | MLflow | Streamlit | Matplotlib | Seaborn
