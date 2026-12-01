# 🌫️ Air Quality Prediction - Chennai

Predicting Air Quality Index (AQI) in Chennai using Machine Learning on real-world pollution data.

## 📊 Results
| Model | Accuracy |
| :--- | :--- |
| **Random Forest** | **78.62%** |
| Logistic Regression | 78.45% |
| Neural Network (MLP) | 76.33% |

**AQI Value Prediction R² Score: 0.7115**

## 📂 Dataset
- **Source:** Chennai Air Quality Dataset (1884 records)
- **Features:** PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, Benzene, Toluene, Xylene
- **Target:** AQI_Bucket (Classification) & AQI (Regression)

## 🔍 Key Insights
- Most days in Chennai are **Satisfactory (941)** & **Moderate (804)**
- Severe days are very rare (only 6) - Data Imbalance
- **PM2.5 is the most important feature (32.67%)** for AQI prediction, followed by CO & O3

## 🛠️ Technologies Used
Python, Pandas, NumPy, Matplotlib, Scikit-learn

## 📊 Process
1. Data Cleaning - Removed duplicates, filled missing values with median
2. Train-Test Split: 70% Train, 30% Test
3. Model Training & Comparison (3 Models)
4. Feature Importance Analysis
5. AQI Value Prediction & Evaluation

## 🚀 How to Run
```bash
pip install pandas numpy matplotlib scikit-learn
python chennai_air_quality.py
