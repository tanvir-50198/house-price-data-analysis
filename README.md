# 🏡 HousePrice AI — House Price Prediction & Data Analysis

An end-to-end **House Price Prediction and Data Analysis** project developed using Python and Machine Learning. This project performs data analysis, explores important property features, compares multiple regression algorithms, and predicts house prices through an interactive Streamlit dashboard.

## 🚀 Project Overview

HousePrice AI analyzes property-related data and uses machine learning algorithms to estimate house prices based on different property characteristics.

The project includes:
- Exploratory Data Analysis (EDA)
- Data preprocessing and feature engineering
- Data visualization and statistical analysis
- Machine learning model comparison
- House price prediction
- Interactive Streamlit dashboard

## ✨ Key Features

- **Interactive Dashboard:** User-friendly web interface built with Streamlit.
- **House Price Prediction:** Predict prices using 11 property features.
- **Exploratory Data Analysis:** Understand dataset patterns and relationships.
- **Data Visualization:** Explore price distributions, correlations, and feature comparisons.
- **Model Comparison:** Compare four regression algorithms.
- **Model Evaluation:** Evaluate models using MAE, RMSE, and R².
- **Automatic Model Training:** Train and save the selected model automatically when the application starts for the first time.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and preprocessing |
| Streamlit | Interactive web dashboard |
| Plotly | Interactive visualizations |
| Matplotlib / Seaborn | Data visualization and analysis |
| Joblib | Saving and loading trained models |

## 📊 Dataset Information

The project uses the `HousePrices.csv` dataset, containing 546 records of residential properties.

### Dataset Features

| Feature | Description |
|---|---|
| `lotsize` | Property lot size |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `stories` | Number of stories |
| `garage` | Garage capacity |
| `driveway` | Driveway availability |
| `recreation` | Recreation room availability |
| `fullbase` | Full basement availability |
| `gasheat` | Gas heating availability |
| `aircon` | Air conditioning availability |
| `prefer` | Preferred area indicator |
| `price` | Target variable (house price) |

## 📈 Data Analysis & Dashboard

The project includes visual analysis of house prices and property characteristics.

### Dashboard Pages

Add your generated dashboard images to the `screenshots/` directory and use these previews:

**1. House Price Data Analysis Dashboard**

![House Price Analysis Dashboard](screenshots/00_house_price_data_analysis_dashboard.png)

**2. Property Market Overview**

![Property Market Overview](screenshots/07_property_market_overview.png)

**3. Feature Relationship Analysis**

![Feature Relationship Analysis](screenshots/08_feature_relationship_analysis.png)

**4. Facilities Price Comparison**

![Facilities Price Comparison](screenshots/09_data_quality_outlier_review.png)

**5. Data Quality & Outlier Review**

![Data Quality and Outlier Review](screenshots/10_data_quality_outlier_review.png)

## 🤖 Machine Learning Models

Four regression algorithms are implemented and compared:

1. Linear Regression
2. Random Forest Regressor
3. Extra Trees Regressor
4. Gradient Boosting Regressor

### Model Development Workflow

1. Load the dataset using Pandas.
2. Handle missing and invalid target values.
3. Separate input features and target variable.
4. Split the dataset into 80% training and 20% testing data.
5. Apply preprocessing using Scikit-learn pipelines.
6. Perform 5-fold cross-validation.
7. Compare models using RMSE.
8. Select the model with the lowest cross-validation RMSE.
9. Evaluate the selected model using test data.
10. Save the trained model and evaluation results.

### Model Evaluation Metrics

- **MAE:** Mean Absolute Error
- **RMSE:** Root Mean Squared Error
- **R² Score:** Coefficient of Determination

The application displays the selected model and its evaluation results in the Model Performance section.


## ⚙️ Installation & Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/house-price-prediction-python.git
```

### 2. Navigate to the Project Directory

```bash
cd house-price-prediction-python
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

**Optional:** Train the machine learning models separately:

```bash
python train_model.py
```

## 🖥️ Application Sections

The Streamlit application contains three main sections:

| Section | Description |
|---|---|
| Price Prediction | Enter property information and predict house prices |
| Dataset Insights | Explore dataset statistics and visualizations |
| Model Performance | View model comparison and evaluation metrics |

## 🎯 Learning Outcomes

Through this project, I gained practical experience in:

- Python-based data analysis
- Data preprocessing and feature engineering
- Exploratory Data Analysis (EDA)
- Statistical data visualization
- Regression-based machine learning
- Model comparison and evaluation
- Building interactive dashboards using Streamlit
- Developing an end-to-end machine learning application

## 🔮 Future Improvements

- Integrate larger and more recent housing datasets.
- Add location-based house price prediction.
- Improve model performance through hyperparameter tuning.
- Deploy the application online.
- Add more advanced machine learning algorithms.

## 👨‍💻 Author

**Abdur Rahman Tanvir**

Computer Science & Engineering Student

- GitHub: [YOUR_GITHUB_PROFILE](https://github.com/YOUR_USERNAME)

---

⭐ If you find this project useful, consider giving it a star!