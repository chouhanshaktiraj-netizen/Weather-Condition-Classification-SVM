# 🌦️ Weather Condition Classification using SVM & Open-Meteo API

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-orange)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-SVM-F7931E?logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?logo=numpy)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-blue)
![Seaborn](https://img.shields.io/badge/Seaborn-Statistical%20Analysis-purple)
![API](https://img.shields.io/badge/API-Open--Meteo-green)
![License](https://img.shields.io/badge/License-MIT-success)

</p>


# 📌 Project Overview

The **Weather Condition Classification System** is a Machine Learning project that predicts weather conditions using a **Support Vector Machine (SVM)** classifier with an **RBF Kernel**.

The system collects **real-time weather forecast data** from the **Open-Meteo Weather API**, processes meteorological parameters, and classifies weather conditions into:

- 🌤️ **Warm**
- ❄️ **Cool**

The project demonstrates an end-to-end Machine Learning workflow:

✔ Real-time data collection  
✔ Data preprocessing  
✔ Feature engineering  
✔ Feature scaling  
✔ SVM model training  
✔ Model evaluation  
✔ Performance visualization  


---

# 🎯 Objectives

The main objectives of this project are:

- Build a weather classification model using SVM.
- Use real-time weather information instead of static datasets.
- Analyze the impact of feature scaling on SVM performance.
- Classify weather conditions based on environmental parameters.


---

# 🌐 Data Source

## Open-Meteo Weather API

Weather information is collected using the Open-Meteo Forecast API.

Official Website:

https://open-meteo.com/


Example API Request:

```
https://api.open-meteo.com/v1/forecast?
latitude=28.6139&
longitude=77.2090&
hourly=temperature_2m,
relative_humidity_2m,
surface_pressure,
wind_speed_10m&
forecast_days=7
```


### API Features Used:

| Feature | Description |
|---|---|
| Temperature | Air temperature measurement |
| Relative Humidity | Moisture percentage in air |
| Surface Pressure | Atmospheric pressure |
| Wind Speed | Wind velocity |


No API key is required.


---

# 📊 Dataset Information

| Attribute | Details |
|---|---|
| Data Source | Open-Meteo API |
| Dataset Type | Hourly Weather Forecast |
| Total Samples | 168 |
| Input Features | 4 |
| Target Variable | Weather_Class |
| Classes | Cool / Warm |


---

# 📂 Repository Structure

```
Weather-Condition-Classification-SVM
│
├── assignment6.py
├── requirements.txt
├── README.md
│
└── images
    └── confusion_matrix.png
```


---

# ⚙️ Machine Learning Workflow


```
                 Open-Meteo API
                       |
                       ▼
              Fetch Weather Data
                       |
                       ▼
            JSON → Pandas DataFrame
                       |
                       ▼
            Data Preprocessing
                       |
                       ▼
            Create Weather Labels
                       |
                       ▼
              Feature Scaling
              (StandardScaler)
                       |
                       ▼
            Train SVM Classifier
              (RBF Kernel)
                       |
                       ▼
                  Prediction
                       |
                       ▼
            Model Evaluation
                       |
                       ▼
          Confusion Matrix Analysis
```


---

# 🧠 Model Development


## Algorithm Used

### Support Vector Machine (SVM)

Configuration:

```
Algorithm  : Support Vector Classifier
Kernel     : RBF (Radial Basis Function)
Scaler     : StandardScaler
Split      : 80% Training / 20% Testing
```


### Why SVM?

SVM was selected because:

- Works well with small and medium-sized datasets.
- Handles non-linear classification using kernels.
- Provides strong generalization performance.
- Performs effectively after feature scaling.


---

# 🔄 Data Preprocessing

The following preprocessing steps were performed:

✔ Checked missing values  
✔ Converted API response into DataFrame  
✔ Created target labels:

```
Temperature >= Threshold → Warm
Temperature < Threshold → Cool
```

✔ Encoded class labels  
✔ Split dataset into training and testing sets  
✔ Applied StandardScaler normalization  


---

# 📈 Model Performance


| Metric | Score |
|---|---:|
| Accuracy | **94.12%** |
| Precision | **100%** |
| Recall | **86.67%** |
| F1 Score | **92.86%** |


The model achieved excellent classification performance on real-time weather data.


---

# 📊 Confusion Matrix


![Confusion Matrix](images/confusion_matrix.png)


Example:

```
[[19  0]
 [ 2 13]]
```


### Interpretation:

| Result | Meaning |
|---|---|
| 19 | Cool conditions correctly classified |
| 13 | Warm conditions correctly classified |
| 2 | Warm conditions classified as Cool |
| 0 | Cool conditions classified as Warm |


---

# 🏆 Key Findings


✅ Successfully integrated Open-Meteo REST API with Machine Learning pipeline.

✅ Feature scaling improved SVM classification performance.

✅ RBF Kernel successfully captured non-linear weather patterns.

✅ Achieved **94.12% accuracy** using real-time weather information.

✅ Demonstrated complete ML workflow from data collection to evaluation.


---

# 🚀 How to Run


## 1. Clone Repository

```bash
git clone https://github.com/chouhanshaktiraj-netizen/Weather-Condition-Classification-SVM.git
```


## 2. Navigate to Project Folder

```bash
cd Weather-Condition-Classification-SVM
```


## 3. Install Dependencies

```bash
pip install -r requirements.txt
```


## 4. Run Application

```bash
python assignment6.py
```


---

# 📦 Requirements

Main Python libraries:


```
pandas
numpy
requests
scikit-learn
matplotlib
seaborn
```


Install using:

```bash
pip install -r requirements.txt
```


---

# 🔮 Future Improvements


Future enhancements planned:

- 🌧️ Multi-class weather prediction:
  - Sunny
  - Rainy
  - Cloudy
  - Stormy

- 📍 Location-based weather prediction

- 📊 Interactive weather dashboard

- 🚀 Deploy using:
  - Flask
  - Streamlit
  - FastAPI

- 📅 Train using historical weather datasets


---

# 👨‍💻 Author


## Shaktiraj Singh Chouhan

Integrated M.Tech Artificial Intelligence  
VIT Bhopal University


GitHub:

https://github.com/chouhanshaktiraj-netizen


---

# ⭐ Support

If you found this project useful:

⭐ Star the repository  
🍴 Fork the project  
🐛 Report issues  
💡 Suggest improvements  


---

# 📜 License

This project is developed for academic and educational purposes under the MIT License.