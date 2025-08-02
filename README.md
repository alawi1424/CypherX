# CypherX: AI-Powered SOC Simulation and Threat Detection

Welcome to **CypherX**, an integrated project that combines artificial intelligence and front-end simulation to demonstrate a modern Security Operations Center (SOC) and smart threat detection using honeypots and predictive modeling.

---

## 🔐 Project Overview

This project has **two main components**:

### 1. **AI Threat Detection Model**
- A machine learning model (`AMAD.py`) trained on the **UNSW-NB15** dataset to detect cyber attacks.
- A Flask API (`app.py`) serves predictions using input data from a web form (`input_page.html`).
- The system uses an **XGBoost Classifier** with preprocessed and scaled data to classify traffic as an **attack or not**.

#### 🧠 Models Included:
- `xgb_unsw_nb15_top16.json`: Main model using top 11 features.
- `44features.json`: Trained on 44 features to predict if the traffic is an attack.
- `2target.json`: Trained on 44 features to predict both **attack status** and **attack type**.

#### 🧪 Testing Interface:
- `input_page.html`: A modern, responsive form where users input network traffic features and get AI-driven predictions from the Flask backend.

---

### 2. **Simulated SOC Desktop Environment**
A visual simulation designed to illustrate what happens when a honeypot file is accessed by an attacker.

#### 📂 Files:
- `desktop.html`: Mimics a Windows-like desktop with clickable app icons.
    - Clicking on the **"Top Secret"** file redirects the user to the dashboard via `index.html?alert=breach`.
- `dashboard.html`: A simulated **Security Operations Center (SOC) dashboard**.
    - Displays key metrics like total records, detected attacks, normal traffic.
    - Includes visualizations such as pie charts, bar graphs, and recent event logs.
    - If a breach is detected, a full-screen **red alert overlay** appears.

#### 🧪 Simulation Trigger:
- `index.html`: Handles logic to show a breach alert overlay if accessed with `?alert=breach` query param (e.g., from the honeypot icon).

---

## 🛠 Technologies Used

### 🧠 AI & Backend:
- Python
- Flask
- XGBoost
- scikit-learn
- Pandas, NumPy
- Joblib (for saving encoders and scalers)

### 🌐 Frontend:
- HTML5, CSS3
- JavaScript
- Vite (for one version of the index.html dashboard)

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- Install required Python libraries:
  ```bash
  pip install flask flask-cors xgboost scikit-learn pandas joblib
  ```

### Run the Flask API
```bash
python app.py
```

### Use the Input Page
- Open `input_page.html` in a browser.
- Enter values for all 11 features.
- Submit to get an AI-powered prediction.

### View SOC Simulation
- Open `desktop.html` in a browser.
- Click **"To Secret"** folder to simulate unauthorized access.
- You'll be redirected to `dashboard.html` showing the breach alert and SOC monitoring layout.

---

## 📁 Project Structure

```bash
.
├── app.py                      # Flask backend serving predictions
├── AMAD.py                     # Model training and evaluation script
├── input_page.html             # Frontend input form to interact with model
├── desktop.html                # Windows-style desktop simulation
├── dashboard.html              # SOC Dashboard with alert system
├── index.html                  # Alternate dashboard entry for breach simulation
├── xgb_unsw_nb15_top16.json    # Trained XGBoost model (top features)
├── 44features.json             # Model trained on 44 features
├── 2target.json                # Multi-target model (attack & attack type)
├── scaler.joblib               # Saved scaler used during training
├── label_encoders.joblib       # Saved encoders for categorical variables
```

---

## 🎯 Purpose

This project showcases:
- How **machine learning** can detect and classify cyber threats using network traffic data.
- How **honeypots** and SOC dashboards work in real environments.
- The **impact of unauthorized access attempts** and how they are logged and visualized in real time.

---

## 👨‍💻 Author

**CypherX** by [Ali Albuali & IBRAHIM ALZAHRANI]

---

## 📬 Contact

If you'd like to know more or collaborate on cybersecurity + AI projects, feel free to reach out!
