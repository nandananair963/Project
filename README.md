# 🌫️ AI Air Quality Index (AQI) Alert System
**CBSE Class 11 Artificial Intelligence (Code 843) — Capstone Project**

### 🌍 UN SDG Alignment
**SDG 13: Climate Action** & **SDG 3: Good Health and Well-Being**

### 🎯 Problem Statement (5W1H)
* **Who:** School students, PE teachers, and administrators in Noida/NCR.
* **What:** Unpredictable spikes in air pollution expose students to toxic air during outdoor assemblies and sports.
* **Where:** Open-air school playgrounds and assembly grounds.
* **When:** Especially during winter smog months (October–February).
* **Why:** Checking AQI right before assembly is often too late to reschedule events.
* **How:** Using a **Random Forest Machine Learning Classifier** trained on pollutant (`PM2.5`, `PM10`, `NO2`) and weather (`Wind Speed`) data, paired with live API feeds to forecast tomorrow's school safety level.

### 🛠️ Tech Stack
* **Language:** Python
* **AI/ML Algorithm:** Random Forest Classifier (`scikit-learn`)
* **Live Data API:** Open-Meteo Air Quality & Weather API
* **Web Deployment:** Streamlit Community Cloud
