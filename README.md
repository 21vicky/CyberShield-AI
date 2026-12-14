# 🛡️ CyberShield AI
### AI-Powered Network Intrusion Detection System

CyberShield AI is a machine-learning-based network intrusion detection system that analyzes network traffic and classifies it into two categories: **BENIGN** and **DDoS**.

Built using Python, Scikit-learn, Random Forest and Streamlit, the project provides an interactive cybersecurity dashboard for network traffic analysis and threat detection.

---

## 🚀 Features

- Network traffic dataset inspection and preprocessing.
- Missing value and duplicate record handling.
- Infinite value handling.
- Random Forest machine learning classification.
- BENIGN and DDoS traffic detection.
- Prediction confidence scores.
- Actual vs Predicted validation.
- Confusion matrix and classification report.
- Feature importance visualization.
- Interactive Streamlit dashboard.
- Downloadable detection reports.

## Application Screenshots

### Dashboard
![Dashboard](assets/dashboard.png)

### Threat Detection
![Threat Detection](assets/threat-detection.png)
![Threat Detection](assets/threat-detection1.png)

### Model Insights
![Model Insights](assets/model-insights.png)

### About
![About](assets/about.png)

## 🧰 Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas | Data processing |
| NumPy | Numerical computing |
| Scikit-learn | Machine learning |
| Random Forest | Classification algorithm |
| Streamlit | Interactive dashboard |
| Joblib | Model persistence |
| Matplotlib | Data visualization |

## 📂 Project Structure

```text
CyberShield-AI/
│
├── app.py
│
├── data/
│   ├── network_traffic.csv
│   └── processed_traffic.csv
│
├── models/
│   └── cybershield_model.joblib
│
├── src/
│   ├── preprocess.py
│   └── train.py
│
├── .gitignore
└── README.md
```

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["Network Traffic Dataset"] --> B["Dataset Inspection"]
    B --> C["Data Preprocessing"]
    C --> D["Data Cleaning"]
    D --> E["Processed Dataset"]
    E --> F["Random Forest Training"]
    F --> G["Model Evaluation"]
    G --> H["Trained Model"]
    H --> I["Streamlit Dashboard"]
    J["Upload Network Traffic CSV"] --> I
    I --> K["Feature Validation"]
    K --> L["Threat Prediction"]
    L --> M["BENIGN / DDoS"]
    M --> N["Performance Validation"]
    N --> O["Detection Report"]
```

## 📊 Dataset

**Dataset:** CIC-IDS2017

The project uses network traffic flow records containing numerical network features and classification labels.

### Detection Classes

| Class | Description |
|---|---|
| BENIGN | Normal network traffic |
| DDoS | Distributed Denial of Service traffic |

### Dataset Preparation

The preprocessing pipeline handles:

- Missing values
- Infinite values
- Duplicate records
- Data type optimization

## 🤖 Machine Learning Model

**Algorithm:** Random Forest Classifier

The model is trained using numerical network traffic features to distinguish normal traffic from DDoS traffic.

### Training Results

| Metric | Result |
|---|---:|
| Training samples | 178,465 |
| Testing samples | 44,617 |
| Features | 78 |
| Accuracy | 99.99% |

### Classification Results

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| BENIGN | 99.98% | 100% | 99.99% |
| DDoS | 100% | 99.99% | 99.99% |

**Note:** These results are from a random train/test split of the same dataset. They do not establish performance on independent network traffic. Further testing on unseen captures is required.

## 🖥️ Dashboard Modules

### 1. Dashboard
- Dataset statistics
- BENIGN and DDoS distribution
- Model information
- Security overview

### 2. Threat Detection
- Upload network traffic CSV files
- Predict network traffic categories
- Display prediction confidence
- Compare actual and predicted labels when available
- Generate confusion matrix and classification report
- Download detection reports

### 3. Model Insights
- Random Forest feature importance
- Top 15 important features
- Feature importance table

### 4. About
- Project overview
- Technology stack
- System capabilities
- Current limitations

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or later
- pip
- Git

### Step 1: Clone the repository

```bash
git clone https://github.com/21vicky/CyberShield-AI.git
```

```bash
cd CyberShield-AI
```

### Step 2: Create virtual environment

```bash
python -m venv venv
```

### Step 3: Activate environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit joblib
```

### Step 5: Prepare the dataset

Place the input dataset at:

```text
data/network_traffic.csv
```

Run preprocessing:

```bash
python src/preprocess.py
```

### Step 6: Train the model

```bash
python src/train.py
```

Ensure the trained model is saved at:

```text
models/cybershield_model.joblib
```

### Step 7: Launch the dashboard

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal.

## 🔐 Current Limitations

- Supports binary classification: BENIGN and DDoS.
- Requires compatible CSV network traffic features.
- Processes up to 50,000 valid records per upload.
- Performs offline CSV-based analysis, not live packet monitoring.
- Model performance requires independent validation before production use.

## 🔮 Future Improvements

- Multi-class intrusion detection.
- Live network traffic monitoring.
- Real-time security alerts.
- Advanced explainable AI integration.
- Model performance monitoring.
- Improved cybersecurity analytics.

## 👨‍💻 Developer

**Vignesh U.**

GitHub: [@21vicky](https://github.com/21vicky)

Project: [CyberShield-AI](https://github.com/21vicky/CyberShield-AI)

---

⭐ If you find this project interesting, consider starring the repository.

**CyberShield AI – Building Intelligent Network Security with Machine Learning.**
