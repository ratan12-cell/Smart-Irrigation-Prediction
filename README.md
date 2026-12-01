# 🌱 Smart Irrigation Prediction System

## Project Overview
Smart Irrigation Prediction System is a Machine Learning-based web application that predicts whether crops need irrigation based on environmental and soil conditions.

## Features
- Predicts irrigation requirements.
- Supports multiple crop types.
- Takes soil moisture, temperature, humidity and rainfall as inputs.
- Displays prediction results.
- Stores prediction history.
- Provides model performance comparison.

## Machine Learning Algorithms
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM)

## Best Model
Random Forest achieved **98.90% accuracy** on the project's test dataset.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Seaborn
- Joblib

## Project Structure
```text
Smart-Irrigation/
├── dataset/
│   └── irrigation.csv
├── models/
│   ├── best_model.pkl
│   ├── model_comparison.csv
│   ├── accuracy_comparison.png
│   └── confusion_matrix.png
├── train_model.py
├── evaluate_model.py
├── app.py
├── requirements.txt
└── README.md
```

## How to Run

1. Clone the repository:
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Open the project folder:
```bash
cd Smart-Irrigation
```

3. Create and activate virtual environment:
```bash
python -m venv venv
source venv/bin/activate
```

4. Install dependencies:
```bash
pip install -r requirements.txt
```

5. Run the application:
```bash
python -m streamlit run app.py
```

## Note
The application currently accepts manually entered sensor values. It is not connected to physical IoT sensors. Accuracy is based on the available dataset's test split and does not guarantee real-world performance.

## Author
Ratnesh Prakash
