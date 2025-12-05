# 🌾 Crop Recommendation System

A Machine Learning project that recommends the most suitable crop based on soil composition and environmental conditions using various ML algorithms.

## 📋 Project Overview

This project evaluates multiple machine learning models (Decision Trees, Random Forest, SVM, and Gradient Boosting) to find the best model for crop recommendation. The best model is then deployed using a user-friendly Streamlit web application.

## 🎯 Features

- **Model Evaluation**: Compare 4 different ML algorithms
- **High Accuracy**: Achieves >95% accuracy
- **Interactive UI**: Beautiful Streamlit frontend
- **Real-time Predictions**: Instant crop recommendations
- **22 Crop Types**: Comprehensive crop database
- **Detailed Analysis**: Feature importance and model comparison

## 📁 Project Structure

```
crop-recommendation-system/
│
├── model_evaluation.ipynb          # Jupyter notebook for model training
├── app.py                          # Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── Crop_Recommendation.csv        # Dataset (you need to add this)
├── crop_recommendation_model.pkl  # Trained model (generated after running notebook)
└── scaler.pkl                     # Scaler object (generated after running notebook)
```

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip (Python package installer)

### Step 1: Clone or Download the Project

```bash
# If you have git installed
git clone <your-repo-url>
cd crop-recommendation-system

# Or simply download and extract the project folder
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Add Your Dataset

Place your `Crop_Recommendation.csv` file in the project root directory.

### Step 4: Train the Model

Open and run the Jupyter notebook:

```bash
jupyter notebook model_evaluation.ipynb
```

Run all cells in the notebook. This will:
- Load and analyze the dataset
- Train 4 different ML models
- Compare their performance
- Save the best model (`crop_recommendation_model.pkl`)
- Save the scaler (`scaler.pkl`)

### Step 5: Run the Streamlit App

```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`

## 📊 Dataset Information

The dataset contains 2200 samples with the following features:

- **N**: Nitrogen content in soil (kg/ha)
- **P**: Phosphorus content in soil (kg/ha)
- **K**: Potassium content in soil (kg/ha)
- **Temperature**: Temperature in Celsius
- **Humidity**: Relative humidity in %
- **pH**: pH value of soil
- **Rainfall**: Rainfall in mm
- **Label**: Crop type (target variable)

### Supported Crops (22 types):
Rice, Maize, Chickpea, Kidney Beans, Pigeon Peas, Moth Beans, Mung Bean, Black Gram, Lentil, Pomegranate, Banana, Mango, Grapes, Watermelon, Muskmelon, Apple, Orange, Papaya, Coconut, Cotton, Jute, Coffee

## 🤖 Models Evaluated

1. **Decision Tree Classifier**
2. **Random Forest Classifier** ⭐ (Usually the best performer)
3. **Support Vector Machine (SVM)**
4. **Gradient Boosting Classifier**

## 💻 Usage

### Using the Streamlit App:

1. Enter soil nutrient values (N, P, K)
2. Set climate conditions (Temperature, Humidity)
3. Input soil properties (pH, Rainfall)
4. Click "Get Recommendation"
5. View the recommended crop with details

### Using the Model Programmatically:

```python
import pickle
import numpy as np

# Load the model
with open('crop_recommendation_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Make prediction
# Format: [N, P, K, Temperature, Humidity, pH, Rainfall]
input_data = np.array([[90, 42, 43, 20.87, 82.0, 6.5, 202.93]])
prediction = model.predict(input_data)

print(f"Recommended Crop: {prediction[0]}")
```

## 📈 Model Performance

The Random Forest model typically achieves:
- **Accuracy**: ~99%
- **Precision**: High across all crop classes
- **Recall**: Consistent performance
- **F1-Score**: Excellent balance

## 🎨 Screenshots

The Streamlit app features:
- Clean, modern UI with gradient designs
- Interactive input sliders and number fields
- Real-time crop recommendations
- Detailed crop information cards
- Input summary visualization

## 🛠️ Technologies Used

- **Python**: Core programming language
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations
- **Scikit-learn**: Machine learning models
- **Streamlit**: Web application framework
- **Matplotlib & Seaborn**: Data visualization
- **Pickle**: Model serialization

## 📝 Notes

- The model is trained on the provided dataset and may need retraining for different regions
- Ensure all input values are within realistic ranges
- The system provides recommendations based on soil and climate conditions only

## 🤝 Contributing

Feel free to fork this project and submit pull requests for any improvements!

## 📄 License

This project is created for educational purposes.

## 👨‍💻 Author

ABHISHEK KUMAR MISHRA

## 🙏 Acknowledgments

- Dataset source: https://figshare.com/articles/dataset/Crop_Recommendation_dataset/26308696?file=47707906
- Inspiration: Agricultural technology and precision farming

---

**Happy Farming! 🌱**
