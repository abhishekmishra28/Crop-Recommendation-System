import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #f5f7fa;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-size: 18px;
        padding: 12px 24px;
        border-radius: 8px;
        border: none;
        width: 100%;
        transition: 0.3s;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #45a049;
        transform: scale(1.02);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .crop-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 30px;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        margin: 20px 0;
        animation: fadeIn 0.5s;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .crop-name {
        font-size: 48px;
        font-weight: bold;
        margin: 20px 0;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin: 10px 0;
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    }
    .header-text {
        color: #2c3e50;
        font-size: 42px;
        font-weight: bold;
        text-align: center;
        margin-bottom: 10px;
    }
    .subheader-text {
        color: #7f8c8d;
        font-size: 18px;
        text-align: center;
        margin-bottom: 30px;
    }
    div[data-testid="stMetricValue"] {
        font-size: 20px;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

# Load the model
@st.cache_resource
def load_model():
    try:
        with open('crop_recommendation_model.pkl', 'rb') as file:
            model = pickle.load(file)
        return model
    except FileNotFoundError:
        st.error("⚠️ Model file not found! Please make sure 'crop_recommendation_model.pkl' is in the same directory.")
        return None

# Crop information dictionary
crop_info = {
    'rice': {'emoji': '🌾', 'season': 'Kharif', 'duration': '3-6 months'},
    'maize': {'emoji': '🌽', 'season': 'Kharif/Rabi', 'duration': '3-5 months'},
    'chickpea': {'emoji': '🫘', 'season': 'Rabi', 'duration': '4-5 months'},
    'kidneybeans': {'emoji': '🫘', 'season': 'Kharif', 'duration': '3-4 months'},
    'pigeonpeas': {'emoji': '🫘', 'season': 'Kharif', 'duration': '5-6 months'},
    'mothbeans': {'emoji': '🫘', 'season': 'Kharif', 'duration': '3-4 months'},
    'mungbean': {'emoji': '🫛', 'season': 'Kharif', 'duration': '2-3 months'},
    'blackgram': {'emoji': '🫘', 'season': 'Kharif', 'duration': '2-3 months'},
    'lentil': {'emoji': '🫘', 'season': 'Rabi', 'duration': '4-5 months'},
    'pomegranate': {'emoji': '🍎', 'season': 'Year-round', 'duration': '6-7 months'},
    'banana': {'emoji': '🍌', 'season': 'Year-round', 'duration': '9-12 months'},
    'mango': {'emoji': '🥭', 'season': 'Summer', 'duration': '3-5 years'},
    'grapes': {'emoji': '🍇', 'season': 'Year-round', 'duration': '4-5 months'},
    'watermelon': {'emoji': '🍉', 'season': 'Summer', 'duration': '3-4 months'},
    'muskmelon': {'emoji': '🍈', 'season': 'Summer', 'duration': '2-3 months'},
    'apple': {'emoji': '🍎', 'season': 'Winter', 'duration': '5-6 months'},
    'orange': {'emoji': '🍊', 'season': 'Winter', 'duration': '6-8 months'},
    'papaya': {'emoji': '🍈', 'season': 'Year-round', 'duration': '9-11 months'},
    'coconut': {'emoji': '🥥', 'season': 'Year-round', 'duration': '12 months'},
    'cotton': {'emoji': '☁️', 'season': 'Kharif', 'duration': '5-6 months'},
    'jute': {'emoji': '🌿', 'season': 'Kharif', 'duration': '4-5 months'},
    'coffee': {'emoji': '☕', 'season': 'Year-round', 'duration': '6-8 months'}
}

# Header
st.markdown("<h1 class='header-text'>🌾 Crop Recommendation System</h1>", unsafe_allow_html=True)
st.markdown("<p class='subheader-text'>Discover the perfect crop for your soil and climate conditions</p>", unsafe_allow_html=True)

# Load model
model = load_model()

if model:
    # Sidebar
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/628/628283.png", width=100)
        st.title("📊 Input Parameters")
        st.markdown("---")
        
        st.subheader("💧 Soil Nutrients")
        N = st.number_input("Nitrogen (N)", min_value=0, max_value=150, value=90, 
                           help="Nitrogen content in the soil (kg/ha)")
        P = st.number_input("Phosphorus (P)", min_value=0, max_value=150, value=42,
                           help="Phosphorus content in the soil (kg/ha)")
        K = st.number_input("Potassium (K)", min_value=0, max_value=210, value=43,
                           help="Potassium content in the soil (kg/ha)")
        
        st.markdown("---")
        st.subheader("🌡️ Climate Conditions")
        temperature = st.slider("Temperature (°C)", min_value=0.0, max_value=50.0, value=20.87,
                                help="Average temperature in Celsius")
        humidity = st.slider("Humidity (%)", min_value=0.0, max_value=100.0, value=82.0,
                            help="Relative humidity percentage")
        
        st.markdown("---")
        st.subheader("🌱 Soil Properties")
        ph = st.slider("pH Level", min_value=0.0, max_value=14.0, value=6.5, step=0.1,
                      help="Soil pH level")
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=300.0, value=202.93,
                                   help="Average rainfall in mm")
        
        st.markdown("---")
        predict_button = st.button("🔮 Get Recommendation", use_container_width=True)
        
        # Add a reset button
        if st.button("🔄 Reset Values", use_container_width=True):
            st.rerun()

    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if predict_button:
            # Prepare input data
            input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
            
            # Make prediction
            with st.spinner("🌱 Analyzing soil and climate conditions..."):
                prediction = model.predict(input_data)[0]
            
            # Display result
            st.success("✅ Analysis Complete!")
            
            # Get crop info
            crop_emoji = crop_info.get(prediction.lower(), {}).get('emoji', '🌱')
            crop_season = crop_info.get(prediction.lower(), {}).get('season', 'N/A')
            crop_duration = crop_info.get(prediction.lower(), {}).get('duration', 'N/A')
            
            # Display crop card
            st.markdown(f"""
                <div class='crop-card'>
                    <div style='font-size: 80px;'>{crop_emoji}</div>
                    <div class='crop-name'>{prediction}</div>
                    <div style='font-size: 20px; margin-top: 10px;'>
                        This is the best crop for your conditions!
                    </div>
                </div>
            """, unsafe_allow_html=True)
            
            # Crop details
            st.markdown("### 📋 Crop Details")
            detail_col1, detail_col2, detail_col3 = st.columns(3)
            
            with detail_col1:
                st.markdown(f"""
                    <div class='metric-card'>
                        <h3 style='color: #3498db; margin: 0;'>🗓️ Season</h3>
                        <p style='font-size: 24px; font-weight: bold; margin: 10px 0; color: #2c3e50;'>{crop_season}</p>
                    </div>
                """, unsafe_allow_html=True)
            
            with detail_col2:
                st.markdown(f"""
                    <div class='metric-card'>
                        <h3 style='color: #e74c3c; margin: 0;'>⏱️ Duration</h3>
                        <p style='font-size: 24px; font-weight: bold; margin: 10px 0; color: #2c3e50;'>{crop_duration}</p>
                    </div>
                """, unsafe_allow_html=True)
            
            with detail_col3:
                st.markdown("""
                    <div class='metric-card'>
                        <h3 style='color: #2ecc71; margin: 0;'>✅ Status</h3>
                        <p style='font-size: 24px; font-weight: bold; margin: 10px 0; color: #2c3e50;'>Recommended</p>
                    </div>
                """, unsafe_allow_html=True)
            
            # Display input summary
            st.markdown("### 📊 Your Input Summary")
            summary_df = pd.DataFrame({
                'Parameter': ['Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Humidity', 'pH', 'Rainfall'],
                'Value': [N, P, K, temperature, humidity, ph, rainfall],
                'Unit': ['kg/ha', 'kg/ha', 'kg/ha', '°C', '%', '', 'mm']
            })
            st.dataframe(summary_df, hide_index=True, use_container_width=True)
            
            # Add confidence note
            st.info("💡 **Tip:** This recommendation is based on the Random Forest model trained on 2200 crop samples with 99.09% accuracy.")
            
        else:
            # Welcome message
            st.markdown("""
                <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                            padding: 40px; border-radius: 15px; color: white; text-align: center;
                            box-shadow: 0 10px 30px rgba(0,0,0,0.2);'>
                    <h2>🌾 Welcome to Crop Recommendation System</h2>
                    <p style='font-size: 18px; margin-top: 20px;'>
                        Enter soil nutrients, climate conditions, and soil properties in the sidebar
                        to get an AI-powered crop recommendation tailored to your specific conditions.
                    </p>
                    <p style='font-size: 16px; margin-top: 20px; opacity: 0.9;'>
                        👈 Fill in the parameters on the left and click "Get Recommendation"
                    </p>
                </div>
            """, unsafe_allow_html=True)
            
            # Feature cards
            st.markdown("### ✨ Key Features")
            feature_col1, feature_col2, feature_col3 = st.columns(3)
            
            with feature_col1:
                st.markdown("""
                    <div class='metric-card' style='text-align: center;'>
                        <div style='font-size: 50px;'>🎯</div>
                        <h3 style='color: #2c3e50;'>Accurate Predictions</h3>
                        <p style='color: #7f8c8d;'>Advanced ML algorithms</p>
                    </div>
                """, unsafe_allow_html=True)
            
            with feature_col2:
                st.markdown("""
                    <div class='metric-card' style='text-align: center;'>
                        <div style='font-size: 50px;'>⚡</div>
                        <h3 style='color: #2c3e50;'>Instant Results</h3>
                        <p style='color: #7f8c8d;'>Get recommendations in seconds</p>
                    </div>
                """, unsafe_allow_html=True)
            
            with feature_col3:
                st.markdown("""
                    <div class='metric-card' style='text-align: center;'>
                        <div style='font-size: 50px;'>🌍</div>
                        <h3 style='color: #2c3e50;'>22 Crop Types</h3>
                        <p style='color: #7f8c8d;'>Comprehensive database of crops</p>
                    </div>
                """, unsafe_allow_html=True)
            
            # How it works section
            st.markdown("---")
            st.markdown("### 🔍 How It Works")
            
            how_col1, how_col2, how_col3, how_col4 = st.columns(4)
            
            with how_col1:
                st.markdown("""
                    <div style='text-align: center; padding: 20px;'>
                        <div style='font-size: 40px; margin-bottom: 10px;'>1️⃣</div>
                        <h4 style='color: #ffffff;'>Input Data</h4>
                        <p style='color: #7f8c8d; font-size: 14px;'>Enter soil & climate parameters</p>
                    </div>
                """, unsafe_allow_html=True)
            
            with how_col2:
                st.markdown("""
                    <div style='text-align: center; padding: 20px;'>
                        <div style='font-size: 40px; margin-bottom: 10px;'>2️⃣</div>
                        <h4 style='color: #ffffff;'>AI Analysis</h4>
                        <p style='color: #7f8c8d; font-size: 14px;'>Model processes your data</p>
                    </div>
                """, unsafe_allow_html=True)
            
            with how_col3:
                st.markdown("""
                    <div style='text-align: center; padding: 20px;'>
                        <div style='font-size: 40px; margin-bottom: 10px;'>3️⃣</div>
                        <h4 style='color: #ffffff;'>Prediction</h4>
                        <p style='color: #7f8c8d; font-size: 14px;'>Best crop identified</p>
                    </div>
                """, unsafe_allow_html=True)
            
            with how_col4:
                st.markdown("""
                    <div style='text-align: center; padding: 20px;'>
                        <div style='font-size: 40px; margin-bottom: 10px;'>4️⃣</div>
                        <h4 style='color: #ffffff;'>Results</h4>
                        <p style='color: #7f8c8d; font-size: 14px;'>Get detailed insights</p>
                    </div>
                """, unsafe_allow_html=True)
    
    with col2:
        # About section with tabs
        tab1, tab2 = st.tabs(["📊 Model Info", "ℹ️ About"])
        
        with tab1:
            st.markdown("#### 🏆 Model Performance")
            
            # Performance metrics
            perf_col1, perf_col2 = st.columns(2)
            with perf_col1:
                st.metric("Accuracy", "99.09%", delta="Best Model", delta_color="normal")
            with perf_col2:
                st.metric("Algorithm", "Random Forest")
            
            st.markdown("---")
            
            # Model comparison chart
            st.markdown("#### 📈 Model Comparison")
            
            # Create comparison data
            model_data = {
                'Model': ['RF', 'GB', 'DT', 'SVM'],
                'Accuracy': [99.09, 98.86, 98.18, 97.95]
            }
            comparison_df = pd.DataFrame(model_data)
            
            # Create chart
            fig, ax = plt.subplots(figsize=(5, 3))
            colors = ['#4ECDC4', '#96CEB4', '#FF6B6B', '#45B7D1']
            bars = ax.bar(comparison_df['Model'], comparison_df['Accuracy'], color=colors, edgecolor='white', linewidth=2)
            
            ax.set_ylabel('Accuracy (%)', fontsize=10, fontweight='bold')
            ax.set_ylim(96.5, 100)
            ax.set_facecolor('#f8f9fa')
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            
            # Add value labels
            for bar, value in zip(bars, comparison_df['Accuracy']):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.15,
                       f'{value}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
            
            plt.tight_layout()
            st.pyplot(fig)
            
            st.caption("RF: Random Forest | GB: Gradient Boosting | DT: Decision Tree")
            st.caption("Trained on 2200 samples with 80-20 train-test split")
            
            st.markdown("---")
            
            # Technical specs
            st.markdown("#### ⚙️ Technical Specs")
            
            spec_col1, spec_col2 = st.columns(2)
            with spec_col1:
                st.metric("Dataset Size", "2200")
                st.metric("Features", "7")
            with spec_col2:
                st.metric("Estimators", "100")
                st.metric("Test Split", "20%")
        
        with tab2:
            st.markdown("#### ℹ️ About the System")
            st.write("This system uses **Random Forest Classifier** to recommend the most suitable crop based on soil composition and environmental conditions.")
            
            st.markdown("---")
            
            st.markdown("#### 📌 Input Parameters")
            st.write("**N, P, K:** Essential soil nutrients (kg/ha)")
            st.write("**Temperature:** Average temperature (°C)")
            st.write("**Humidity:** Relative humidity (%)")
            st.write("**pH:** Soil acidity/alkalinity")
            st.write("**Rainfall:** Average rainfall (mm)")
            
            st.markdown("---")
            
            st.markdown("#### 🎯 Supported Crops (22)")
            
            with st.expander("View all crops"):
                crops_list = [
                    "Rice", "Maize", "Chickpea", "Kidney Beans", 
                    "Pigeon Peas", "Moth Beans", "Mung Bean", "Black Gram",
                    "Lentil", "Pomegranate", "Banana", "Mango", "Grapes",
                    "Watermelon", "Muskmelon", "Apple", "Orange", "Papaya",
                    "Coconut", "Cotton", "Jute", "Coffee"
                ]
                for i in range(0, len(crops_list), 2):
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.write(f"• {crops_list[i]}")
                    if i + 1 < len(crops_list):
                        with col_b:
                            st.write(f"• {crops_list[i+1]}")

    # Footer
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; color: #7f8c8d; padding: 20px;'>
            <p>Made with ❤️ using Streamlit | © 2024 Crop Recommendation System</p>
            <p style='font-size: 12px;'>For educational purposes only</p>
        </div>
    """, unsafe_allow_html=True)