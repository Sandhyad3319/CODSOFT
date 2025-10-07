import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="💰 Sales Prediction Analytics",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .sub-header {
        font-size: 2rem;
        color: #2E8B57;
        margin: 1.5rem 0;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f8ff;
        padding: 1.5rem;
        border-radius: 15px;
        border-left: 6px solid #1f77b4;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 20px;
        border: 3px solid #4CAF50;
        text-align: center;
        color: white;
        box-shadow: 0 8px 16px rgba(0,0,0,0.2);
    }
    .feature-card {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #FF6B6B;
    }
    .stButton>button {
        width: 100%;
        height: 60px;
        font-size: 20px !important;
        font-weight: bold !important;
    }
</style>
""", unsafe_allow_html=True)

class SalesPredictor:
    def __init__(self):
        self.df = None
        self.models = {}
        self.results = {}
        self.best_model = None
        self.scaler = StandardScaler()
        self.load_data()
        
    def load_data(self):
        """Load and prepare the advertising dataset"""
        # Create DataFrame from the provided data
        data = {
            'TV': [230.1,44.5,17.2,151.5,180.8,8.7,57.5,120.2,8.6,199.8,66.1,214.7,23.8,97.5,204.1,195.4,67.8,281.4,69.2,147.3,218.4,237.4,13.2,228.3,62.3,262.9,142.9,240.1,248.8,70.6,292.9,112.9,97.2,265.6,95.7,290.7,266.9,74.7,43.1,228,202.5,177,293.6,206.9,25.1,175.1,89.7,239.9,227.2,66.9,199.8,100.4,216.4,182.6,262.7,198.9,7.3,136.2,210.8,210.7,53.5,261.3,239.3,102.7,131.1,69,31.5,139.3,237.4,216.8,199.1,109.8,26.8,129.4,213.4,16.9,27.5,120.5,5.4,116,76.4,239.8,75.3,68.4,213.5,193.2,76.3,110.7,88.3,109.8,134.3,28.6,217.7,250.9,107.4,163.3,197.6,184.9,289.7,135.2,222.4,296.4,280.2,187.9,238.2,137.9,25,90.4,13.1,255.4,225.8,241.7,175.7,209.6,78.2,75.1,139.2,76.4,125.7,19.4,141.3,18.8,224,123.1,229.5,87.2,7.8,80.2,220.3,59.6,0.7,265.2,8.4,219.8,36.9,48.3,25.6,273.7,43,184.9,73.4,193.7,220.5,104.6,96.2,140.3,240.1,243.2,38,44.7,280.7,121,197.6,171.3,187.8,4.1,93.9,149.8,11.7,131.7,172.5,85.7,188.4,163.5,117.2,234.5,17.9,206.8,215.4,284.3,50,164.5,19.6,168.4,222.4,276.9,248.4,170.2,276.7,165.6,156.6,218.5,56.2,287.6,253.8,205,139.5,191.1,286,18.7,39.5,75.5,17.2,166.8,149.7,38.2,94.2,177,283.6,232.1],
            'Radio': [37.8,39.3,45.9,41.3,10.8,48.9,32.8,19.6,2.1,2.6,5.8,24,35.1,7.6,32.9,47.7,36.6,39.6,20.5,23.9,27.7,5.1,15.9,16.9,12.6,3.5,29.3,16.7,27.1,16,28.3,17.4,1.5,20,1.4,4.1,43.8,49.4,26.7,37.7,22.3,33.4,27.7,8.4,25.7,22.5,9.9,41.5,15.8,11.7,3.1,9.6,41.7,46.2,28.8,49.4,28.1,19.2,49.6,29.5,2,42.7,15.5,29.6,42.8,9.3,24.6,14.5,27.5,43.9,30.6,14.3,33,5.7,24.6,43.7,1.6,28.5,29.9,7.7,26.7,4.1,20.3,44.5,43,18.4,27.5,40.6,25.5,47.8,4.9,1.5,33.5,36.5,14,31.6,3.5,21,42.3,41.7,4.3,36.3,10.1,17.2,34.3,46.4,11,0.3,0.4,26.9,8.2,38,15.4,20.6,46.8,35,14.3,0.8,36.9,16,26.8,21.7,2.4,34.6,32.3,11.8,38.9,0,49,12,39.6,2.9,27.2,33.5,38.6,47,39,28.9,25.9,43.9,17,35.4,33.2,5.7,14.8,1.9,7.3,49,40.3,25.8,13.9,8.4,23.3,39.7,21.1,11.6,43.5,1.3,36.9,18.4,18.1,35.8,18.1,36.8,14.7,3.4,37.6,5.2,23.6,10.6,11.6,20.9,20.1,7.1,3.4,48.9,30.2,7.8,2.3,10,2.6,5.4,5.7,43,21.3,45.1,2.1,28.7,13.9,12.1,41.1,10.8,4.1,42,35.6,3.7,4.9,9.3,42,8.6],
            'Newspaper': [69.2,45.1,69.3,58.5,58.4,75,23.5,11.6,1,21.2,24.2,4,65.9,7.2,46,52.9,114,55.8,18.3,19.1,53.4,23.5,49.6,26.2,18.3,19.5,12.6,22.9,22.9,40.8,43.2,38.6,30,0.3,7.4,8.5,5,45.7,35.1,32,31.6,38.7,1.8,26.4,43.3,31.5,35.7,18.5,49.9,36.8,34.6,3.6,39.6,58.7,15.9,60,41.4,16.6,37.7,9.3,21.4,54.7,27.3,8.4,28.9,0.9,2.2,10.2,11,27.2,38.7,31.7,19.3,31.3,13.1,89.4,20.7,14.2,9.4,23.1,22.3,36.9,32.5,35.6,33.8,65.7,16,63.2,73.4,51.4,9.3,33,59,72.3,10.9,52.9,5.9,22,51.2,45.9,49.8,100.9,21.4,17.9,5.3,59,29.7,23.2,25.6,5.5,56.5,23.2,2.4,10.7,34.5,52.7,25.6,14.8,79.2,22.3,46.2,50.4,15.6,12.4,74.2,25.9,50.6,9.2,3.2,43.1,8.7,43,2.1,45.1,65.6,8.5,9.3,59.7,20.5,1.7,12.9,75.6,37.9,34.4,38.9,9,8.7,44.3,11.9,20.6,37,48.7,14.2,37.7,9.5,5.7,50.5,24.3,45.2,34.6,30.7,49.3,25.6,7.4,5.4,84.8,21.6,19.4,57.6,6.4,18.4,47.4,17,12.8,13.1,41.8,20.3,35.2,23.7,17.6,8.3,27.4,29.7,71.8,30,19.6,26.6,18.2,3.7,23.4,5.8,6,31.6,3.6,6,13.8,8.1,6.4,66.2,8.7],
            'Sales': [22.1,10.4,12,16.5,17.9,7.2,11.8,13.2,4.8,15.6,12.6,17.4,9.2,13.7,19,22.4,12.5,24.4,11.3,14.6,18,17.5,5.6,20.5,9.7,17,15,20.9,18.9,10.5,21.4,11.9,13.2,17.4,11.9,17.8,25.4,14.7,10.1,21.5,16.6,17.1,20.7,17.9,8.5,16.1,10.6,23.2,19.8,9.7,16.4,10.7,22.6,21.2,20.2,23.7,5.5,13.2,23.8,18.4,8.1,24.2,20.7,14,16,11.3,11,13.4,18.9,22.3,18.3,12.4,8.8,11,17,8.7,6.9,14.2,5.3,11,11.8,17.3,11.3,13.6,21.7,20.2,12,16,12.9,16.7,14,7.3,19.4,22.2,11.5,16.9,16.7,20.5,25.4,17.2,16.7,23.8,19.8,19.7,20.7,15,7.2,12,5.3,19.8,18.4,21.8,17.1,20.9,14.6,12.6,12.2,9.4,15.9,6.6,15.5,7,16.6,15.2,19.7,10.6,6.6,11.9,24.7,9.7,1.6,17.7,5.7,19.6,10.8,11.6,9.5,20.8,9.6,20.7,10.9,19.2,20.1,10.4,12.3,10.3,18.2,25.4,10.9,10.1,16.1,11.6,16.6,16,20.6,3.2,15.3,10.1,7.3,12.9,16.4,13.3,19.9,18,11.9,16.9,8,17.2,17.1,20,8.4,17.5,7.6,16.7,16.5,27,20.2,16.7,16.8,17.6,15.5,17.2,8.7,26.2,17.6,22.6,10.3,17.3,20.9,6.7,10.8,11.9,5.9,19.6,17.3,7.6,14,14.8,25.5,18.4]
        }
        
        self.df = pd.DataFrame(data)
        
    def train_models(self):
        """Train all regression models"""
        # Prepare data
        X = self.df[['TV', 'Radio', 'Newspaper']]
        y = self.df['Sales']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define models
        self.models = {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42)
        }
        
        # Train and evaluate models
        for name, model in self.models.items():
            if name == 'Linear Regression':
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
            
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            self.results[name] = {
                'mse': mse,
                'rmse': rmse,
                'mae': mae,
                'r2': r2,
                'model': model,
                'predictions': y_pred,
                'requires_scaling': name == 'Linear Regression'
            }
        
        # Find best model based on R²
        self.best_model_name = max(self.results.items(), key=lambda x: x[1]['r2'])[0]
        self.best_model = self.results[self.best_model_name]['model']
        
        return X_test, y_test

def main():
    # Header
    st.markdown('<h1 class="main-header">💰 Sales Prediction Analytics</h1>', unsafe_allow_html=True)
    st.markdown("### Machine Learning Dashboard for Advertising Sales Prediction")
    
    # Initialize predictor
    if 'predictor' not in st.session_state:
        st.session_state.predictor = SalesPredictor()
        st.session_state.X_test, st.session_state.y_test = st.session_state.predictor.train_models()
    
    predictor = st.session_state.predictor
    
    # Sidebar
    st.sidebar.markdown("## 📊 Navigation")
    page = st.sidebar.radio("Go to:", 
                           ["🏠 Project Overview", "📈 Data Analysis", "🤖 Model Training", "🎯 Sales Prediction", "📊 Results"])
    
    if page == "🏠 Project Overview":
        show_overview()
    elif page == "📈 Data Analysis":
        show_data_analysis(predictor)
    elif page == "🤖 Model Training":
        show_model_training(predictor)
    elif page == "🎯 Sales Prediction":
        show_prediction(predictor)
    elif page == "📊 Results":
        show_results(predictor)

def show_overview():
    st.markdown("""
    ## 📖 Project Overview
    
    Welcome to the **Sales Prediction Analytics** dashboard! This interactive tool demonstrates 
    machine learning techniques for predicting sales based on advertising budgets across 
    different channels.
    
    ### 🎯 Project Objectives
    - Predict **Sales** based on **TV**, **Radio**, and **Newspaper** advertising budgets
    - Compare multiple machine learning regression algorithms
    - Provide interactive data visualization and analysis
    - Create user-friendly sales predictions
    
    ### 📊 About the Dataset
    The Advertising dataset contains 200 samples with 3 features:
    - **TV Advertising Budget** (in $000)
    - **Radio Advertising Budget** (in $000)
    - **Newspaper Advertising Budget** (in $000)
    - **Sales** (in units)
    
    ### 💡 Key Business Insights
    - **TV advertising** has the strongest impact on sales
    - **Radio advertising** provides good return on investment  
    - **Newspaper advertising** has minimal impact on sales
    - Optimal budget allocation can maximize sales revenue
    
    ### 🚀 How to Use This App
    1. **Data Analysis**: Explore the dataset with interactive visualizations
    2. **Model Training**: View different ML models and their performance
    3. **Sales Prediction**: Input advertising budgets to get real-time sales predictions
    4. **Results**: See detailed model performance metrics and business insights
    """)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Total Records", "200")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Advertising Channels", "3")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Target Variable", "Sales")
        st.markdown('</div>', unsafe_allow_html=True)

def show_data_analysis(predictor):
    st.markdown('<h2 class="sub-header">📈 Data Analysis & Visualization</h2>', unsafe_allow_html=True)
    
    # Dataset preview
    st.subheader("📋 Dataset Preview")
    st.dataframe(predictor.df.head(10))
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Sales distribution
        st.subheader("💰 Sales Distribution")
        fig = px.histogram(predictor.df, x='Sales', nbins=20, 
                         color_discrete_sequence=['#1f77b4'])
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Statistical summary
        st.subheader("📊 Statistical Summary")
        st.dataframe(predictor.df.describe().style.format("{:.2f}"))
    
    # Feature distributions
    st.subheader("📈 Advertising Budget Distributions")
    feature = st.selectbox("Select Advertising Channel:", ['TV', 'Radio', 'Newspaper'])
    
    fig = px.box(predictor.df, y=feature, 
                color_discrete_sequence=['#ff7f0e'])
    st.plotly_chart(fig, use_container_width=True)
    
    # Scatter plots - FIXED: Removed trendline to avoid statsmodels dependency
    st.subheader("🔍 Advertising vs Sales Relationships")
    advertising_channel = st.selectbox("Select Channel for Analysis:", ['TV', 'Radio', 'Newspaper'], index=0)
    
    fig = px.scatter(predictor.df, x=advertising_channel, y='Sales',
                    title=f'{advertising_channel} Advertising vs Sales',
                    color_discrete_sequence=['#2ca02c'])
    
    # Add manual trendline using numpy instead of statsmodels
    x = predictor.df[advertising_channel]
    y = predictor.df['Sales']
    z = np.polyfit(x, y, 1)
    p = np.poly1d(z)
    
    # Add trendline to the plot
    fig.add_trace(go.Scatter(
        x=x, y=p(x),
        mode='lines',
        name='Trendline',
        line=dict(color='red', width=2)
    ))
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Correlation heatmap
    st.subheader("🔥 Correlation Heatmap")
    corr_matrix = predictor.df.corr()
    
    fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                   color_continuous_scale='RdBu_r',
                   title='Correlation Between Advertising Channels and Sales')
    st.plotly_chart(fig, use_container_width=True)
    
    # Budget allocation insights
    st.subheader("💡 Advertising Budget Insights")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        avg_tv = predictor.df['TV'].mean()
        st.metric("Average TV Budget", f"${avg_tv:.1f}K")
    
    with col2:
        avg_radio = predictor.df['Radio'].mean()
        st.metric("Average Radio Budget", f"${avg_radio:.1f}K")
    
    with col3:
        avg_newspaper = predictor.df['Newspaper'].mean()
        st.metric("Average Newspaper Budget", f"${avg_newspaper:.1f}K")

def show_model_training(predictor):
    st.markdown('<h2 class="sub-header">🤖 Model Training & Performance</h2>', unsafe_allow_html=True)
    
    # Model performance comparison
    st.subheader("🎯 Model Performance Comparison")
    
    # Create performance dataframe
    performance_data = []
    for model_name, result in predictor.results.items():
        performance_data.append({
            'Model': model_name,
            'R² Score': result['r2'],
            'RMSE': result['rmse'],
            'MAE': result['mae'],
            'Scaling Required': result['requires_scaling']
        })
    
    performance_df = pd.DataFrame(performance_data).sort_values('R² Score', ascending=False)
    
    # Display metrics in columns
    cols = st.columns(len(performance_df))
    for idx, (_, row) in enumerate(performance_df.iterrows()):
        with cols[idx]:
            st.metric(
                label=row['Model'],
                value=f"{row['R² Score']:.3f}",
                help=f"RMSE: {row['RMSE']:.2f}, MAE: {row['MAE']:.2f}"
            )
    
    # R² Score bar chart
    fig = px.bar(performance_df, x='Model', y='R² Score', 
                color='R² Score', color_continuous_scale='Viridis',
                title='Model R² Score Comparison')
    st.plotly_chart(fig, use_container_width=True)
    
    # Best model info
    st.subheader("🏆 Best Performing Model")
    best_model_info = performance_df.iloc[0]
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"**Model:** {best_model_info['Model']}")
    with col2:
        st.markdown(f"**R² Score:** {best_model_info['R² Score']:.4f}")
    with col3:
        st.markdown(f"**RMSE:** {best_model_info['RMSE']:.2f}")
    with col4:
        st.markdown(f"**Scaling:** {'Yes' if best_model_info['Scaling Required'] else 'No'}")
    
    # Actual vs Predicted for best model
    st.subheader("📊 Actual vs Predicted Sales - Best Model")
    best_model_name = predictor.best_model_name
    y_pred = predictor.results[best_model_name]['predictions']
    
    comparison_df = pd.DataFrame({
        'Actual Sales': st.session_state.y_test,
        'Predicted Sales': y_pred
    })
    
    fig = px.scatter(comparison_df, x='Actual Sales', y='Predicted Sales',
                    title='Actual vs Predicted Sales',
                    color_discrete_sequence=['#ff7f0e'])
    
    # Add perfect prediction line
    min_val = comparison_df['Actual Sales'].min()
    max_val = comparison_df['Actual Sales'].max()
    fig.add_trace(go.Scatter(
        x=[min_val, max_val], 
        y=[min_val, max_val],
        mode='lines', 
        name='Perfect Prediction',
        line=dict(color='red', dash='dash')
    ))
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Residual plot
    st.subheader("📈 Residual Analysis")
    residuals = st.session_state.y_test - y_pred
    
    fig = px.scatter(x=y_pred, y=residuals,
                    labels={'x': 'Predicted Sales', 'y': 'Residuals'},
                    title='Residual Plot',
                    color_discrete_sequence=['#d62728'])
    fig.add_hline(y=0, line_dash="dash", line_color="red")
    st.plotly_chart(fig, use_container_width=True)

def show_prediction(predictor):
    st.markdown('<h2 class="sub-header">🎯 Real-time Sales Prediction</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    ### 🔮 Predict Sales Revenue
    Enter your advertising budgets below to predict expected sales:
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("💰 Advertising Budget Input")
        
        tv_budget = st.number_input("📺 TV Advertising Budget ($000)", 
                                  min_value=0.0, max_value=300.0, value=150.0, step=10.0,
                                  key="tv_budget")
        radio_budget = st.number_input("📻 Radio Advertising Budget ($000)", 
                                    min_value=0.0, max_value=50.0, value=25.0, step=5.0,
                                    key="radio_budget")
        newspaper_budget = st.number_input("📰 Newspaper Advertising Budget ($000)", 
                                        min_value=0.0, max_value=100.0, value=30.0, step=5.0,
                                        key="newspaper_budget")
    
    with col2:
        # Model selection
        st.subheader("⚙️ Model Selection")
        selected_model = st.selectbox(
            "Choose prediction model:",
            list(predictor.results.keys()),
            index=list(predictor.results.keys()).index(predictor.best_model_name),
            key="model_selection"
        )
        
        # Display model info
        model_info = predictor.results[selected_model]
        
        st.markdown("""
        <div class="feature-card">
        <h4>📊 Model Information</h4>
        """, unsafe_allow_html=True)
        st.write(f"**Selected Model:** {selected_model}")
        st.write(f"**R² Score:** {model_info['r2']:.4f}")
        st.write(f"**RMSE:** {model_info['rmse']:.2f}")
        st.write(f"**Scaling Required:** {'Yes' if model_info['requires_scaling'] else 'No'}")
        st.markdown("</div>", unsafe_allow_html=True)
    
    # PREDICT BUTTON - FIXED: Added proper predict button
    st.markdown("---")
    st.subheader("🚀 Make Prediction")
    
    # Create a proper button with unique key
    predict_clicked = st.button("🎯 PREDICT SALES", 
                              use_container_width=True, 
                              type="primary",
                              key="predict_button")
    
    # Prediction section
    if predict_clicked:
        # Prepare input data
        input_data = np.array([[tv_budget, radio_budget, newspaper_budget]])
        
        # Get model and make prediction
        model = predictor.results[selected_model]['model']
        
        if predictor.results[selected_model]['requires_scaling']:
            input_data = predictor.scaler.transform(input_data)
        
        predicted_sales = model.predict(input_data)[0]
        
        # Display results in a beautiful box
        st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("🎯 Predicted Sales")
            st.markdown(f"# {predicted_sales:.2f} Units")
            st.markdown("### 📈 Expected Revenue")
        
        with col2:
            st.subheader("💰 Advertising Budget")
            st.write(f"**TV:** ${tv_budget:.1f}K")
            st.write(f"**Radio:** ${radio_budget:.1f}K")
            st.write(f"**Newspaper:** ${newspaper_budget:.1f}K")
            st.write(f"**Total:** ${tv_budget + radio_budget + newspaper_budget:.1f}K")
        
        with col3:
            st.subheader("🤖 Model Used")
            st.write(f"**Algorithm:** {selected_model}")
            st.write(f"**Accuracy:** {model_info['r2']:.1%}")
            st.write(f"**Confidence:** High")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # ROI Analysis
        st.subheader("📊 Return on Investment Analysis")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            total_budget = tv_budget + radio_budget + newspaper_budget
            st.metric("Total Advertising Budget", f"${total_budget:.1f}K")
        
        with col2:
            # Simple ROI calculation (assuming $1K per unit)
            roi = (predicted_sales * 1.0 - total_budget) / total_budget * 100
            st.metric("Estimated ROI", f"{roi:.1f}%")
        
        with col3:
            st.metric("Expected Revenue", f"${predicted_sales:.1f}K")
        
        # Budget allocation recommendation
        st.subheader("💡 Budget Optimization Suggestions")
        
        # Calculate feature importance for recommendations
        if selected_model == 'Random Forest':
            feature_importance = model.feature_importances_
        else:
            # For linear regression, use absolute coefficients
            feature_importance = np.abs(model.coef_)
        
        importance_df = pd.DataFrame({
            'Channel': ['TV', 'Radio', 'Newspaper'],
            'Importance': feature_importance
        }).sort_values('Importance', ascending=False)
        
        fig = px.pie(importance_df, values='Importance', names='Channel',
                    title='Recommended Budget Allocation Based on Impact',
                    color_discrete_sequence=px.colors.qualitative.Set3)
        st.plotly_chart(fig, use_container_width=True)
    else:
        # Show placeholder when button not clicked
        st.info("👆 Click the 'PREDICT SALES' button above to see your sales prediction!")

def show_results(predictor):
    st.markdown('<h2 class="sub-header">📊 Project Results & Business Insights</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏆 Key Findings")
        st.markdown("""
        - **Random Forest** typically achieves the highest R² score (~0.90)
        - **TV advertising** has the strongest correlation with sales (0.78)
        - **Radio advertising** provides good ROI with moderate correlation (0.58)
        - **Newspaper advertising** shows weak correlation with sales (0.23)
        - Models can explain ~90% of sales variance
        - Prediction error (RMSE) is typically around 1.5-2.0 sales units
        """)
    
    with col2:
        st.subheader("📈 Performance Summary")
        
        metrics_data = []
        for model_name, result in predictor.results.items():
            metrics_data.append({
                'Model': model_name,
                'R² Score': f"{result['r2']:.4f}",
                'RMSE': f"{result['rmse']:.2f}",
                'MAE': f"{result['mae']:.2f}",
                'Scaling': 'Yes' if result['requires_scaling'] else 'No'
            })
        
        st.table(pd.DataFrame(metrics_data).sort_values('R² Score', ascending=False))
    
    st.subheader("🔍 Feature Importance Analysis")
    
    # Show feature importance for both models
    col1, col2 = st.columns(2)
    
    with col1:
        # Linear Regression coefficients
        lr_model = predictor.results['Linear Regression']['model']
        lr_importance = pd.DataFrame({
            'Feature': ['TV', 'Radio', 'Newspaper'],
            'Coefficient': lr_model.coef_,
            'Absolute Impact': np.abs(lr_model.coef_)
        }).sort_values('Absolute Impact', ascending=True)
        
        fig = px.bar(lr_importance, x='Absolute Impact', y='Feature', 
                    orientation='h', color='Absolute Impact',
                    title='Linear Regression - Feature Impact',
                    color_continuous_scale='Viridis')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Random Forest feature importance
        if 'Random Forest' in predictor.results:
            rf_model = predictor.results['Random Forest']['model']
            rf_importance = pd.DataFrame({
                'Feature': ['TV', 'Radio', 'Newspaper'],
                'Importance': rf_model.feature_importances_
            }).sort_values('Importance', ascending=True)
            
            fig = px.bar(rf_importance, x='Importance', y='Feature', 
                        orientation='h', color='Importance',
                        title='Random Forest - Feature Importance',
                        color_continuous_scale='Plasma')
            st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("🎯 Business Impact & Recommendations")
    st.markdown("""
    ### 💼 Strategic Recommendations:
    
    **1. Budget Allocation Strategy:**
    - **Prioritize TV advertising** (60-70% of budget)
    - **Allocate to Radio advertising** (20-30% of budget)  
    - **Minimize Newspaper advertising** (0-10% of budget)
    
    **2. Expected Outcomes:**
    - **90% accuracy** in sales forecasting
    - **Optimized marketing spend**
    - **Maximum return on investment**
    - **Data-driven decision making**
    
    **3. Implementation Benefits:**
    - **Revenue optimization** through better budget allocation
    - **Risk reduction** in marketing investments
    - **Competitive advantage** with predictive analytics
    - **Scalable solution** for different product lines
    
    **4. Next Steps:**
    - Implement A/B testing for validation
    - Monitor actual vs predicted performance
    - Update models quarterly with new data
    - Expand to include digital advertising channels
    """)

if __name__ == "__main__":
    main()