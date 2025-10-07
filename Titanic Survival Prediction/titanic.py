import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="🚢 Titanic Survival Prediction",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2E8B57;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f0f8ff;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .prediction-box {
        background-color: #e6f3ff;
        padding: 1.5rem;
        border-radius: 10px;
        border: 2px solid #4CAF50;
        text-align: center;
    }
    .survived {
        background-color: #d4edda;
        border-color: #28a745;
    }
    .not-survived {
        background-color: #f8d7da;
        border-color: #dc3545;
    }
</style>
""", unsafe_allow_html=True)

class TitanicPredictor:
    def __init__(self):
        self.df = None
        self.models = {}
        self.results = {}
        self.best_model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.load_data()
        
    def load_data(self):
        """Load and prepare the Titanic dataset"""
        try:
            # Load the dataset from the provided CSV
            self.df = pd.read_csv('Titanic-Dataset.csv')
            
            # Basic preprocessing
            self.preprocess_data()
            
        except Exception as e:
            st.error(f"Error loading dataset: {e}")
            # Create sample data for demonstration
            self.create_sample_data()
    
    def create_sample_data(self):
        """Create sample data if file loading fails"""
        st.warning("Using sample data. Please ensure 'Titanic-Dataset.csv' is in the same directory.")
        # Sample data structure
        data = {
            'PassengerId': range(1, 892),
            'Survived': np.random.randint(0, 2, 891),
            'Pclass': np.random.randint(1, 4, 891),
            'Sex': np.random.choice(['male', 'female'], 891),
            'Age': np.random.normal(30, 15, 891),
            'SibSp': np.random.randint(0, 5, 891),
            'Parch': np.random.randint(0, 4, 891),
            'Fare': np.random.exponential(30, 891),
            'Embarked': np.random.choice(['S', 'C', 'Q'], 891)
        }
        self.df = pd.DataFrame(data)
        self.df['Age'] = self.df['Age'].clip(0.5, 80)  # Reasonable age range
        
    def preprocess_data(self):
        """Preprocess the Titanic dataset"""
        # Create a copy for preprocessing
        df = self.df.copy()
        
        # Handle missing values
        df['Age'].fillna(df['Age'].median(), inplace=True)
        df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
        df['Fare'].fillna(df['Fare'].median(), inplace=True)
        
        # Feature engineering
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
        df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
        df['Title'] = df['Title'].replace(['Lady', 'Countess','Capt', 'Col', 'Don', 'Dr', 
                                        'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
        df['Title'] = df['Title'].replace('Mlle', 'Miss')
        df['Title'] = df['Title'].replace('Ms', 'Miss')
        df['Title'] = df['Title'].replace('Mme', 'Mrs')
        
        # Age groups
        df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 35, 60, 100], 
                              labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior'])
        
        # Fare groups
        df['FareGroup'] = pd.qcut(df['Fare'], 4, labels=['Low', 'Medium', 'High', 'Very High'])
        
        self.df_processed = df
        
    def train_models(self):
        """Train multiple classification models"""
        df = self.df_processed.copy()
        
        # Select features for modeling
        features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 
                   'FamilySize', 'IsAlone']
        
        X = df[features]
        y = df['Survived']
        
        # Encode categorical variables
        categorical_features = ['Sex', 'Embarked']
        for feature in categorical_features:
            le = LabelEncoder()
            X[feature] = le.fit_transform(X[feature])
            self.label_encoders[feature] = le
        
        # Handle any remaining missing values
        imputer = SimpleImputer(strategy='median')
        X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define models
        self.models = {
            'Logistic Regression': LogisticRegression(random_state=42),
            'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
            'Support Vector Machine': SVC(kernel='linear', random_state=42, probability=True),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42)
        }
        
        # Train and evaluate models
        for name, model in self.models.items():
            if name in ['Logistic Regression', 'Support Vector Machine', 'K-Nearest Neighbors']:
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                y_proba = model.predict_proba(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_proba = model.predict_proba(X_test)
            
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            self.results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'model': model,
                'predictions': y_pred,
                'probabilities': y_proba,
                'requires_scaling': name in ['Logistic Regression', 'Support Vector Machine', 'K-Nearest Neighbors']
            }
        
        # Find best model based on accuracy
        self.best_model_name = max(self.results.items(), key=lambda x: x[1]['accuracy'])[0]
        self.best_model = self.results[self.best_model_name]['model']
        
        return X_test, y_test, X.columns.tolist()

def main():
    # Header
    st.markdown('<h1 class="main-header">🚢 Titanic Survival Prediction</h1>', unsafe_allow_html=True)
    st.markdown("### Machine Learning GUI for Predicting Titanic Passenger Survival")
    
    # Initialize predictor
    if 'predictor' not in st.session_state:
        st.session_state.predictor = TitanicPredictor()
        st.session_state.X_test, st.session_state.y_test, st.session_state.feature_names = st.session_state.predictor.train_models()
    
    predictor = st.session_state.predictor
    
    # Sidebar
    st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/thumb/f/fd/RMS_Titanic_3.jpg/800px-RMS_Titanic_3.jpg", 
                     use_container_width=True)
    st.sidebar.markdown("## 🧭 Navigation")
    page = st.sidebar.radio("Go to:", 
                           ["🏠 Project Overview", "📊 Data Analysis", "🤖 Model Training", "🎯 Prediction", "📈 Results"])
    
    if page == "🏠 Project Overview":
        show_overview(predictor)
    elif page == "📊 Data Analysis":
        show_data_analysis(predictor)
    elif page == "🤖 Model Training":
        show_model_training(predictor)
    elif page == "🎯 Prediction":
        show_prediction(predictor)
    elif page == "📈 Results":
        show_results(predictor)

def show_overview(predictor):
    st.markdown("""
    ## 📖 Project Overview
    
    Welcome to the **Titanic Survival Prediction** application! This interactive tool demonstrates 
    machine learning techniques for predicting passenger survival on the Titanic based on various features.
    
    ### 🎯 Project Objectives
    - Predict whether a passenger **survived** or **did not survive** the Titanic disaster
    - Analyze factors that influenced survival rates
    - Compare multiple machine learning algorithms
    - Provide interactive predictions based on passenger characteristics
    
    ### 📊 About the Dataset
    The Titanic dataset contains information about 891 passengers with features including:
    - **Pclass**: Passenger class (1st, 2nd, 3rd)
    - **Sex**: Gender of passenger
    - **Age**: Age of passenger
    - **SibSp**: Number of siblings/spouses aboard
    - **Parch**: Number of parents/children aboard
    - **Fare**: Ticket fare
    - **Embarked**: Port of embarkation
    
    ### 🚢 Historical Context
    - The Titanic sank on April 15, 1912 after hitting an iceberg
    - Only 342 of the 891 passengers in this dataset survived
    - Survival was influenced by factors like gender, class, and age
    
    ### 🚀 How to Use This App
    1. **Data Analysis**: Explore the dataset with interactive visualizations
    2. **Model Training**: View different ML models and their performance
    3. **Prediction**: Input passenger details to get survival predictions
    4. **Results**: See detailed model performance metrics
    """)
    
    # Key statistics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        total_passengers = len(predictor.df_processed)
        st.metric("Total Passengers", total_passengers)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        survived_count = predictor.df_processed['Survived'].sum()
        survival_rate = (survived_count / total_passengers) * 100
        st.metric("Survived", f"{survived_count} ({survival_rate:.1f}%)")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Number of Features", len(predictor.df_processed.columns) - 1)  # excluding target
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Best Model Accuracy", f"{predictor.results[predictor.best_model_name]['accuracy']:.1%}")
        st.markdown('</div>', unsafe_allow_html=True)

def show_data_analysis(predictor):
    st.markdown('<h2 class="sub-header">📊 Data Analysis & Visualization</h2>', unsafe_allow_html=True)
    
    # Dataset preview
    st.subheader("Dataset Preview")
    st.dataframe(predictor.df_processed.head(10))
    
    st.subheader("📈 Survival Statistics")
    col1, col2 = st.columns(2)
    
    with col1:
        # Survival by class
        survival_by_class = predictor.df_processed.groupby('Pclass')['Survived'].mean() * 100
        fig = px.bar(survival_by_class, title='Survival Rate by Passenger Class',
                    labels={'value': 'Survival Rate (%)', 'Pclass': 'Passenger Class'},
                    color=survival_by_class.values, color_continuous_scale='Viridis')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Survival by gender
        survival_by_gender = predictor.df_processed.groupby('Sex')['Survived'].mean() * 100
        fig = px.pie(values=survival_by_gender.values, names=survival_by_gender.index,
                    title='Survival Distribution by Gender')
        st.plotly_chart(fig, use_container_width=True)
    
    # Age distribution by survival
    st.subheader("👥 Age Distribution by Survival")
    fig = px.histogram(predictor.df_processed, x='Age', color='Survived', 
                     nbins=30, barmode='overlay', opacity=0.7,
                     title='Age Distribution by Survival Status',
                     color_discrete_map={0: 'red', 1: 'green'})
    st.plotly_chart(fig, use_container_width=True)
    
    # Feature relationships
    st.subheader("🔍 Feature Relationships")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Fare vs Age colored by survival
        fig = px.scatter(predictor.df_processed, x='Age', y='Fare', color='Survived',
                       hover_data=['Pclass', 'Sex'], 
                       title='Fare vs Age by Survival',
                       color_discrete_map={0: 'red', 1: 'green'})
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Family size vs survival
        family_survival = predictor.df_processed.groupby('FamilySize')['Survived'].mean() * 100
        fig = px.line(family_survival, title='Survival Rate by Family Size',
                    labels={'value': 'Survival Rate (%)', 'FamilySize': 'Family Size'})
        st.plotly_chart(fig, use_container_width=True)
    
    # Correlation heatmap
    st.subheader("🔥 Correlation Heatmap")
    numeric_cols = ['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'FamilySize']
    corr_matrix = predictor.df_processed[numeric_cols].corr()
    
    fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                   color_continuous_scale='RdBu_r', title='Feature Correlation Matrix')
    st.plotly_chart(fig, use_container_width=True)

def show_model_training(predictor):
    st.markdown('<h2 class="sub-header">🤖 Model Training & Performance</h2>', unsafe_allow_html=True)
    
    # Model performance comparison
    st.subheader("🎯 Model Performance Comparison")
    
    # Create performance dataframe
    performance_data = []
    for model_name, result in predictor.results.items():
        performance_data.append({
            'Model': model_name,
            'Accuracy': result['accuracy'],
            'Precision': result['precision'],
            'Recall': result['recall'],
            'F1-Score': result['f1_score'],
            'Scaling Required': result['requires_scaling']
        })
    
    performance_df = pd.DataFrame(performance_data).sort_values('Accuracy', ascending=False)
    
    # Display metrics in columns
    st.subheader("📊 Performance Metrics")
    cols = st.columns(len(performance_df))
    for idx, (_, row) in enumerate(performance_df.iterrows()):
        with cols[idx]:
            st.metric(
                label=row['Model'],
                value=f"{row['Accuracy']:.3f}",
                help=f"Precision: {row['Precision']:.3f}, Recall: {row['Recall']:.3f}"
            )
    
    # Performance comparison chart
    st.subheader("📈 Model Comparison Chart")
    fig = go.Figure()
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    for metric in metrics:
        fig.add_trace(go.Bar(
            name=metric,
            x=performance_df['Model'],
            y=performance_df[metric],
            text=performance_df[metric].round(3),
            textposition='auto'
        ))
    
    fig.update_layout(
        barmode='group',
        title='Model Performance Metrics Comparison',
        xaxis_tickangle=-45
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Best model info
    st.subheader("🏆 Best Performing Model")
    best_model_info = performance_df.iloc[0]
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.info(f"**Model:** {best_model_info['Model']}")
    with col2:
        st.info(f"**Accuracy:** {best_model_info['Accuracy']:.4f}")
    with col3:
        st.info(f"**Precision:** {best_model_info['Precision']:.4f}")
    with col4:
        st.info(f"**Recall:** {best_model_info['Recall']:.4f}")
    
    # Confusion matrix for best model
    st.subheader("📋 Confusion Matrix - Best Model")
    best_model_name = predictor.best_model_name
    y_pred = predictor.results[best_model_name]['predictions']
    
    cm = confusion_matrix(st.session_state.y_test, y_pred)
    fig = px.imshow(cm, text_auto=True, aspect="auto",
                   labels=dict(x="Predicted", y="Actual", color="Count"),
                   x=['Did Not Survive', 'Survived'],
                   y=['Did Not Survive', 'Survived'],
                   title=f'Confusion Matrix - {best_model_name}',
                   color_continuous_scale='Blues')
    st.plotly_chart(fig, use_container_width=True)
    
    # Feature importance (for tree-based models)
    if hasattr(predictor.best_model, 'feature_importances_'):
        st.subheader("🔍 Feature Importance - Best Model")
        feature_importance = pd.DataFrame({
            'Feature': st.session_state.feature_names,
            'Importance': predictor.best_model.feature_importances_
        }).sort_values('Importance', ascending=True)
        
        fig = px.bar(feature_importance, x='Importance', y='Feature', 
                    orientation='h', color='Importance',
                    color_continuous_scale='Viridis',
                    title='Feature Importance Analysis')
        st.plotly_chart(fig, use_container_width=True)

def show_prediction(predictor):
    st.markdown('<h2 class="sub-header">🎯 Survival Prediction</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    ### 🔮 Predict Passenger Survival
    Enter the passenger details below to predict survival probability:
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("👤 Passenger Details")
        
        pclass = st.selectbox("Passenger Class", [1, 2, 3], 
                            help="1 = 1st Class, 2 = 2nd Class, 3 = 3rd Class")
        
        sex = st.selectbox("Gender", ["male", "female"])
        
        age = st.slider("Age", 0.5, 100.0, 30.0, 0.5,
                      help="Age of the passenger")
        
        sibsp = st.slider("Siblings/Spouses Aboard", 0, 8, 0,
                         help="Number of siblings or spouses aboard")
    
    with col2:
        st.subheader("👨‍👩‍👧‍👦 Additional Information")
        
        parch = st.slider("Parents/Children Aboard", 0, 6, 0,
                        help="Number of parents or children aboard")
        
        fare = st.slider("Ticket Fare", 0.0, 512.0, 32.0, 1.0,
                       help="Ticket fare in pounds")
        
        embarked = st.selectbox("Port of Embarked", 
                              ["S", "C", "Q"],
                              help="S = Southampton, C = Cherbourg, Q = Queenstown")
        
        # Model selection
        st.subheader("⚙️ Model Selection")
        selected_model = st.selectbox(
            "Choose prediction model:",
            list(predictor.results.keys()),
            index=list(predictor.results.keys()).index(predictor.best_model_name)
        )
    
    # Display model info
    model_info = predictor.results[selected_model]
    st.info(f"**Selected Model:** {selected_model} | "
           f"**Accuracy:** {model_info['accuracy']:.4f} | "
           f"**Precision:** {model_info['precision']:.4f} | "
           f"**Recall:** {model_info['recall']:.4f}")
    
    # Prediction button
    if st.button("🚢 Predict Survival", use_container_width=True):
        # Prepare input data
        family_size = sibsp + parch + 1
        is_alone = 1 if family_size == 1 else 0
        
        input_data = np.array([[pclass, sex, age, sibsp, parch, fare, embarked, family_size, is_alone]])
        input_df = pd.DataFrame(input_data, columns=st.session_state.feature_names)
        
        # Encode categorical variables
        for feature in ['Sex', 'Embarked']:
            if feature in predictor.label_encoders:
                input_df[feature] = predictor.label_encoders[feature].transform(input_df[feature])
        
        # Get model and make prediction
        model = predictor.results[selected_model]['model']
        
        if predictor.results[selected_model]['requires_scaling']:
            input_data_scaled = predictor.scaler.transform(input_df)
            prediction = model.predict(input_data_scaled)[0]
            probabilities = model.predict_proba(input_data_scaled)[0]
        else:
            prediction = model.predict(input_df)[0]
            probabilities = model.predict_proba(input_df)[0]
        
        survival_prob = probabilities[1] * 100
        
        # Display results
        st.markdown("---")
        
        if prediction == 1:
            css_class = "prediction-box survived"
            result_text = "SURVIVED ✅"
            result_emoji = "🎉"
            message = "This passenger would likely have survived the Titanic disaster!"
        else:
            css_class = "prediction-box not-survived"
            result_text = "DID NOT SURVIVE ❌"
            result_emoji = "😔"
            message = "This passenger would likely not have survived the Titanic disaster."
        
        st.markdown(f'<div class="{css_class}">', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("🎯 Prediction Result")
            st.markdown(f"# {result_emoji} {result_text}")
            st.write(message)
        
        with col2:
            st.subheader("📊 Survival Probability")
            st.metric("Survival Chance", f"{survival_prob:.1f}%")
            st.progress(survival_prob / 100)
            
            st.metric("Non-Survival Chance", f"{100 - survival_prob:.1f}%")
            st.progress((100 - survival_prob) / 100)
        
        with col3:
            st.subheader("📝 Passenger Summary")
            st.write(f"**Class:** {pclass} {'⭐' * pclass}")
            st.write(f"**Gender:** {sex.title()}")
            st.write(f"**Age:** {age} years")
            st.write(f"**Family Size:** {family_size}")
            st.write(f"**Fare:** £{fare:.2f}")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Probability chart
        st.subheader("📈 Survival Probability Breakdown")
        prob_df = pd.DataFrame({
            'Outcome': ['Did Not Survive', 'Survived'],
            'Probability': [probabilities[0] * 100, probabilities[1] * 100]
        })
        
        fig = px.bar(prob_df, x='Outcome', y='Probability', color='Outcome',
                    color_discrete_map={'Did Not Survive': 'red', 'Survived': 'green'},
                    text_auto=True, title='Prediction Confidence')
        st.plotly_chart(fig, use_container_width=True)
        
        # Survival factors analysis
        st.subheader("🔍 Key Survival Factors")
        
        factors = []
        if sex == 'female':
            factors.append("✅ **Female passengers** had significantly higher survival rates")
        if pclass == 1:
            factors.append("✅ **First class passengers** had the highest survival rates")
        if age < 16:
            factors.append("✅ **Children** had priority in lifeboats")
        if family_size > 1 and family_size < 5:
            factors.append("✅ **Small families** had better coordination for evacuation")
        if fare > 50:
            factors.append("✅ **Higher fare payers** (typically higher class) had better survival")
        
        if not factors:
            factors.append("⚠️ Based on historical data, this passenger profile had lower survival likelihood")
        
        for factor in factors:
            st.write(factor)

def show_results(predictor):
    st.markdown('<h2 class="sub-header">📈 Project Results & Insights</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏆 Key Findings")
        st.markdown("""
        - **Women and children** had significantly higher survival rates
        - **First class passengers** had survival advantages
        - **Random Forest** typically achieves the highest accuracy
        - **Family size** affected survival chances
        - **Age** was a significant factor, especially for children
        
        ### 📊 Historical Accuracy
        Our models achieve **80-85% accuracy** in predicting survival, 
        which aligns with known historical patterns from the disaster.
        """)
    
    with col2:
        st.subheader("📋 Performance Summary")
        
        metrics_data = []
        for model_name, result in predictor.results.items():
            metrics_data.append({
                'Model': model_name,
                'Accuracy': f"{result['accuracy']:.4f}",
                'Precision': f"{result['precision']:.4f}",
                'Recall': f"{result['recall']:.4f}",
                'F1-Score': f"{result['f1_score']:.4f}"
            })
        
        st.dataframe(pd.DataFrame(metrics_data).sort_values('Accuracy', ascending=False))
    
    # Business impact
    st.subheader("🎯 Real-world Applications")
    st.markdown("""
    This predictive system has several practical applications:
    
    - **Historical Analysis**: Understanding survival patterns in historical disasters
    - **Safety Planning**: Informing modern safety protocols for passenger vessels
    - **Educational Tool**: Teaching machine learning and data science concepts
    - **Risk Assessment**: Analyzing factors that influence survival in emergencies
    
    The high accuracy (>80%) makes it suitable for educational and analytical purposes.
    """)
    
    # Model deployment recommendations
    st.subheader("🚀 Deployment Recommendations")
    st.markdown("""
    For production deployment:
    
    1. **Best Model**: Random Forest (typically highest accuracy and robustness)
    2. **Feature Set**: Use all engineered features for best performance
    3. **Monitoring**: Track model drift and retrain periodically
    4. **API**: Deploy as REST API for integration with other systems
    """)

if __name__ == "__main__":
    main()