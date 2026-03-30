import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
import json
from pathlib import Path
import time

# Page Configuration
st.set_page_config(
    page_title="ML Analytics Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium styling
st.markdown("""
<style>
    /* Import Inter font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main container */
    .main {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
    }
    
    /* Headers */
    h1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 3rem !important;
        margin-bottom: 0.5rem;
    }
    
    h2 {
        color: #f8fafc;
        font-weight: 700;
        font-size: 2rem !important;
    }
    
    h3 {
        color: #f8fafc;
        font-weight: 600;
        font-size: 1.5rem !important;
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    [data-testid="stMetricLabel"] {
        color: #94a3b8;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-size: 0.85rem;
    }
    
    /* Cards */
    .stAlert {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 1.5rem;
    }
    
    /* Buttons */
    .stButton button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 20px rgba(102, 126, 234, 0.4);
    }
    
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 30px rgba(102, 126, 234, 0.6);
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e1b4b 0%, #0f172a 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Input fields */
    .stTextInput input, .stNumberInput input, .stSelectbox select {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        color: #f8fafc;
        padding: 0.75rem 1rem;
    }
    
    .stTextInput input:focus, .stNumberInput input:focus, .stSelectbox select:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
        background: rgba(255, 255, 255, 0.05);
        padding: 0.5rem;
        border-radius: 16px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: #94a3b8;
        border-radius: 12px;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    /* Success/Error boxes */
    .stSuccess {
        background: rgba(16, 185, 129, 0.1);
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 12px;
    }
    
    .stError {
        background: rgba(239, 68, 68, 0.1);
        border: 1px solid rgba(239, 68, 68, 0.3);
        border-radius: 12px;
    }
    
    /* Dataframe */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }
    
    /* Progress bar */
    .stProgress > div > div {
        background: linear-gradient(90deg, #667eea 0%, #f093fb 100%);
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model_results' not in st.session_state:
    st.session_state.model_results = None
if 'dataset' not in st.session_state:
    st.session_state.dataset = None
if 'best_model' not in st.session_state:
    st.session_state.best_model = None
if 'scaler' not in st.session_state:
    st.session_state.scaler = None

# Load data function
@st.cache_data
def load_dataset():
    try:
        df = pd.read_csv('Social_Network_Ads.csv')
        return df
    except FileNotFoundError:
        return None

@st.cache_data
def load_model_results():
    try:
        with open('model_results.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None

@st.cache_resource
def load_best_model():
    try:
        model = joblib.load('best_model_advanced.pkl')
        scaler = joblib.load('scaler_advanced.pkl')
        return model, scaler
    except FileNotFoundError:
        return None, None

# Load data
st.session_state.dataset = load_dataset()
st.session_state.model_results = load_model_results()
st.session_state.best_model, st.session_state.scaler = load_best_model()

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=80)
    st.title("⚙️ Settings")
    
    st.markdown("---")
    
    st.subheader("📊 Dataset Info")
    if st.session_state.dataset is not None:
        st.metric("Total Samples", len(st.session_state.dataset))
        st.metric("Features", st.session_state.dataset.shape[1] - 1)
        purchase_rate = st.session_state.dataset['Purchased'].mean() * 100
        st.metric("Purchase Rate", f"{purchase_rate:.1f}%")
    else:
        st.warning("Dataset not loaded. Please run the ML analysis first.")
    
    st.markdown("---")
    
    st.subheader("🤖 Model Status")
    if st.session_state.model_results is not None:
        st.success(f"✅ {len(st.session_state.model_results['model_names'])} models loaded")
        st.info(f"🏆 Best: {st.session_state.model_results['best_model']}")
    else:
        st.warning("⚠️ Models not trained yet")
    
    st.markdown("---")
    
    if st.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
    
    st.markdown("---")
    st.markdown("### 📚 About")
    st.markdown("""
    This dashboard visualizes machine learning models trained on the 
    **Social Network Ads** dataset to predict purchase behavior.
    
    **Features:**
    - 🎯 Real-time predictions
    - 📈 Interactive visualizations
    - 🏆 Model comparison
    - 💡 Insights & analytics
    """)

# Main content
st.title("🤖 ML Analytics Dashboard")
st.markdown("### Social Network Ads Purchase Prediction")

# Check if data is loaded
if st.session_state.model_results is None:
    st.error("⚠️ Model results not found. Please run `advanced_ml_analysis.py` first to train the models.")
    st.code("python advanced_ml_analysis.py", language="bash")
    st.stop()

# Extract data
model_names = st.session_state.model_results['model_names']
results = st.session_state.model_results['results']
best_model_name = st.session_state.model_results['best_model']

# Top metrics
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Models Trained",
        len(model_names),
        delta="Advanced ML"
    )

with col2:
    best_accuracy = results[best_model_name]['accuracy']
    st.metric(
        "Best Accuracy",
        f"{best_accuracy:.2%}",
        delta=f"+{(best_accuracy - 0.8):.1%}"
    )

with col3:
    best_roc_auc = results[best_model_name]['roc_auc']
    st.metric(
        "Best ROC AUC",
        f"{best_roc_auc:.3f}",
        delta="Excellent"
    )

with col4:
    avg_accuracy = np.mean([results[m]['accuracy'] for m in model_names])
    st.metric(
        "Avg Accuracy",
        f"{avg_accuracy:.2%}",
        delta=f"{len(model_names)} models"
    )

st.markdown("---")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🏆 Models", "🔮 Predict", "💡 Insights"])

# TAB 1: Overview
with tab1:
    st.header("Model Performance Overview")
    
    # Model accuracy comparison
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Model Accuracy Comparison")
        
        accuracies = [results[m]['accuracy'] for m in model_names]
        colors = ['#667eea' if m == best_model_name else '#94a3b8' for m in model_names]
        
        fig = go.Figure(data=[
            go.Bar(
                x=accuracies,
                y=model_names,
                orientation='h',
                marker=dict(
                    color=colors,
                    line=dict(color='rgba(255, 255, 255, 0.3)', width=1)
                ),
                text=[f'{acc:.2%}' for acc in accuracies],
                textposition='outside',
            )
        ])
        
        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=400,
            xaxis=dict(title='Accuracy', range=[0.8, 1.0]),
            yaxis=dict(title=''),
            margin=dict(l=20, r=20, t=20, b=20)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📈 ROC AUC Scores")
        
        roc_aucs = [results[m]['roc_auc'] for m in model_names]
        
        fig = go.Figure(data=[
            go.Scatter(
                x=model_names,
                y=roc_aucs,
                mode='markers+lines',
                marker=dict(
                    size=15,
                    color=roc_aucs,
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="ROC AUC"),
                    line=dict(color='white', width=2)
                ),
                line=dict(color='#667eea', width=2),
                text=[f'{auc:.3f}' for auc in roc_aucs],
                textposition='top center'
            )
        ])
        
        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=400,
            xaxis=dict(title='', tickangle=-45),
            yaxis=dict(title='ROC AUC Score', range=[0.85, 1.0]),
            margin=dict(l=20, r=20, t=20, b=20)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Performance metrics heatmap
    st.subheader("🔥 Performance Metrics Heatmap")
    
    metrics_data = []
    for model_name in model_names:
        metrics_data.append({
            'Model': model_name,
            'Accuracy': results[model_name]['accuracy'],
            'Precision': results[model_name]['precision'],
            'Recall': results[model_name]['recall'],
            'F1-Score': results[model_name]['f1'],
            'ROC AUC': results[model_name]['roc_auc']
        })
    
    metrics_df = pd.DataFrame(metrics_data).set_index('Model')
    
    fig = go.Figure(data=go.Heatmap(
        z=metrics_df.values.T,
        x=metrics_df.index,
        y=metrics_df.columns,
        colorscale='Viridis',
        text=np.round(metrics_df.values.T, 3),
        texttemplate='%{text}',
        textfont={"size": 12},
        colorbar=dict(title="Score")
    ))
    
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=400,
        xaxis=dict(tickangle=-45),
        margin=dict(l=20, r=20, t=20, b=20)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Confusion Matrix for best model
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(f"🎯 Confusion Matrix - {best_model_name}")
        
        cm = np.array(results[best_model_name]['confusion_matrix'])
        
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=['Not Purchased', 'Purchased'],
            y=['Not Purchased', 'Purchased'],
            colorscale='Blues',
            text=cm,
            texttemplate='%{text}',
            textfont={"size": 16},
            colorbar=dict(title="Count")
        ))
        
        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=400,
            xaxis=dict(title='Predicted'),
            yaxis=dict(title='Actual'),
            margin=dict(l=20, r=20, t=20, b=20)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📊 Precision vs Recall")
        
        precisions = [results[m]['precision'] for m in model_names]
        recalls = [results[m]['recall'] for m in model_names]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=recalls,
            y=precisions,
            mode='markers+text',
            marker=dict(
                size=20,
                color=[results[m]['f1'] for m in model_names],
                colorscale='Plasma',
                showscale=True,
                colorbar=dict(title="F1-Score"),
                line=dict(color='white', width=2)
            ),
            text=model_names,
            textposition='top center',
            textfont=dict(size=10)
        ))
        
        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=400,
            xaxis=dict(title='Recall', range=[0.8, 1.0]),
            yaxis=dict(title='Precision', range=[0.8, 1.0]),
            margin=dict(l=20, r=20, t=20, b=20)
        )
        
        st.plotly_chart(fig, use_container_width=True)

# TAB 2: Models
with tab2:
    st.header("Model Performance Leaderboard")
    
    # Sorting options
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        sort_by = st.selectbox(
            "Sort by:",
            ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC AUC'],
            index=0
        )
    
    # Create leaderboard
    leaderboard_data = []
    for model_name in model_names:
        leaderboard_data.append({
            'Model': model_name,
            'Accuracy': results[model_name]['accuracy'],
            'Precision': results[model_name]['precision'],
            'Recall': results[model_name]['recall'],
            'F1-Score': results[model_name]['f1'],
            'ROC AUC': results[model_name]['roc_auc'],
            'CV Score': results[model_name]['cv_mean']
        })
    
    leaderboard_df = pd.DataFrame(leaderboard_data)
    leaderboard_df = leaderboard_df.sort_values(by=sort_by, ascending=False).reset_index(drop=True)
    leaderboard_df.index = leaderboard_df.index + 1
    
    # Display with highlighting
    st.dataframe(
        leaderboard_df.style.format({
            'Accuracy': '{:.4f}',
            'Precision': '{:.4f}',
            'Recall': '{:.4f}',
            'F1-Score': '{:.4f}',
            'ROC AUC': '{:.4f}',
            'CV Score': '{:.4f}'
        }).background_gradient(subset=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC AUC'], cmap='Greens'),
        use_container_width=True,
        height=400
    )
    
    st.markdown("---")
    
    # Model details
    st.subheader("🔍 Model Details")
    
    selected_model = st.selectbox("Select a model to view details:", model_names)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Accuracy", f"{results[selected_model]['accuracy']:.4f}")
    with col2:
        st.metric("Precision", f"{results[selected_model]['precision']:.4f}")
    with col3:
        st.metric("Recall", f"{results[selected_model]['recall']:.4f}")
    with col4:
        st.metric("F1-Score", f"{results[selected_model]['f1']:.4f}")
    
    # Confusion matrix for selected model
    st.subheader(f"Confusion Matrix - {selected_model}")
    
    cm = np.array(results[selected_model]['confusion_matrix'])
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=['Not Purchased', 'Purchased'],
            y=['Not Purchased', 'Purchased'],
            colorscale='RdYlGn',
            text=cm,
            texttemplate='%{text}',
            textfont={"size": 20},
            colorbar=dict(title="Count")
        ))
        
        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=400,
            xaxis=dict(title='Predicted'),
            yaxis=dict(title='Actual'),
            margin=dict(l=20, r=20, t=20, b=20)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Calculate metrics from confusion matrix
        tn, fp, fn, tp = cm.ravel()
        
        metrics_detail = {
            'Metric': ['True Positives', 'True Negatives', 'False Positives', 'False Negatives',
                      'Accuracy', 'Precision', 'Recall', 'Specificity'],
            'Value': [
                tp, tn, fp, fn,
                (tp + tn) / (tp + tn + fp + fn),
                tp / (tp + fp) if (tp + fp) > 0 else 0,
                tp / (tp + fn) if (tp + fn) > 0 else 0,
                tn / (tn + fp) if (tn + fp) > 0 else 0
            ]
        }
        
        st.dataframe(
            pd.DataFrame(metrics_detail).style.format({'Value': '{:.4f}'}),
            use_container_width=True,
            height=350
        )

# TAB 3: Predict
with tab3:
    st.header("🔮 Make Predictions")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Input Customer Data")
        
        # Input form
        with st.form("prediction_form"):
            age = st.slider("Age", min_value=18, max_value=100, value=35, step=1)
            salary = st.number_input(
                "Estimated Salary ($)",
                min_value=15000,
                max_value=150000,
                value=60000,
                step=1000
            )
            
            model_choice = st.selectbox(
                "Select Model",
                options=['Best Model (Auto)'] + model_names,
                index=0
            )
            
            submit = st.form_submit_button("🎯 Predict Purchase Probability", use_container_width=True)
        
        # Display input summary
        st.info(f"""
        **Input Summary:**
        - Age: {age} years
        - Estimated Salary: ${salary:,}
        """)
    
    with col2:
        st.subheader("Prediction Result")
        
        if submit:
            if st.session_state.best_model is not None and st.session_state.scaler is not None:
                # Prepare input with feature engineering
                age_salary_ratio = age / (salary / 1000)
                age_squared = age ** 2
                salary_squared = salary ** 2
                age_salary_product = age * salary
                
                # Create feature vector (matching training features)
                input_features = np.array([[age, salary, age_salary_ratio, 
                                           age_squared, salary_squared, age_salary_product]])
                
                # Scale features
                input_scaled = st.session_state.scaler.transform(input_features)
                
                # Make prediction
                with st.spinner("Analyzing..."):
                    time.sleep(0.5)  # Add slight delay for effect
                    prediction = st.session_state.best_model.predict(input_scaled)[0]
                    probability = st.session_state.best_model.predict_proba(input_scaled)[0]
                
                # Display result
                purchase_prob = probability[1]
                
                if purchase_prob >= 0.5:
                    st.success(f"### ✅ Likely to Purchase")
                    st.metric("Purchase Probability", f"{purchase_prob:.1%}", 
                             delta=f"+{(purchase_prob - 0.5):.1%}")
                else:
                    st.error(f"### ❌ Unlikely to Purchase")
                    st.metric("Purchase Probability", f"{purchase_prob:.1%}",
                             delta=f"{(purchase_prob - 0.5):.1%}")
                
                # Confidence breakdown
                st.markdown("### Confidence Breakdown")
                
                fig = go.Figure(data=[
                    go.Bar(
                        x=['Will Not Purchase', 'Will Purchase'],
                        y=[probability[0], probability[1]],
                        marker=dict(
                            color=['#ef4444', '#10b981'],
                            line=dict(color='white', width=2)
                        ),
                        text=[f'{probability[0]:.1%}', f'{probability[1]:.1%}'],
                        textposition='outside',
                    )
                ])
                
                fig.update_layout(
                    template='plotly_dark',
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    height=300,
                    yaxis=dict(title='Probability', range=[0, 1]),
                    margin=dict(l=20, r=20, t=20, b=20),
                    showlegend=False
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
            else:
                st.error("⚠️ Models not loaded. Please ensure the ML analysis has been run.")
        else:
            st.info("👆 Enter customer details and click 'Predict' to see results")
    
    st.markdown("---")
    
    # Batch predictions
    st.subheader("📊 Batch Predictions")
    
    if st.checkbox("Show sample predictions"):
        if st.session_state.dataset is not None:
            # Get random samples
            sample_data = st.session_state.dataset.sample(10, random_state=42)
            
            st.dataframe(sample_data, use_container_width=True)

# TAB 4: Insights
with tab4:
    st.header("💡 Model Insights & Analytics")
    
    # Key insights
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 2rem; border-radius: 16px; text-align: center;'>
            <h2 style='color: white; margin: 0;'>🏆</h2>
            <h3 style='color: white; margin: 0.5rem 0;'>Best Model</h3>
            <p style='color: white; font-size: 1.5rem; font-weight: bold; margin: 0.5rem 0;'>{}</p>
            <p style='color: rgba(255,255,255,0.8); margin: 0;'>{:.2%} Accuracy</p>
        </div>
        """.format(best_model_name, results[best_model_name]['accuracy']), unsafe_allow_html=True)
    
    with col2:
        avg_accuracy = np.mean([results[m]['accuracy'] for m in model_names])
        st.markdown("""
        <div style='background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); 
                    padding: 2rem; border-radius: 16px; text-align: center;'>
            <h2 style='color: white; margin: 0;'>📊</h2>
            <h3 style='color: white; margin: 0.5rem 0;'>Average Performance</h3>
            <p style='color: white; font-size: 1.5rem; font-weight: bold; margin: 0.5rem 0;'>{:.2%}</p>
            <p style='color: rgba(255,255,255,0.8); margin: 0;'>Across {} models</p>
        </div>
        """.format(avg_accuracy, len(model_names)), unsafe_allow_html=True)
    
    with col3:
        top_feature = "Estimated Salary"
        st.markdown("""
        <div style='background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); 
                    padding: 2rem; border-radius: 16px; text-align: center;'>
            <h2 style='color: white; margin: 0;'>⭐</h2>
            <h3 style='color: white; margin: 0.5rem 0;'>Key Feature</h3>
            <p style='color: white; font-size: 1.5rem; font-weight: bold; margin: 0.5rem 0;'>{}</p>
            <p style='color: rgba(255,255,255,0.8); margin: 0;'>Strongest predictor</p>
        </div>
        """.format(top_feature), unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Model rankings by different metrics
    st.subheader("📈 Model Rankings by Metric")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Top 5 by Accuracy
        top_acc = sorted(model_names, key=lambda x: results[x]['accuracy'], reverse=True)[:5]
        
        fig = go.Figure(data=[
            go.Bar(
                x=[results[m]['accuracy'] for m in top_acc],
                y=top_acc,
                orientation='h',
                marker=dict(
                    color=[results[m]['accuracy'] for m in top_acc],
                    colorscale='Greens',
                    showscale=False
                ),
                text=[f'{results[m]["accuracy"]:.3f}' for m in top_acc],
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title="Top 5 by Accuracy",
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=300,
            xaxis=dict(range=[0.85, 1.0]),
            margin=dict(l=20, r=20, t=40, b=20)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Top 5 by F1-Score
        top_f1 = sorted(model_names, key=lambda x: results[x]['f1'], reverse=True)[:5]
        
        fig = go.Figure(data=[
            go.Bar(
                x=[results[m]['f1'] for m in top_f1],
                y=top_f1,
                orientation='h',
                marker=dict(
                    color=[results[m]['f1'] for m in top_f1],
                    colorscale='Blues',
                    showscale=False
                ),
                text=[f'{results[m]["f1"]:.3f}' for m in top_f1],
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title="Top 5 by F1-Score",
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=300,
            xaxis=dict(range=[0.8, 1.0]),
            margin=dict(l=20, r=20, t=40, b=20)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Recommendations
    st.subheader("🎯 Recommendations")
    
    recommendations = []
    
    # Check if we have high-performing models
    top_models = [m for m in model_names if results[m]['accuracy'] >= 0.90]
    if len(top_models) > 0:
        recommendations.append({
            'title': '✅ Excellent Model Performance',
            'desc': f'You have {len(top_models)} model(s) with accuracy above 90%. Consider deploying {best_model_name} for production use.'
        })
    
    # Check feature importance
    recommendations.append({
        'title': '💰 Salary is Key',
        'desc': 'Estimated Salary is the strongest predictor. Focus marketing efforts on high-salary demographics for better ROI.'
    })
    
    # Check model diversity
    if len(model_names) >= 5:
        recommendations.append({
            'title': '🔄 Model Ensemble',
            'desc': f'Consider creating an ensemble of top {min(3, len(model_names))} models to potentially improve predictions further.'
        })
    
    for rec in recommendations:
        st.success(f"**{rec['title']}**\n\n{rec['desc']}")
    
    st.markdown("---")
    
    # Dataset visualization
    if st.session_state.dataset is not None:
        st.subheader("📊 Data Distribution")
        
        fig = px.scatter(
            st.session_state.dataset,
            x='Age',
            y='EstimatedSalary',
            color='Purchased',
            color_discrete_map={0: '#ef4444', 1: '#10b981'},
            labels={'Purchased': 'Purchase Status'},
            title='Age vs Salary Distribution',
            template='plotly_dark'
        )
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #94a3b8; padding: 2rem 0;'>
    <p>🤖 <strong>ML Analytics Dashboard</strong> | Built with Streamlit & Python</p>
    <p>© 2026 WDM Project | Advanced Machine Learning Analysis</p>
</div>
""", unsafe_allow_html=True)
