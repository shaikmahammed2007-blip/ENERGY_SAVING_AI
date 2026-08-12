import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Energy Saver AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    /* Global Styles */
    * {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    /* Main Container */
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Header Styling */
    .header-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2.5rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.2);
    }
    
    .header-container h1 {
        font-size: 2.8rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -1px;
    }
    
    .header-container p {
        font-size: 1.1rem;
        margin: 0.5rem 0 0 0;
        opacity: 0.95;
        font-weight: 300;
    }
    
    /* Metrics Container */
    .metric-container {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1.5rem;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: white;
        padding: 1.8rem;
        border-radius: 10px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.08);
        border-left: 4px solid #667eea;
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.12);
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #666;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.5rem;
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #667eea;
    }
    
    /* Section Headers */
    .section-header {
        font-size: 1.5rem;
        font-weight: 700;
        color: #333;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.8rem;
        border-bottom: 3px solid #667eea;
        display: inline-block;
    }
    
    /* Cards */
    .card {
        background: white;
        padding: 2rem;
        border-radius: 10px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.08);
        margin-bottom: 1.5rem;
    }
    
    /* Dividers */
    .divider {
        margin: 2rem 0;
        border: 0;
        height: 1px;
        background: linear-gradient(to right, transparent, #ddd, transparent);
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] button {
        font-weight: 600;
        font-size: 1rem;
    }
    
    /* Info/Warning Boxes */
    .stInfo, .stWarning, .stSuccess {
        border-radius: 10px;
        border-left: 4px solid;
        padding: 1.2rem;
    }
    
    .stInfo {
        background-color: #e3f2fd;
        border-left-color: #667eea;
    }
    
    .stWarning {
        background-color: #fff3e0;
        border-left-color: #ff9800;
    }
    
    .stSuccess {
        background-color: #e8f5e9;
        border-left-color: #4caf50;
    }
    
    /* Buttons */
    .stButton > button {
        font-weight: 600;
        border-radius: 8px;
        padding: 0.6rem 1.5rem;
        border: none;
        transition: all 0.3s ease;
        text-transform: uppercase;
        font-size: 0.9rem;
        letter-spacing: 0.5px;
    }
    
    .stButton > button:primary {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Input Fields */
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input,
    .stSlider > div > div > input {
        border-radius: 8px;
        border: 1px solid #ddd;
    }
    
    .stSelectbox > div > div > select {
        border-radius: 8px;
        border: 1px solid #ddd;
    }
    
    /* Charts */
    .plotly-graph-div {
        border-radius: 10px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.08);
    }
    
    /* Suggestion Items */
    .suggestion-item {
        background: white;
        padding: 1.2rem;
        margin-bottom: 1rem;
        border-radius: 8px;
        border-left: 4px solid #667eea;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem;
        color: #999;
        font-size: 0.9rem;
        border-top: 1px solid #eee;
        margin-top: 3rem;
    }
    
    @media (max-width: 768px) {
        .metric-container {
            grid-template-columns: repeat(2, 1fr);
        }
    }
    
    @media (max-width: 480px) {
        .metric-container {
            grid-template-columns: 1fr;
        }
    }
</style>
""", unsafe_allow_html=True)

DATA = Path("electricity_clean.csv")
MODEL = Path("energy_model.joblib")

@st.cache_data
def load_data():
    return pd.read_csv(DATA, parse_dates=["timestamp"])

@st.cache_resource
def load_model():
    return joblib.load(MODEL)

df = load_data()
model = load_model()

# Professional Header
st.markdown("""
<div class="header-container">
    <h1>⚡ Energy Saver AI</h1>
    <p>Intelligent Electricity Consumption Prediction & Energy-Saving Recommendations</p>
</div>
""", unsafe_allow_html=True)

# Calculate KPIs
total = df["energy_kwh"].sum()
avg = df["energy_kwh"].mean()
peak_energy = df.loc[df["is_peak_hour"] == 1, "energy_kwh"].mean()
estimated_bill = total * 8  # illustrative tariff assumption

# Professional KPI Display
st.markdown('<div class="metric-container">', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">📊 Total Consumption</div>
        <div class="metric-value">{total:.1f}</div>
        <div style="font-size: 0.9rem; color: #999; margin-top: 0.3rem;">kWh</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">📈 Average Reading</div>
        <div class="metric-value">{avg:.2f}</div>
        <div style="font-size: 0.9rem; color: #999; margin-top: 0.3rem;">kWh</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">🔥 Peak Hour Average</div>
        <div class="metric-value">{peak_energy:.2f}</div>
        <div style="font-size: 0.9rem; color: #999; margin-top: 0.3rem;">kWh</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">💳 Estimated Cost</div>
        <div class="metric-value">₹{estimated_bill:,.0f}</div>
        <div style="font-size: 0.9rem; color: #999; margin-top: 0.3rem;">Monthly</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)
st.markdown('<hr class="divider">', unsafe_allow_html=True)

# Analytics Section
st.markdown('<h2 class="section-header">📊 Analytics Dashboard</h2>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📈 Consumption Trend", divider="blue")
    daily = df.groupby(df["timestamp"].dt.date)["energy_kwh"].sum()
    st.line_chart(daily, height=350)
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🏠 Appliance Breakdown", divider="blue")
    appliance = df.groupby("appliance")["energy_kwh"].sum().sort_values(ascending=False)
    st.bar_chart(appliance, height=350)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# AI Recommendations Section
st.markdown('<h2 class="section-header">🤖 AI Energy-Saving Recommendations</h2>', unsafe_allow_html=True)

suggestions = []
top_appliance = appliance.index[0]
top_share = appliance.iloc[0] / appliance.sum() * 100

if top_share >= 25:
    suggestions.append({
        "icon": "📌",
        "title": f"Reduce {top_appliance} Usage",
        "message": f"**{top_appliance}** accounts for {top_share:.1f}% of your total consumption. Reduce unnecessary operating time and optimize energy-efficient settings."
    })

peak_share = df.loc[df["is_peak_hour"] == 1, "energy_kwh"].sum() / total * 100
if peak_share > 20:
    suggestions.append({
        "icon": "⏰",
        "title": "Shift Peak-Hour Usage",
        "message": f"**{peak_share:.1f}%** of consumption occurs during 6 PM–10 PM (peak hours). Consider shifting flexible appliance usage to off-peak hours for cost savings."
    })

if df["power_factor"].mean() < 0.85:
    suggestions.append({
        "icon": "⚙️",
        "title": "Check Power Factor",
        "message": "Average power factor is relatively low. Inspect large inductive loads and consider a professional electrical assessment for optimization."
    })
else:
    suggestions.append({
        "icon": "✅",
        "title": "Good Power Factor",
        "message": "Power factor is healthy in your dataset. Continue maintaining efficient appliances for optimal performance."
    })

if df["temperature_c"].mean() > 29 and "AC" in df["appliance"].values:
    suggestions.append({
        "icon": "❄️",
        "title": "Optimize AC Usage",
        "message": "Higher temperatures correlate with increased AC consumption. Use moderate temperature settings, timers, and regularly clean filters."
    })

suggestions.append({
    "icon": "💡",
    "title": "General Energy-Saving Tips",
    "message": "Switch off lights, fans, chargers, and other appliances when not in use. Simple habits lead to significant energy and cost savings."
})

# Display suggestions in a professional format
for i, suggestion in enumerate(suggestions):
    st.markdown(f"""
    <div class="suggestion-item">
        <strong style="font-size: 1.1rem; color: #667eea;">{suggestion['icon']} {suggestion['title']}</strong>
        <p style="margin-top: 0.8rem; color: #555; line-height: 1.6;">{suggestion['message']}</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# Prediction Section
st.markdown('<h2 class="section-header">🔮 Energy Consumption Predictor</h2>', unsafe_allow_html=True)
st.markdown('<div class="card">', unsafe_allow_html=True)

st.markdown("**Configure Parameters Below to Get Your Personalized Prediction:**", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
with col1:
    appliance_name = st.selectbox(
        "Select Appliance",
        sorted(df["appliance"].unique()),
        key="appliance_select"
    )
with col2:
    usage_hours = st.slider(
        "Usage Hours",
        0.5, 8.0, 2.0, 0.5,
        key="usage_slider"
    )
with col3:
    temperature = st.slider(
        "Temperature (°C)",
        15.0, 42.0, 28.0, 0.5,
        key="temp_slider"
    )

st.markdown("---")

col1, col2, col3, col4 = st.columns(4)
with col1:
    hour = st.slider(
        "Hour of Day (0-23)",
        0, 23, 19,
        key="hour_slider"
    )
with col2:
    voltage = st.number_input(
        "Voltage (V)",
        180.0, 260.0, 230.0,
        key="voltage_input"
    )
with col3:
    current = st.number_input(
        "Current (A)",
        0.1, 20.0, 4.0,
        key="current_input"
    )
with col4:
    pf = st.slider(
        "Power Factor",
        0.55, 1.0, 0.88, 0.01,
        key="pf_slider"
    )

input_data = pd.DataFrame([{
    "appliance": appliance_name,
    "voltage_v": voltage,
    "current_a": current,
    "power_factor": pf,
    "temperature_c": temperature,
    "usage_hours": usage_hours,
    "hour": hour,
    "day_of_week": 2,
    "month": 8,
    "is_peak_hour": int(18 <= hour <= 22)
}])

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    if st.button("🔍 Predict Consumption", type="primary", use_container_width=True):
        prediction = float(model.predict(input_data)[0])
        
        st.markdown("---")
        
        # Result Display
        result_color = "#4caf50" if prediction < df["energy_kwh"].quantile(0.75) else "#ff9800"
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, {result_color}22 0%, {result_color}44 100%); 
                    padding: 2rem; border-radius: 10px; text-align: center; border-left: 4px solid {result_color};">
            <p style="color: #666; font-size: 0.9rem; margin: 0; text-transform: uppercase; letter-spacing: 1px;">Predicted Consumption</p>
            <p style="color: {result_color}; font-size: 2.5rem; font-weight: 700; margin: 0.5rem 0;">
                {prediction:.2f} kWh
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        if prediction > df["energy_kwh"].quantile(0.75):
            st.warning("⚠️ **High Consumption Alert** - This prediction is in the upper 25% range. Consider reducing usage time or enabling energy-efficient modes.")
        else:
            st.success("✅ **Normal Range** - Consumption is within the typical range of your dataset. Keep up the efficient energy practices!")

st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# Professional Footer
st.markdown("""
<div class="footer">
    <p><strong>Energy Saver AI</strong> • Intelligent Energy Management System</p>
    <p style="font-size: 0.8rem;">
        ⚠️ Disclaimer: Electricity tariff shown above is illustrative. Please apply your region's actual tariff for accurate cost calculations.
    </p>
</div>
""", unsafe_allow_html=True)