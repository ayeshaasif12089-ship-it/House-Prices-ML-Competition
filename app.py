import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown("""
<style>

.stApp {
    background: #f6f7fb;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Hero */
.hero {
    padding: 42px;
    border-radius: 28px;
    background: linear-gradient(135deg, #111827 0%, #1f2937 100%);
    color: white;
    margin-bottom: 28px;
}

.hero h1 {
    font-size: 46px;
    font-weight: 800;
    margin: 0;
}

.hero p {
    color: #d1d5db;
    font-size: 18px;
    margin-top: 10px;
}

/* Section */
.section-title {
    font-size: 25px;
    font-weight: 750;
    margin-top: 25px;
    margin-bottom: 15px;
}

/* Cards */
.card {
    background: white;
    padding: 24px;
    border-radius: 20px;
    border: 1px solid #e5e7eb;
    margin-bottom: 18px;
}

/* Result */
.result {
    background: white;
    border: 1px solid #e5e7eb;
    border-radius: 24px;
    padding: 35px;
    text-align: center;
    margin-top: 30px;
}

.result-label {
    font-size: 17px;
    color: #667085;
}

.result-price {
    font-size: 52px;
    font-weight: 850;
    margin-top: 8px;
}

/* Buttons */
div.stButton > button {
    width: 100%;
    height: 52px;
    border-radius: 13px;
    font-size: 16px;
    font-weight: 700;
}

/* Metrics */
.metric-card {
    background: white;
    border: 1px solid #e5e7eb;
    border-radius: 18px;
    padding: 22px;
    text-align: center;
}

.metric-value {
    font-size: 28px;
    font-weight: 800;
}

.metric-label {
    color: #667085;
    font-size: 14px;
    margin-top: 5px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD MODEL
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "house_price_xgb_pipeline.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# =========================================================
# HERO
# =========================================================
st.markdown("""
<div class="hero">
    <h1>🏠 House Price Predictor</h1>
    <p>
        Estimate the market value of a property using
        an XGBoost machine learning model.
    </p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# PROPERTY BASICS
# =========================================================
st.markdown(
    '<div class="section-title">🏡 Property Basics</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

with c1:
    overall_qual = st.slider(
        "Overall Quality",
        1, 10, 6,
        help="Overall material and finish quality."
    )

with c2:
    overall_cond = st.slider(
        "Overall Condition",
        1, 10, 5,
        help="Overall condition of the property."
    )

with c3:
    year_built = st.number_input(
        "Year Built",
        1870, 2026, 2000
    )

with c4:
    year_remod = st.number_input(
        "Year Remodeled",
        1870, 2026, 2005
    )

# =========================================================
# SIZE & ROOMS
# =========================================================
st.markdown(
    '<div class="section-title">📐 Size & Rooms</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

with c1:
    lot_area = st.number_input(
        "Lot Area (sq ft)",
        500, 200000, 8000, step=100
    )

with c2:
    gr_liv_area = st.number_input(
        "Living Area (sq ft)",
        300, 6000, 1500, step=50
    )

with c3:
    bedrooms = st.number_input(
        "Bedrooms",
        0, 10, 3
    )

with c4:
    full_bath = st.number_input(
        "Full Bathrooms",
        0, 5, 2
    )

c1, c2, c3, c4 = st.columns(4)

with c1:
    half_bath = st.number_input(
        "Half Bathrooms",
        0, 4, 1
    )

with c2:
    total_rooms = st.number_input(
        "Total Rooms",
        1, 20, 7
    )

with c3:
    kitchen = st.number_input(
        "Kitchens",
        0, 5, 1
    )

with c4:
    fireplaces = st.number_input(
        "Fireplaces",
        0, 5, 1
    )

# =========================================================
# BASEMENT & GARAGE
# =========================================================
st.markdown(
    '<div class="section-title">🚗 Basement & Garage</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

with c1:
    basement = st.number_input(
        "Basement Area (sq ft)",
        0, 5000, 800, step=50
    )

with c2:
    garage_cars = st.number_input(
        "Garage Capacity",
        0, 5, 2
    )

with c3:
    garage_area = st.number_input(
        "Garage Area (sq ft)",
        0, 2000, 400, step=25
    )

with c4:
    first_floor = st.number_input(
        "1st Floor Area (sq ft)",
        300, 5000, 1000, step=50
    )

# =========================================================
# LOCATION & QUALITY
# =========================================================
st.markdown(
    '<div class="section-title">📍 Location & Quality</div>',
    unsafe_allow_html=True
)

c1, c2, c3 = st.columns(3)

with c1:
    neighborhood = st.selectbox(
        "Neighborhood",
        [
            "NAmes",
            "CollgCr",
            "OldTown",
            "Edwards",
            "Somerst",
            "Gilbert",
            "NridgHt",
            "Sawyer",
            "NWAmes",
            "SawyerW"
        ]
    )

with c2:
    zoning = st.selectbox(
        "Zoning",
        ["RL", "RM", "FV", "RH", "C (all)"]
    )

with c3:
    house_style = st.selectbox(
        "House Style",
        ["1Story", "2Story", "1.5Fin", "SLvl", "SFoyer", "2.5Unf"]
    )

c1, c2, c3 = st.columns(3)

with c1:
    kitchen_quality = st.selectbox(
        "Kitchen Quality",
        ["Ex", "Gd", "TA", "Fa", "Po"]
    )

with c2:
    heating_quality = st.selectbox(
        "Heating Quality",
        ["Ex", "Gd", "TA", "Fa", "Po"]
    )

with c3:
    central_air = st.selectbox(
        "Central Air",
        ["Y", "N"]
    )

# =========================================================
# ADDITIONAL FEATURES
# =========================================================
st.markdown(
    '<div class="section-title">✨ Additional Features</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

with c1:
    wood_deck = st.number_input(
        "Wood Deck (sq ft)",
        0, 2000, 100, step=25
    )

with c2:
    open_porch = st.number_input(
        "Open Porch (sq ft)",
        0, 1500, 50, step=25
    )

with c3:
    pool_area = st.number_input(
        "Pool Area (sq ft)",
        0, 1000, 0, step=25
    )

with c4:
    misc_value = st.number_input(
        "Misc. Value ($)",
        0, 100000, 0, step=1000
    )

# =========================================================
# BUILD COMPLETE MODEL INPUT
# =========================================================
input_data = pd.DataFrame([{
    "Id": 1,
    "MSSubClass": 60,
    "MSZoning": zoning,
    "LotFrontage": 70,
    "LotArea": lot_area,
    "Street": "Pave",
    "Alley": None,
    "LotShape": "Reg",
    "LandContour": "Lvl",
    "Utilities": "AllPub",
    "LotConfig": "Inside",
    "LandSlope": "Gtl",
    "Neighborhood": neighborhood,
    "Condition1": "Norm",
    "Condition2": "Norm",
    "BldgType": "1Fam",
    "HouseStyle": house_style,
    "OverallQual": overall_qual,
    "OverallCond": overall_cond,
    "YearBuilt": year_built,
    "YearRemodAdd": year_remod,
    "RoofStyle": "Gable",
    "RoofMatl": "CompShg",
    "Exterior1st": "VinylSd",
    "Exterior2nd": "VinylSd",
    "MasVnrType": "None",
    "MasVnrArea": 0,
    "ExterQual": "TA",
    "ExterCond": "TA",
    "Foundation": "PConc",
    "BsmtQual": "TA",
    "BsmtCond": "TA",
    "BsmtExposure": "No",
    "BsmtFinType1": "Unf",
    "BsmtFinSF1": 0,
    "BsmtFinType2": "Unf",
    "BsmtFinSF2": 0,
    "BsmtUnfSF": basement,
    "TotalBsmtSF": basement,
    "Heating": "GasA",
    "HeatingQC": heating_quality,
    "CentralAir": central_air,
    "Electrical": "SBrkr",
    "1stFlrSF": first_floor,
    "2ndFlrSF": 500,
    "LowQualFinSF": 0,
    "GrLivArea": gr_liv_area,
    "BsmtFullBath": 0,
    "BsmtHalfBath": 0,
    "FullBath": full_bath,
    "HalfBath": half_bath,
    "BedroomAbvGr": bedrooms,
    "KitchenAbvGr": kitchen,
    "KitchenQual": kitchen_quality,
    "TotRmsAbvGrd": total_rooms,
    "Functional": "Typ",
    "Fireplaces": fireplaces,
    "FireplaceQu": "Gd",
    "GarageType": "Attchd",
    "GarageYrBlt": year_built,
    "GarageFinish": "RFn",
    "GarageCars": garage_cars,
    "GarageArea": garage_area,
    "GarageQual": "TA",
    "GarageCond": "TA",
    "PavedDrive": "Y",
    "WoodDeckSF": wood_deck,
    "OpenPorchSF": open_porch,
    "EnclosedPorch": 0,
    "3SsnPorch": 0,
    "ScreenPorch": 0,
    "PoolArea": pool_area,
    "PoolQC": None,
    "Fence": None,
    "MiscFeature": None,
    "MiscVal": misc_value,
    "MoSold": 6,
    "YrSold": 2020,
    "SaleType": "WD",
    "SaleCondition": "Normal"
}])

# =========================================================
# PREDICT
# =========================================================
st.markdown(
    '<div class="section-title">🔮 Prediction</div>',
    unsafe_allow_html=True
)

if st.button("✨ Predict House Price", type="primary"):

    try:
        prediction = float(model.predict(input_data)[0])

        st.markdown(f"""
        <div class="result">
            <div class="result-label">Estimated Property Value</div>
            <div class="result-price">${prediction:,.0f}</div>
        </div>
        """, unsafe_allow_html=True)

        st.success(
            "Prediction generated successfully using the trained XGBoost pipeline."
        )

    except Exception as e:
        st.error("The model could not process the selected property details.")
        st.exception(e)

# =========================================================
# MODEL INFO
# =========================================================
st.markdown("---")

st.markdown(
    '<div class="section-title">📊 Model Overview</div>',
    unsafe_allow_html=True
)

m1, m2, m3 = st.columns(3)

with m1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">XGBoost</div>
        <div class="metric-label">Regression Model</div>
    </div>
    """, unsafe_allow_html=True)

with m2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">28,796.99</div>
        <div class="metric-label">RMSE</div>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">79</div>
        <div class="metric-label">Input Features</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

st.caption(
    "House Price Predictor • Machine Learning Portfolio Project"
)