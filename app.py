
import streamlit as st
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Mumbai Estates | AI Property Valuation",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "mumbai_ann_model.pth"
SCALER_PATH = BASE_DIR / "feature_scaler.pkl"
COLUMNS_PATH = BASE_DIR / "feature_columns.pkl"


# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1220;
    color: #F5F5F5;
}

[data-testid="stHeader"] {
    background-color: #0B1220;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #F5F5F5 !important;
}

p, label {
    color: #C4CEDB;
}

div[data-testid="stMetric"] {
    background-color: #172438;
    border: 1px solid #34445C;
    padding: 18px;
    border-radius: 12px;
}

div[data-testid="stMetricValue"] {
    color: #E4C78B;
}

div.stButton > button {
    background-color: #D9B875;
    color: #111827;
    font-weight: bold;
    border: none;
    border-radius: 10px;
    min-height: 48px;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #F0D49A;
    color: #111827;
}

hr {
    border-color: #34445C;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. MUMBAI LOCATIONS - RAILWAY ZONE WISE
# =====================================================

location_zones = {

    "Western Line": [
        "Andheri East",
        "Andheri West",
        "Bandra East",
        "Bandra West",
        "Bhayandar",
        "Borivali East",
        "Borivali West",
        "Dahisar",
        "Goregaon East",
        "Goregaon West",
        "Juhu",
        "Kandivali East",
        "Kandivali West",
        "Khar",
        "Malad East",
        "Malad West",
        "Mira Road",
        "Santacruz",
        "Vile Parle"
    ],

    "Central Line": [
        "Bhandup",
        "Dadar",
        "Ghatkopar",
        "Kurla",
        "Mulund East",
        "Mulund West",
        "Thane East",
        "Thane West",
        "Vikhroli"
    ],

    "Harbour / Trans-Harbour Line": [
        "Airoli",
        "Chembur",
        "Kharghar",
        "Navi Mumbai",
        "Nerul",
        "Panvel",
        "Vashi",
        "Wadala"
    ],

    "Other Mumbai Areas": [
        "Lower Parel",
        "Parel",
        "Powai",
        "South Mumbai",
        "Worli"
    ]
}


# =====================================================
# 4. LOAD PREPROCESSING FILES
# =====================================================

@st.cache_resource
def load_assets():

    if not SCALER_PATH.exists():
        raise FileNotFoundError("feature_scaler.pkl is missing.")

    if not COLUMNS_PATH.exists():
        raise FileNotFoundError("feature_columns.pkl is missing.")

    feature_columns = joblib.load(COLUMNS_PATH)
    scaler = joblib.load(SCALER_PATH)

    if len(feature_columns) != 63:
        raise ValueError(
            f"Expected 63 features, found {len(feature_columns)}."
        )

    if scaler.n_features_in_ != 63:
        raise ValueError(
            "Scaler does not contain the expected 63 features."
        )

    return feature_columns, scaler


# =====================================================
# 5. ANN MODEL ARCHITECTURE
# =====================================================

class ANN(nn.Module):

    def __init__(self):

        super().__init__()

        self.model = nn.Sequential(

            nn.Linear(63, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 1)

        )

    def forward(self, x):

        return self.model(x)


# =====================================================
# 6. LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError("mumbai_ann_model.pth is missing.")

    model = ANN()

    state = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    return model


# =====================================================
# 7. INITIALIZE MODEL AND SCALER
# =====================================================

try:

    feature_columns, scaler = load_assets()
    model = load_model()

except Exception as e:

    st.error(f"Model loading error: {e}")
    st.stop()


# =====================================================
# 8. PREPARE SUPPORTED LOCATIONS
# =====================================================

available_locations = {
    col.replace("location_", "")
    for col in feature_columns
    if col.startswith("location_")
}

location_to_zone = {

    place: zone

    for zone, places in location_zones.items()

    for place in places

    if place in available_locations
}

# Preserve any locations in the original training data
# that have not been assigned to a zone.

for place in available_locations:

    if place not in location_to_zone:

        location_to_zone[place] = "Other Mumbai Areas"


zone_order = list(location_zones.keys())

locations = sorted(
    available_locations,
    key=lambda place: (
        zone_order.index(location_to_zone[place]),
        place
    )
)


# =====================================================
# 9. HEADER
# =====================================================

st.caption("🏙️ MUMBAI ESTATES")

st.title("Discover the true potential of your property.")

st.markdown("""
Smart property valuation across Mumbai.

Enter your property details and let our deep learning
model estimate its value.
""")

st.divider()


# =====================================================
# 10. PROPERTY INFORMATION
# =====================================================

st.header("🏡 Property Information")

st.caption(
    "Enter the basic details of your property."
)

col1, col2, col3 = st.columns(3)


with col1:

    location = st.selectbox(
        "Select Mumbai Location",
        locations,
        format_func=lambda x: (
            f"{location_to_zone[x]} | {x}"
        )
    )

    area = st.number_input(
        "Area (sqft)",
        min_value=100,
        max_value=10000,
        value=1000
    )

    bhk = st.selectbox(
        "Bedrooms (BHK)",
        [1, 2, 3, 4, 5, 6]
    )

    bathrooms = st.selectbox(
        "Bathrooms",
        [1, 2, 3, 4, 5, 6]
    )


with col2:

    balconies = st.selectbox(
        "Balconies",
        [0, 1, 2, 3, 4]
    )

    floor = st.number_input(
        "Floor",
        min_value=0,
        max_value=100,
        value=3
    )

    total_floors = st.number_input(
        "Total Floors",
        min_value=1,
        max_value=100,
        value=10
    )

    age = st.number_input(
        "Property Age (years)",
        min_value=0,
        max_value=150,
        value=5
    )


with col3:

    furnishing = st.selectbox(
        "Furnishing",
        [
            "Furnished",
            "Semi-Furnished",
            "Unfurnished"
        ]
    )

    property_type = st.selectbox(
        "Property Type",
        [
            "Apartment",
            "Builder Floor",
            "Penthouse",
            "Studio"
        ]
    )

    building_type = st.selectbox(
        "Building Type",
        [
            "Co-operative Society",
            "Gated Community",
            "Redevelopment",
            "Standalone Building"
        ]
    )

    parking = st.selectbox(
        "Parking",
        ["No", "Yes"]
    )


# =====================================================
# 11. CONNECTIVITY AND LIFESTYLE
# =====================================================

st.divider()

st.header("📍 Connectivity & Lifestyle")

col1, col2 = st.columns(2)


with col1:

    distance = st.number_input(
        "Distance to Railway Station (km)",
        min_value=0.0,
        max_value=50.0,
        value=1.0,
        step=0.1
    )


with col2:

    amenities = st.slider(
        "Amenities Score",
        min_value=0.0,
        max_value=10.0,
        value=5.0,
        step=0.5
    )


# =====================================================
# 12. GENERATE PROPERTY VALUATION
# =====================================================

st.divider()

if st.button("✨ GENERATE PROPERTY VALUATION"):

    if floor > total_floors:

        st.error(
            "Floor cannot be greater than total floors."
        )

    else:

        try:

            # Create input with original training columns

            input_data = pd.DataFrame(
                np.zeros((1, len(feature_columns))),
                columns=feature_columns
            )

            # Numerical features

            numerical_values = {

                "area_sqft": area,
                "bhk": bhk,
                "bathrooms": bathrooms,
                "balconies": balconies,
                "floor": floor,
                "total_floors": total_floors,
                "property_age_years": age,
                "distance_to_railway_station_km": distance,
                "amenities_score_0_to_10": amenities

            }

            for key, value in numerical_values.items():

                if key not in input_data.columns:

                    raise ValueError(
                        f"Missing feature: {key}"
                    )

                input_data.loc[0, key] = value


            # Categorical features

            categorical_values = {

                f"location_{location}": 1,
                f"furnishing_{furnishing}": 1,
                f"property_type_{property_type}": 1,
                f"building_type_{building_type}": 1,
                f"parking_{parking}": 1

            }

            for key, value in categorical_values.items():

                if key not in input_data.columns:

                    raise ValueError(
                        f"Missing categorical feature: {key}"
                    )

                input_data.loc[0, key] = value


            # Preserve original feature order

            input_data = input_data[feature_columns]


            # StandardScaler preprocessing

            scaled_input = scaler.transform(input_data)


            # Convert into PyTorch tensor

            input_tensor = torch.tensor(
                scaled_input,
                dtype=torch.float32
            )


            # ANN prediction

            with torch.no_grad():

                prediction = model(
                    input_tensor
                ).item()


            # Display result

            if not np.isfinite(prediction) or prediction <= 0:

                st.error(
                    "The model returned an invalid estimate. "
                    "Please review your property details."
                )

            else:

                st.success(
                    "Property valuation generated successfully!"
                )

                st.header("💰 Estimated Property Value")

                st.metric(
                    label="Estimated Price",
                    value=f"₹ {prediction:,.2f} Lakh"
                )

                st.subheader(
                    f"Approximately ₹ {prediction / 100:.2f} Crore"
                )

                st.divider()

                st.subheader("Property Summary")

                m1, m2, m3, m4 = st.columns(4)

                m1.metric(
                    "Location",
                    location
                )

                m2.metric(
                    "Area",
                    f"{area:,} sqft"
                )

                m3.metric(
                    "Configuration",
                    f"{bhk} BHK"
                )

                m4.metric(
                    "Floor",
                    f"{floor}/{total_floors}"
                )

                st.info(
                    "This is an experimental estimate based on "
                    "synthetic housing data. It is not a verified "
                    "Mumbai property market valuation."
                )


        except Exception as e:

            st.error(
                f"Prediction failed: {e}"
            )


# =====================================================
# 13. FOOTER
# =====================================================

st.divider()

st.caption(
    "MUMBAI ESTATES | AI PROPERTY VALUATION"
)

st.caption(
    "Powered by PyTorch Deep Learning · Built with Streamlit"
)
