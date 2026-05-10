# =============================================
# REAL ESTATE INVESTMENT ADVISOR
# Step 5: Streamlit App
# Run: streamlit run app.py
# =============================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ---- Page Config ----
st.set_page_config(
    page_title="🏠 Real Estate Investment Advisor",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 Real Estate Investment Advisor")
st.markdown("**Predict if a property is a Good Investment & its Future Price in 5 Years**")
st.markdown("---")

# ---- Load Models ----
@st.cache_resource
def load_models():
    clf = joblib.load('models/best_classifier.pkl')
    reg = joblib.load('models/best_regressor.pkl')
    scaler = joblib.load('models/scaler.pkl')
    encoders = joblib.load('models/encoders.pkl')
    feature_cols = joblib.load('models/feature_cols.pkl')
    return clf, reg, scaler, encoders, feature_cols

@st.cache_data
def load_data():
    return pd.read_csv('india_housing_prices.csv')

# Check if models exist
if not os.path.exists('models/best_classifier.pkl'):
    st.error("⚠️ Models not found! Please run `python train_models.py` first.")
    st.stop()

clf, reg, scaler, encoders, feature_cols = load_models()
df = load_data()

# ---- Sidebar Navigation ----
page = st.sidebar.selectbox("📌 Navigate", [
    "🔮 Predict Investment",
    "📊 EDA Insights",
    "📈 Property Explorer"
])

# =============================================
# PAGE 1: PREDICT INVESTMENT
# =============================================
if page == "🔮 Predict Investment":
    st.header("🔮 Property Investment Predictor")
    st.markdown("Fill in the property details below:")

    col1, col2, col3 = st.columns(3)

    with col1:
        state = st.selectbox("State", sorted(df['State'].unique()))
        city = st.selectbox("City", sorted(df[df['State'] == state]['City'].unique()))
        property_type = st.selectbox("Property Type", df['Property_Type'].unique())
        bhk = st.slider("BHK", 1, 6, 2)
        size = st.number_input("Size (SqFt)", min_value=100, max_value=20000, value=1200)

    with col2:
        price = st.number_input("Price (Lakhs)", min_value=5.0, max_value=5000.0, value=80.0)
        floor_no = st.slider("Floor No", 0, 50, 3)
        total_floors = st.slider("Total Floors", 1, 50, 10)
        age = st.slider("Age of Property (Years)", 0, 50, 5)
        furnished = st.selectbox("Furnished Status", ['Furnished', 'Semi-furnished', 'Unfurnished'])

    with col3:
        nearby_schools = st.slider("Nearby Schools", 0, 15, 3)
        nearby_hospitals = st.slider("Nearby Hospitals", 0, 15, 2)
        transport = st.selectbox("Public Transport", ['Low', 'Medium', 'High'])
        parking = st.selectbox("Parking Space", ['No', 'Yes'])
        security = st.selectbox("Security", ['No', 'Yes'])
        owner_type = st.selectbox("Owner Type", ['Owner', 'Builder', 'Broker'])
        amenities_count = st.slider("Number of Amenities", 0, 6, 2)

    if st.button("🚀 Predict Now", use_container_width=True):
        # Build input dict
        input_data = {
            'BHK': bhk,
            'Size_in_SqFt': size,
            'Price_in_Lakhs': price,
            'Price_per_SqFt': price / size if size > 0 else 0,
            'Floor_No': floor_no,
            'Total_Floors': total_floors,
            'Age_of_Property': age,
            'Nearby_Schools': nearby_schools,
            'Nearby_Hospitals': nearby_hospitals,
            'Amenities_Count': amenities_count,
            'Floor_Ratio': floor_no / (total_floors + 1),
        }

        # Encode categorical features safely
        def safe_encode(encoder, value):
            classes = list(encoder.classes_)
            if value in classes:
                return encoder.transform([value])[0]
            else:
                return 0  # default for unseen labels

        input_data['State_enc'] = safe_encode(encoders['State'], state)
        input_data['City_enc'] = safe_encode(encoders['City'], city)
        input_data['Property_Type_enc'] = safe_encode(encoders['Property_Type'], property_type)
        input_data['Furnished_Status_enc'] = safe_encode(encoders['Furnished_Status'], furnished)
        input_data['Security_enc'] = safe_encode(encoders['Security'], security)
        input_data['Public_Transport_Accessibility_enc'] = safe_encode(encoders['Public_Transport_Accessibility'], transport)
        input_data['Owner_Type_enc'] = safe_encode(encoders['Owner_Type'], owner_type)

        input_df = pd.DataFrame([input_data])[feature_cols]
        input_scaled = scaler.transform(input_df)

        # Predictions
        investment_pred = clf.predict(input_scaled)[0]
        investment_prob = clf.predict_proba(input_scaled)[0][1]
        future_price = reg.predict(input_scaled)[0]

        st.markdown("---")
        st.subheader("📊 Prediction Results")

        col_a, col_b = st.columns(2)

        with col_a:
            if investment_pred == 1:
                st.success(f"✅ **GOOD INVESTMENT!**\nConfidence: {investment_prob*100:.1f}%")
            else:
                st.error(f"❌ **NOT a Good Investment**\nConfidence: {(1-investment_prob)*100:.1f}%")

        with col_b:
            st.info(f"💰 **Estimated Price After 5 Years:**\n\n₹ **{future_price:.2f} Lakhs**\n\n(Current: ₹{price:.2f} Lakhs | Growth: ₹{future_price - price:.2f} Lakhs)")

        # Show appreciation chart
        years = list(range(0, 6))
        prices = [price * (1.08 ** y) for y in years]
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(years, prices, marker='o', color='green', linewidth=2)
        ax.fill_between(years, prices, alpha=0.2, color='green')
        ax.set_title('Price Appreciation Over 5 Years (8% Annual Growth)')
        ax.set_xlabel('Years')
        ax.set_ylabel('Price (Lakhs)')
        for i, p in enumerate(prices):
            ax.annotate(f'₹{p:.0f}L', (years[i], prices[i]), textcoords="offset points", xytext=(0,8), ha='center', fontsize=8)
        st.pyplot(fig)
        plt.close()

# =============================================
# PAGE 2: EDA INSIGHTS
# =============================================
elif page == "📊 EDA Insights":
    st.header("📊 Exploratory Data Analysis Insights")

    tab1, tab2, tab3, tab4 = st.tabs(["Price & Size", "Location Analysis", "Features", "Investment"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Price Distribution")
            fig, ax = plt.subplots()
            ax.hist(df['Price_in_Lakhs'], bins=50, color='steelblue', edgecolor='white')
            ax.set_xlabel("Price (Lakhs)")
            ax.set_ylabel("Count")
            st.pyplot(fig)
            plt.close()

        with col2:
            st.subheader("Size Distribution")
            fig, ax = plt.subplots()
            ax.hist(df['Size_in_SqFt'], bins=50, color='orange', edgecolor='white')
            ax.set_xlabel("Size (SqFt)")
            ax.set_ylabel("Count")
            st.pyplot(fig)
            plt.close()

        st.subheader("Price per SqFt by Property Type")
        fig, ax = plt.subplots(figsize=(10, 4))
        df.groupby('Property_Type')['Price_per_SqFt'].mean().sort_values().plot(kind='bar', ax=ax, color='teal')
        ax.set_xlabel("")
        plt.xticks(rotation=30)
        st.pyplot(fig)
        plt.close()

    with tab2:
        st.subheader("Top 10 Cities by Average Price")
        fig, ax = plt.subplots(figsize=(12, 4))
        df.groupby('City')['Price_in_Lakhs'].mean().sort_values(ascending=False).head(10).plot(kind='bar', ax=ax, color='coral')
        plt.xticks(rotation=45)
        st.pyplot(fig)
        plt.close()

        st.subheader("Top 10 States by Avg Price per SqFt")
        fig, ax = plt.subplots(figsize=(12, 4))
        df.groupby('State')['Price_per_SqFt'].mean().sort_values(ascending=False).head(10).plot(kind='bar', ax=ax, color='purple')
        plt.xticks(rotation=45)
        st.pyplot(fig)
        plt.close()

    with tab3:
        st.subheader("Correlation Heatmap")
        num_cols = ['BHK', 'Size_in_SqFt', 'Price_in_Lakhs', 'Price_per_SqFt',
                    'Age_of_Property', 'Nearby_Schools', 'Nearby_Hospitals']
        fig, ax = plt.subplots(figsize=(9, 6))
        sns.heatmap(df[num_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
        st.pyplot(fig)
        plt.close()

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Price by Furnished Status")
            fig, ax = plt.subplots()
            df.groupby('Furnished_Status')['Price_in_Lakhs'].mean().plot(kind='bar', ax=ax, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
            plt.xticks(rotation=30)
            st.pyplot(fig)
            plt.close()
        with col2:
            st.subheader("Price by Facing Direction")
            fig, ax = plt.subplots()
            df.groupby('Facing')['Price_per_SqFt'].mean().sort_values(ascending=False).plot(kind='bar', ax=ax, color='navy')
            plt.xticks(rotation=45)
            st.pyplot(fig)
            plt.close()

    with tab4:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Owner Type Distribution")
            fig, ax = plt.subplots()
            df['Owner_Type'].value_counts().plot(kind='bar', ax=ax, color=['#F39C12', '#27AE60', '#2980B9'])
            plt.xticks(rotation=0)
            st.pyplot(fig)
            plt.close()
        with col2:
            st.subheader("Availability Status")
            fig, ax = plt.subplots()
            df['Availability_Status'].value_counts().plot(kind='pie', autopct='%1.1f%%', ax=ax)
            ax.set_ylabel("")
            st.pyplot(fig)
            plt.close()

        st.subheader("Public Transport vs Price per SqFt")
        fig, ax = plt.subplots(figsize=(8, 4))
        df.groupby('Public_Transport_Accessibility')['Price_per_SqFt'].mean().plot(kind='bar', ax=ax, color=['#E67E22', '#1ABC9C', '#9B59B6'])
        plt.xticks(rotation=0)
        st.pyplot(fig)
        plt.close()

# =============================================
# PAGE 3: PROPERTY EXPLORER / FILTER
# =============================================
elif page == "📈 Property Explorer":
    st.header("📈 Explore & Filter Properties")

    col1, col2, col3 = st.columns(3)
    with col1:
        f_city = st.multiselect("Filter by City", sorted(df['City'].unique()), default=[])
    with col2:
        min_p, max_p = st.slider("Price Range (Lakhs)", float(df['Price_in_Lakhs'].min()),
                                   float(df['Price_in_Lakhs'].max()), (50.0, 500.0))
    with col3:
        f_bhk = st.multiselect("BHK", sorted(df['BHK'].unique()), default=[])

    filtered = df.copy()
    if f_city:
        filtered = filtered[filtered['City'].isin(f_city)]
    filtered = filtered[(filtered['Price_in_Lakhs'] >= min_p) & (filtered['Price_in_Lakhs'] <= max_p)]
    if f_bhk:
        filtered = filtered[filtered['BHK'].isin(f_bhk)]

    st.markdown(f"**Showing {len(filtered):,} properties**")
    st.dataframe(filtered[['State', 'City', 'Locality', 'Property_Type', 'BHK',
                            'Size_in_SqFt', 'Price_in_Lakhs', 'Price_per_SqFt',
                            'Furnished_Status', 'Availability_Status']].head(100), use_container_width=True)

    if len(filtered) > 0:
        st.subheader("Price Distribution in Filtered Results")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.hist(filtered['Price_in_Lakhs'], bins=30, color='steelblue', edgecolor='white')
        ax.set_xlabel("Price (Lakhs)")
        ax.set_ylabel("Count")
        st.pyplot(fig)
        plt.close()

st.markdown("---")
st.markdown("*Made with ❤️ using Streamlit | Real Estate Investment Advisor Project*")
