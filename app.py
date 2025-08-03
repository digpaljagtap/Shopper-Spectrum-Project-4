import streamlit as st
import numpy as np
import joblib

# Load models
product_list = joblib.load("product_list.joblib")              # List or Series of product names
similarity_matrix = joblib.load("similarity_matrix.joblib")    # 2D numpy array

cluster_model = joblib.load("customer_cluster_model.joblib")   # Trained clustering model (e.g., KMeans)
regression_model = joblib.load("best_model.joblib")            # Trained regression model (e.g., RandomForestRegressor)

# ----------------------------------------
# 🎯 1️⃣ Product Recommendation Function
# ----------------------------------------
def get_recommendations(product_name):
    if product_name not in product_list:
        return ["Product not found."]
    
    index = product_list.index(product_name)
    sim_scores = list(enumerate(similarity_matrix[index]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    recommended_indices = [i for i, score in sim_scores[1:6]]  # Exclude the first (itself)
    recommendations = [product_list[i] for i in recommended_indices]
    return recommendations

# ----------------------------------------
# 🎯 2️⃣ Customer Segmentation Function
# ----------------------------------------
def predict_customer_segment(recency, frequency, monetary):
    data = np.array([[recency, frequency, monetary]])
    cluster = cluster_model.predict(data)[0]

    # Label map (you can update this based on your actual clustering logic)
    cluster_labels = {
        0: "High-Value",
        1: "Regular",
        2: "Occasional",
        3: "At-Risk"
    }
    return cluster_labels.get(cluster, f"Cluster {cluster}")

# ----------------------------------------
# ➕ 3️⃣ Optional: Sales Prediction Function
# ----------------------------------------
def predict_sales(quantity, unit_price):
    input_data = np.array([[quantity, unit_price]])
    prediction = regression_model.predict(input_data)[0]
    return prediction

# ----------------------------------------
# 🚀 Streamlit UI
# ----------------------------------------
st.set_page_config(page_title="E-Commerce Intelligence App", layout="centered")

st.title("🛒 E-Commerce Insights App")
st.markdown("### Explore recommendations, customer segments & predict sales!")

# --------------------
# Module 1: Recommendations
# --------------------
st.header("🎯 Product Recommendation Module")

product_input = st.text_input("Enter a product name:")
if st.button("Get Recommendations"):
    if product_input:
        recs = get_recommendations(product_input)
        st.subheader("🔁 Top 5 Similar Products:")
        for i, rec in enumerate(recs, start=1):
            st.markdown(f"**{i}.** {rec}")
    else:
        st.warning("Please enter a valid product name.")

# --------------------
# Module 2: Customer Segmentation
# --------------------
st.header("🎯 Customer Segmentation Module")

recency = st.number_input("🕒 Recency (days)", min_value=0, step=1)
frequency = st.number_input("🔁 Frequency (purchases)", min_value=0, step=1)
monetary = st.number_input("💰 Monetary (spend)", min_value=0.0, step=1.0)

if st.button("Predict Cluster"):
    if frequency > 0 and monetary > 0:
        cluster_label = predict_customer_segment(recency, frequency, monetary)
        st.success(f"🏷️ Customer Segment: **{cluster_label}**")
    else:
        st.warning("Frequency and monetary must be greater than zero.")

# --------------------
# Module 3: Sales Prediction (optional)
# --------------------
st.header("📈 Sales Prediction Module")

quantity = st.number_input("Quantity", min_value=0, step=1)
unit_price = st.number_input("Unit Price", min_value=0.0, step=0.5)

if st.button("Predict Sales"):
    if quantity > 0 and unit_price > 0:
        predicted_sales = predict_sales(quantity, unit_price)
        st.success(f"💵 Predicted Sales: ₹{predicted_sales:.2f}")
    else:
        st.warning("Enter valid quantity and unit price.")

st.markdown("---")
st.caption("Built with ❤️ using Streamlit")
