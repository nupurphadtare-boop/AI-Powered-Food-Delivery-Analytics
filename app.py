import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="Food Delivery Analytics", page_icon="🍔", layout="wide")
st.title("🍔 AI-Powered Food Delivery Analytics")
st.caption("Interactive analytics, delivery-time prediction and data-driven insights")

@st.cache_data
def load_data():
    return pd.read_csv("data/food_delivery.csv", parse_dates=["order_date"])

df = load_data()
st.sidebar.header("Filters")
cities = st.sidebar.multiselect("Select city", sorted(df["city"].unique()), default=sorted(df["city"].unique()))
cuisines = st.sidebar.multiselect("Select cuisine", sorted(df["cuisine"].unique()), default=sorted(df["cuisine"].unique()))
data = df[df.city.isin(cities) & df.cuisine.isin(cuisines)]

if data.empty:
    st.warning("No records match these filters.")
    st.stop()

c1,c2,c3,c4 = st.columns(4)
c1.metric("Total Orders", f"{len(data):,}")
c2.metric("Total Revenue", f"₹{data.order_value.sum():,.0f}")
c3.metric("Average Order Value", f"₹{data.order_value.mean():,.0f}")
c4.metric("Avg. Delivery Time", f"{data.delivery_time_min.mean():.1f} min")

left,right = st.columns(2)
with left:
    st.subheader("Revenue by City")
    city_rev = data.groupby("city", as_index=False).order_value.sum().sort_values("order_value", ascending=False)
    st.plotly_chart(px.bar(city_rev, x="city", y="order_value", color="city", title="Revenue by City"), use_container_width=True)
with right:
    st.subheader("Orders by Cuisine")
    cuisine_orders = data.groupby("cuisine", as_index=False).order_id.count().rename(columns={"order_id":"orders"})
    st.plotly_chart(px.pie(cuisine_orders, names="cuisine", values="orders", hole=.45), use_container_width=True)

left,right = st.columns(2)
with left:
    st.subheader("Order Value Distribution")
    st.plotly_chart(px.histogram(data, x="order_value", nbins=25, title="Order Value Distribution"), use_container_width=True)
with right:
    st.subheader("Delivery Time vs Distance")
    st.plotly_chart(px.scatter(data, x="delivery_distance_km", y="delivery_time_min", color="city",
                               hover_data=["restaurant"], title="Delivery Time vs Distance"), use_container_width=True)

st.subheader("🤖 Delivery Time Prediction")
features = ["delivery_distance_km", "prep_time_min", "order_value", "rating"]
X, y = df[features], df["delivery_time_min"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)
model = RandomForestRegressor(n_estimators=120, random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)
m1,m2 = st.columns(2)
m1.metric("Model MAE", f"{mean_absolute_error(y_test, pred):.2f} minutes")
m2.metric("Model R²", f"{r2_score(y_test, pred):.3f}")

p1,p2,p3,p4 = st.columns(4)
distance = p1.number_input("Distance (km)", 1.0, 30.0, 5.0, .5)
prep = p2.number_input("Preparation time (min)", 5, 90, 20)
value = p3.number_input("Order value (₹)", 50.0, 5000.0, 450.0, 50.0)
rating = p4.slider("Restaurant rating", 1, 5, 4)
if st.button("Predict delivery time"):
    result = model.predict(pd.DataFrame([[distance,prep,value,rating]], columns=features))[0]
    st.success(f"Estimated delivery time: {result:.0f} minutes")

st.subheader("💡 Automatic Business Insights")
best_city = city_rev.iloc[0]["city"]
best_cuisine = cuisine_orders.sort_values("orders", ascending=False).iloc[0]["cuisine"]
st.info(f"{best_city} currently leads revenue in the selected data. {best_cuisine} has the highest order count. "
        f"Average customer rating is {data.rating.mean():.2f}/5.")

with st.expander("View filtered data"):
    st.dataframe(data, use_container_width=True)
st.caption("Portfolio demo dataset. Replace data/food_delivery.csv with a real, appropriately licensed dataset before making real-world claims.")
# AI Data Assistant
st.divider()

st.header("🤖 AI Data Assistant")
st.write("Ask questions about your Food Delivery Data.")

question = st.text_input(
    "Enter your question:",
    placeholder="Which city has the highest revenue?"
)

if st.button("Get Answer"):

    q = question.lower()

    if "revenue" in q or "highest city" in q:
        result = data.groupby("city")["order_value"].sum().idxmax()
        st.success(f"The highest revenue city is {result}.")

    elif "cuisine" in q:
        result = data["cuisine"].value_counts().idxmax()
        st.success(f"The most popular cuisine is {result}.")

    elif "delivery" in q or "time" in q:
        result = data["delivery_time_min"].mean()
        st.success(f"Average delivery time is {result:.2f} minutes.")

    elif "restaurant" in q:
        result = data["restaurant"].value_counts().idxmax()
        st.success(f"The most popular restaurant is {result}.")

    elif "rating" in q:
        result = data["rating"].mean()
        st.success(f"Average customer rating is {result:.2f}/5.")

    elif "orders" in q:
        st.success(f"Total orders: {len(data)}")

    else:
        st.info("Try asking about revenue, cuisine, delivery time, restaurant, rating or orders.")