
import streamlit as st
import cv2
import pandas as pd
import os
from collections import Counter

st.set_page_config(
    page_title="Smart Traffic Analytics",
    page_icon="🚦",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VIDEO_PATH = os.path.join(
    BASE_DIR,
    "output_videos",
    "traffic_analytics.mp4"
)

st.title("🚦 Smart Traffic Analytics Dashboard")
st.markdown("### AI-Based Vehicle Detection and Traffic Monitoring")

st.divider()

# Read analytics data
if "vehicle_counts" not in st.session_state:
    st.session_state.vehicle_counts = {
        "Car": 0,
        "Motorcycle": 0,
        "Bus": 0,
        "Truck": 0
    }

if "total_crossings" not in st.session_state:
    st.session_state.total_crossings = 0

# Load saved traffic data if available
DATA_PATH = os.path.join(
    BASE_DIR, "output_videos", "traffic_counts.csv"
)

if os.path.exists(DATA_PATH):
    data = pd.read_csv(DATA_PATH)

    if not data.empty:
        latest = data.iloc[-1]

        st.session_state.vehicle_counts = {
            "Car": int(latest["Car"]),
            "Motorcycle": int(latest["Motorcycle"]),
            "Bus": int(latest["Bus"]),
            "Truck": int(latest["Truck"])
        }

        st.session_state.total_crossings = int(
            latest["Total Crossings"]
        )

counts = st.session_state.vehicle_counts

total_vehicles = sum(counts.values())

if total_vehicles < 5:
    traffic_status = "LOW"
elif total_vehicles < 12:
    traffic_status = "MEDIUM"
else:
    traffic_status = "HIGH"

# Summary metrics
st.subheader("Traffic Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Vehicles", total_vehicles)
c2.metric("Cars", counts["Car"])
c3.metric("Motorcycles", counts["Motorcycle"])
c4.metric("Total Crossings", st.session_state.total_crossings)

st.divider()

# Traffic status
st.subheader("Traffic Density")

if traffic_status == "LOW":
    st.success("🟢 LOW TRAFFIC")
elif traffic_status == "MEDIUM":
    st.warning("🟡 MEDIUM TRAFFIC")
else:
    st.error("🔴 HIGH TRAFFIC")

st.divider()

# Video and chart layout
left, right = st.columns([1.5, 1])

with left:
    st.subheader("Processed Traffic Video")

    if os.path.exists(VIDEO_PATH):
        st.video(VIDEO_PATH)
    else:
        st.info(
            "Processed video not found. Run traffic_analytics.py first."
        )

with right:
    st.subheader("Vehicle Distribution")

    chart_data = pd.DataFrame({
        "Vehicle": list(counts.keys()),
        "Count": list(counts.values())
    })

    st.bar_chart(
        chart_data.set_index("Vehicle")
    )

st.divider()

# Detailed table
st.subheader("Vehicle Statistics")

stats = pd.DataFrame({
    "Vehicle Type": list(counts.keys()),
    "Count": list(counts.values())
})

st.dataframe(stats, use_container_width=True, hide_index=True)

st.caption(
    "Smart Traffic Analytics | Powered by Python, YOLO and OpenCV"
)