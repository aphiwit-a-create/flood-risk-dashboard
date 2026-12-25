import streamlit as st
import pandas as pd

st.set_page_config(page_title="แผนที่จุดเสี่ยงน้ำท่วม", layout="wide")

st.title("ระบบติดตามจุดเสี่ยงน้ำท่วมกรุงเทพมหานคร")

@st.cache_data
def load_data():
    return pd.read_csv("flood_risk_clean.csv")

df = load_data()

st.sidebar.header("ตัวกรองข้อมูล")

groups = ["ทั้งหมด"] + sorted(df["group_d"].dropna().unique().tolist())
selected_group = st.sidebar.selectbox("กลุ่มเขต", groups)

if selected_group != "ทั้งหมด":
    filtered_df = df[df["group_d"] == selected_group]
else:
    filtered_df = df.copy()

statuses = ["ทั้งหมด"] + sorted(filtered_df["status_detail"].dropna().unique().tolist())
selected_status = st.sidebar.selectbox("สถานะการแก้ไข", statuses)

if selected_status != "ทั้งหมด":
    filtered_df = filtered_df[filtered_df["status_detail"] == selected_status]

col1, col2, col3 = st.columns(3)
col1.metric("จำนวนจุดเสี่ยงที่แสดง", len(filtered_df))
col2.metric("จำนวนเขต", filtered_df["district"].nunique())
col3.metric("แก้ไขแล้วเสร็จ", len(filtered_df[filtered_df["status_num"] == 5]))

st.subheader("แผนที่ตำแหน่งจุดเสี่ยง")
map_df = filtered_df[["lat", "lon"]].dropna()
st.map(map_df, latitude="lat", longitude="lon", size=20, color="#ff4b4b")

st.subheader("จำนวนจุดเสี่ยงแยกตามสถานะ")
st.bar_chart(filtered_df["status_detail"].value_counts())

st.subheader("ตารางรายละเอียด")
st.dataframe(
    filtered_df[["objectid", "name", "district", "group_d", "problems", "status_detail"]],
    use_container_width=True
)