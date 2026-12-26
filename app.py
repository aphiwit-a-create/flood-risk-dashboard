import streamlit as st
import pandas as pd
import altair as alt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="ระบบติดตามและทำนายจุดเสี่ยงน้ำท่วม", layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        font-size: 24px !important;
        font-weight: bold !important;
    }
    [data-testid="stSidebar"] .stRadio label p {
        font-size: 20px !important;
    }
    [data-testid="stMetricLabel"] p {
        font-size: 20px !important;
        font-weight: bold !important;
    }
    [data-testid="stMetricValue"] div {
        font-size: 48px !important;
        font-weight: bold !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_data
def load_data():
    return pd.read_csv("flood_risk_clean.csv")

@st.cache_resource
def train_model(df):
    data = df.copy()
    data["is_completed"] = (data["status_num"] == 5).astype(int)

    features = ["district", "group_d", "problems", "lat", "lon"]
    X = data[features]
    y = data["is_completed"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cat_cols = ["district", "group_d", "problems"]
    num_cols = ["lat", "lon"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200, random_state=42, class_weight="balanced"
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    return model, acc

df = load_data()

# เมนูสลับหน้า
page = st.sidebar.radio(
    "เมนู",
    ["แดชบอร์ดภาพรวม", "ทำนายสถานะจุดเสี่ยง"]
)

if page == "แดชบอร์ดภาพรวม":
    st.title("ระบบติดตามจุดเสี่ยงน้ำท่วมกรุงเทพมหานคร")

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
    st.map(map_df, latitude="lat", longitude="lon", size=20, color="#ff006e")

    st.subheader("จำนวนจุดเสี่ยงแยกตามสถานะ")

    short_labels = {
        "แก้ไขแล้วเสร็จ": "แก้ไขแล้วเสร็จ",
        "แก้ไขแล้วเสร็จบางส่วน": "เสร็จบางส่วน",
        "อยู่ระหว่างดำเนินการแก้ไข": "กำลังดำเนินการ",
        "มีมาตรการเร่งด่วน": "มาตรการเร่งด่วน",
        "พื้นที่เอกชนหรือหน่วยงานราชการ": "เอกชน/ราชการ",
    }

    status_counts = filtered_df["status_detail"].value_counts().reset_index()
    status_counts.columns = ["status_detail", "count"]
    status_counts["short_name"] = (
        status_counts["status_detail"]
        .map(short_labels)
        .fillna(status_counts["status_detail"])
    )

    color_scale = alt.Scale(
        domain=[
            "แก้ไขแล้วเสร็จ",
            "เสร็จบางส่วน",
            "กำลังดำเนินการ",
            "มาตรการเร่งด่วน",
            "เอกชน/ราชการ",
        ],
        range=["#00f5d4", "#7b2cbf", "#ff006e", "#fee440", "#4361ee"],
    )

    bars = (
        alt.Chart(status_counts)
        .mark_bar()
        .encode(
            x=alt.X(
                "short_name:N",
                title="สถานะการแก้ไข",
                sort="-y",
                axis=alt.Axis(
                    labelAngle=0,
                    labelLimit=300,
                    labelPadding=12,
                    labelFontSize=20,
                    labelColor="#ffffff",
                    titleFontSize=22,
                    titleFontWeight="bold",
                    titleColor="#fee440",
                    titlePadding=25,
                ),
            ),
            y=alt.Y(
                "count:Q",
                title="จำนวนจุดเสี่ยง",
                axis=alt.Axis(
                    labelFontSize=18,
                    labelColor="#ffffff",
                    titleFontSize=22,
                    titleFontWeight="bold",
                    titleColor="#fee440",
                    titlePadding=20,
                ),
            ),
            color=alt.Color("short_name:N", scale=color_scale, legend=None),
            tooltip=[
                alt.Tooltip("status_detail:N", title="สถานะเต็ม"),
                alt.Tooltip("count:Q", title="จำนวนจุดเสี่ยง"),
            ],
        )
        .properties(height=480)
    )

    text = (
        alt.Chart(status_counts)
        .mark_text(dy=-14, fontSize=22, fontWeight="bold", color="#ffffff")
        .encode(
            x=alt.X("short_name:N", sort="-y"),
            y=alt.Y("count:Q"),
            text=alt.Text("count:Q"),
        )
    )

    st.altair_chart(bars + text, use_container_width=True)

    st.subheader("ตารางรายละเอียด")
    st.dataframe(
        filtered_df[["objectid", "name", "district", "group_d", "problems", "status_detail"]],
        use_container_width=True,
    )

elif page == "ทำนายสถานะจุดเสี่ยง":
    st.title("ทำนายสถานะจุดเสี่ยงน้ำท่วม (Random Forest)")
    model, acc = train_model(df)
    st.info(f"ความแม่นยำของโมเดล (Accuracy บนชุดทดสอบ 20%): {acc * 100:.2f}%")

    with st.form("predict_form"):
        col1, col2 = st.columns(2)

        with col1:
            group_list = sorted(df["group_d"].dropna().unique().tolist())
            selected_group = st.selectbox("กลุ่มเขต", group_list)

            district_list = sorted(
                df[df["group_d"] == selected_group]["district"].dropna().unique().tolist()
            )
            selected_district = st.selectbox("เขต", district_list)

            problem_list = sorted(df["problems"].dropna().unique().tolist())
            selected_problem = st.selectbox("ประเภทปัญหา / หน่วยงานรับผิดชอบ", problem_list)

        with col2:
            default_lat = float(df[df["district"] == selected_district]["lat"].mean())
            default_lon = float(df[df["district"] == selected_district]["lon"].mean())

            input_lat = st.number_input(
                "ละติจูด (lat)", value=default_lat, format="%.6f"
            )
            input_lon = st.number_input(
                "ลองจิจูด (lon)", value=default_lon, format="%.6f"
            )

        submitted = st.form_submit_button("ทำนายสถานะ")

    if submitted:
        input_data = pd.DataFrame(
            [
                {
                    "district": selected_district,
                    "group_d": selected_group,
                    "problems": selected_problem,
                    "lat": input_lat,
                    "lon": input_lon,
                }
            ]
        )

        pred = model.predict(input_data)[0]
        proba = model.predict_proba(input_data)[0]

        st.subheader("ผลการทำนาย")
        if pred == 1:
            st.success(f"คาดการณ์: แก้ไขแล้วเสร็จ (ความน่าจะเป็น {proba[1] * 100:.1f}%)")
        else:
            st.warning(f"คาดการณ์: ยังไม่แล้วเสร็จ / อยู่ระหว่างดำเนินการ (ความน่าจะเป็น {proba[0] * 100:.1f}%)")

        st.map(pd.DataFrame({"lat": [input_lat], "lon": [input_lon]}), zoom=12)
