"""
dashboard.py
============
Streamlit UI for the Islamabad House Price Prediction System.

Run:
    streamlit run dashboard.py

Pages:
    1. Predict        - pick a model, enter features, get an estimated price
    2. Model Compare  - metrics + charts for ALL six models
    3. Data Explorer  - dataset stats and key distributions
    4. About          - project overview
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

st.set_page_config(
    page_title="Islamabad House Price Predictor",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = "data/zameen_islamabad.csv"
ALL_MODELS_PATH = "models/all_models.pkl"
BEST_MODEL_PATH = "models/best_model.pkl"
METRICS_PATH = "outputs/model_comparison.csv"


# Theme palette
INK = "#1d2433"
MUTE = "#6b7280"
PLUM = "#5b3e96"
PLUM_2 = "#8b5cf6"
TEAL = "#0ea5a4"
CORAL = "#f97362"
AMBER = "#f6b73c"
ROSE = "#ec4899"
SKY = "#3b82f6"
CARD_GRAD = "linear-gradient(135deg, #6d28d9 0%, #8b5cf6 55%, #0ea5a4 130%)"
PALETTE = [PLUM_2, TEAL, CORAL, AMBER, ROSE, SKY]


def inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&family=Inter:wght@400;500;600&display=swap');

        html, body, [class*="css"], .stMarkdown, .stTextInput, .stSelectbox, .stNumberInput {
            font-family: 'Inter', 'Segoe UI', sans-serif;
        }
        h1, h2, h3, h4 { font-family: 'Poppins', sans-serif !important; letter-spacing: -0.5px; }

        .stApp {
            background:
              radial-gradient(1100px 500px at 8% -5%, rgba(139,92,246,0.10), transparent 60%),
              radial-gradient(900px 500px at 100% 0%, rgba(14,165,164,0.10), transparent 55%),
              #f7f7fb;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #2a1d52 0%, #3b2c6e 60%, #2d2350 100%);
        }
        section[data-testid="stSidebar"] * { color: #ece9f7 !important; }
        section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.18); }

        .hero {
            background: """ + CARD_GRAD + """;
            border-radius: 22px; padding: 26px 30px; color: #fff;
            box-shadow: 0 18px 40px -18px rgba(91,62,150,0.65);
            margin-bottom: 8px;
        }
        .hero h1 { color:#fff !important; margin:0; font-size: 2.0rem; font-weight: 800; }
        .hero p { color: rgba(255,255,255,0.92); margin: 6px 0 0; font-size: 0.98rem; }
        .hero .pill {
            display:inline-block; margin-top:14px; padding:6px 14px; border-radius:999px;
            background: rgba(255,255,255,0.18); font-size:0.82rem; font-weight:600;
        }

        .metric-card {
            background: #ffffff; border-radius: 18px; padding: 18px 20px;
            box-shadow: 0 10px 26px -16px rgba(29,36,51,0.45);
            border: 1px solid rgba(91,62,150,0.08); height: 100%;
        }
        .metric-card .label {
            font-size: 0.74rem; font-weight:700; letter-spacing: 0.8px;
            text-transform: uppercase; color: """ + MUTE + """;
        }
        .metric-card .value {
            font-family:'Poppins',sans-serif; font-size: 1.55rem; font-weight: 700;
            color: """ + INK + """; margin-top: 4px; line-height:1.1;
        }
        .metric-card .sub { font-size: 0.78rem; color: """ + MUTE + """; margin-top:2px; }
        .metric-card .bar { height:5px; border-radius:6px; margin-top:12px; }

        .result {
            background: """ + CARD_GRAD + """;
            border-radius: 22px; padding: 26px 30px; color:#fff; text-align:center;
            box-shadow: 0 18px 40px -16px rgba(14,165,164,0.55); margin: 6px 0 4px;
        }
        .result .cap { font-size:0.85rem; font-weight:600; letter-spacing:1px;
                       text-transform:uppercase; opacity:0.9; }
        .result .big { font-family:'Poppins',sans-serif; font-size:2.6rem; font-weight:800;
                       margin:6px 0 0; }
        .result .rng { font-size:0.92rem; opacity:0.92; margin-top:8px; }

        .sec { font-family:'Poppins',sans-serif; font-weight:700; font-size:1.15rem;
                color:""" + INK + """; margin: 18px 0 4px; }

        .stButton > button {
            background: """ + CARD_GRAD + """; color:#fff; border:none;
            border-radius: 12px; padding: 12px 18px; font-weight:700; font-size:1rem;
            box-shadow: 0 12px 24px -12px rgba(91,62,150,0.7); transition: transform .08s ease;
        }
        .stButton > button:hover { transform: translateY(-1px); filter: brightness(1.05); }

        [data-testid="stDataFrame"] { border-radius: 14px; overflow:hidden;
            box-shadow: 0 8px 22px -16px rgba(29,36,51,0.4); }

        /* Input labels readable in the main area */
        .stApp [data-testid="stWidgetLabel"] label,
        .stApp [data-testid="stWidgetLabel"] p,
        .stApp .stNumberInput label, .stApp .stSelectbox label,
        .stApp .stTextInput label, .stApp .stSlider label {
            color: """ + INK + """ !important;
            font-weight: 600 !important; font-size: 0.92rem !important; opacity: 1 !important;
        }
        section[data-testid="stSidebar"] label { color: #ece9f7 !important; }

        .stApp [data-baseweb="input"], .stApp [data-baseweb="select"] > div,
        .stApp .stNumberInput input, .stApp .stTextInput input {
            background-color: #ffffff !important; color: """ + INK + """ !important;
            border: 1px solid rgba(91,62,150,0.22) !important; border-radius: 10px !important;
        }
        .stApp .stNumberInput button {
            background-color: #f3f0fb !important; color: """ + INK + """ !important;
            border: 1px solid rgba(91,62,150,0.18) !important;
        }
        .stApp [data-baseweb="select"] svg { fill: """ + PLUM + """ !important; }

        #MainMenu, footer { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label, value, sub="", color=PLUM_2):
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="label">{label}</div>
          <div class="value">{value}</div>
          <div class="sub">{sub}</div>
          <div class="bar" style="background:linear-gradient(90deg,{color},{color}55);"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title):
    st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)


@st.cache_resource
def load_all_models():
    if os.path.exists(ALL_MODELS_PATH):
        return joblib.load(ALL_MODELS_PATH)
    return None


@st.cache_resource
def load_best_model():
    if os.path.exists(BEST_MODEL_PATH):
        return joblib.load(BEST_MODEL_PATH)
    return None


@st.cache_data
def load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None


@st.cache_data
def load_metrics():
    if os.path.exists(METRICS_PATH):
        return pd.read_csv(METRICS_PATH)
    return None


def fmt_pkr(amount: float) -> str:
    if amount >= 10_000_000:
        return f"PKR {amount / 10_000_000:.2f} Crore"
    if amount >= 100_000:
        return f"PKR {amount / 100_000:.2f} Lakh"
    return f"PKR {amount:,.0f}"


def style_fig(fig, height=360, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Poppins, Segoe UI, sans-serif", color=INK, size=13),
        title=dict(text="", font=dict(color=INK)),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, x=0,
                    font=dict(color=INK)),
        hoverlabel=dict(font_size=12, font_family="Inter"),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, color=INK,
                     tickfont=dict(color=INK), title_font=dict(color=INK, size=13))
    fig.update_yaxes(showgrid=True, gridcolor="rgba(29,36,51,0.07)", zeroline=False,
                     color=INK, tickfont=dict(color=INK), title_font=dict(color=INK, size=13))
    return fig


inject_css()

st.sidebar.markdown("## 🏡 House Price Predictor")
st.sidebar.markdown("**Dataset:** Zameen.com (Islamabad)")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["Predict Price", "Model Comparison", "Data Explorer", "About"],
)

allm = load_all_models()
df = load_data()
metrics_df = load_metrics()

if allm is None or df is None:
    st.error("No trained models found.")
    st.info(
        "Run this once from the project root before launching the dashboard:\n\n"
        "```bash\n"
        "python src/train_models.py\n"
        "streamlit run dashboard.py\n"
        "```"
    )
    st.stop()


# PAGE 1 - PREDICT (with model picker)
if page == "Predict Price":
    st.markdown(
        """
        <div class="hero">
          <h1>Predict House Price</h1>
          <p>Choose a model, enter the property details, and get an estimated price.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    names = allm["model_names"]
    default_idx = names.index(allm["best_model"]) if allm["best_model"] in names else 0
    chosen = st.selectbox(
        "Prediction model",
        names,
        index=default_idx,
        help="Pick which trained model to use. The best model by R² is selected by default.",
    )
    cm = allm["metrics_by_model"][chosen]
    st.caption(
        f"Selected model: **{chosen}**  ·  R² = {cm['R2']:.3f}  ·  "
        f"RMSE = {fmt_pkr(cm['RMSE'])}"
        + ("  ·  ⭐ best model" if chosen == allm["best_model"] else "")
    )

    st.write("")
    section(f"{chosen} — performance on test data")
    pm1, pm2, pm3, pm4 = st.columns(4)
    with pm1: metric_card("R² Score", f"{cm['R2']:.3f}", "variance explained", PLUM_2)
    with pm2: metric_card("RMSE", fmt_pkr(cm["RMSE"]), "typical error", CORAL)
    with pm3: metric_card("MAE", fmt_pkr(cm["MAE"]), "mean abs. error", AMBER)
    with pm4: metric_card("Train R²", f"{cm['Train_R2']:.3f}", "fit on training", TEAL)

    # Predicted vs actual graph for the chosen model
    preds_path = "outputs/test_predictions.csv"
    if os.path.exists(preds_path):
        pred_df = pd.read_csv(preds_path)
        if chosen in pred_df.columns:
            st.write("")
            lim = max(pred_df["actual"].max(), pred_df[chosen].max())
            fig = px.scatter(pred_df, x="actual", y=chosen,
                             color_discrete_sequence=[PLUM_2], opacity=0.65)
            fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines",
                          line=dict(color=CORAL, dash="dash", width=2),
                          name="Perfect prediction"))
            fig.update_traces(marker=dict(size=9, line=dict(width=1, color="white")),
                              selector=dict(mode="markers"))
            style_fig(fig, height=380)
            fig.update_xaxes(title="Actual price (PKR)", tickformat=".2s")
            fig.update_yaxes(title=f"Predicted price — {chosen} (PKR)", tickformat=".2s")
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                "Each point is a test-set listing: the closer the points hug the "
                "dashed line, the more accurate this model's predictions are."
            )

    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        section("Basic details")
        area_sqft = st.number_input(
            "Area (sq. ft.)", min_value=300, max_value=20_000,
            value=2400, step=50, help="1 Marla = 272 sqft, 1 Kanal = 5445 sqft")
        bedrooms = st.number_input("Bedrooms", 1, 12, 4)
        bathrooms = st.number_input("Bathrooms", 1, 12, 3)
        location = st.selectbox("Location", allm["locations"])
        property_type = st.selectbox("Property Type", allm["property_types"])
    with col2:
        section("Additional details")
        built_year = st.number_input("Built Year", 1980, 2026, 2018)
        parking = st.number_input("Parking Spaces", 0, 10, 2)
        servant = st.number_input("Servant Quarters", 0, 5, 1)
        store_rooms = st.number_input("Store Rooms", 0, 5, 1)
        kitchens = st.number_input("Kitchens", 1, 5, 1)
        drawing_rooms = st.number_input("Drawing Rooms", 0, 5, 1)

    st.write("")
    if st.button("Predict Price", type="primary", use_container_width=True):
        row = pd.DataFrame([{
            "Area_sqft": area_sqft, "Bedrooms": bedrooms, "Bathrooms": bathrooms,
            "Built_Year": built_year, "Parking_Spaces": parking,
            "Servant_Quarters": servant, "Store_Rooms": store_rooms,
            "Kitchens": kitchens, "Drawing_Rooms": drawing_rooms,
            "House_Age": 2026 - built_year,
            "Location": location, "Property_Type": property_type,
        }])
        row = row[[c for c in allm["feature_columns"] if c in row.columns]]

        try:
            pipe = allm["pipelines"][chosen]
            pred = float(pipe.predict(row)[0])
            pred = max(pred, 1_000_000)
            rmse = float(cm["RMSE"])
            low = max(pred - rmse, 1_000_000)
            high = pred + rmse

            st.markdown(
                f"""
                <div class="result">
                  <div class="cap">Estimated Market Price &middot; {chosen}</div>
                  <div class="big">{fmt_pkr(pred)}</div>
                  <div class="rng">Likely range &nbsp;{fmt_pkr(low)} &nbsp;&mdash;&nbsp; {fmt_pkr(high)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")

            m1, m2, m3 = st.columns(3)
            with m1:
                metric_card("Price (PKR)", f"{pred:,.0f}", "point estimate", PLUM_2)
            with m2:
                metric_card("Price / sqft", f"PKR {pred/area_sqft:,.0f}",
                            f"over {area_sqft:,} sqft", TEAL)
            with m3:
                metric_card("Model R²", f"{cm['R2']:.3f}",
                            f"{chosen} accuracy", CORAL)

            st.write("")
            section("Where this sits in the Islamabad market")
            pmin, pmax = float(df["Price"].min()), float(df["Price"].quantile(0.97))
            median = float(df["Price"].median())
            gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=pred,
                number={"valueformat": ",.0f", "font": {"size": 26, "color": INK}},
                delta={"reference": median, "valueformat": ",.0f",
                       "increasing": {"color": CORAL}, "decreasing": {"color": TEAL}},
                title={"text": f"vs. median listing ({fmt_pkr(median)})",
                       "font": {"size": 14, "color": MUTE}},
                gauge={
                    "axis": {"range": [pmin, pmax], "tickformat": ".2s"},
                    "bar": {"color": PLUM}, "bgcolor": "white", "borderwidth": 0,
                    "steps": [
                        {"range": [pmin, median], "color": "#e9e3fb"},
                        {"range": [median, pmax], "color": "#d4f3f2"},
                    ],
                    "threshold": {"line": {"color": CORAL, "width": 4},
                                  "thickness": 0.8, "value": pred},
                },
            ))
            gauge.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=10),
                                paper_bgcolor="rgba(0,0,0,0)",
                                font=dict(color=INK))
            st.plotly_chart(gauge, use_container_width=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")


# PAGE 2 - MODEL COMPARISON (all six models)
elif page == "Model Comparison":
    st.markdown(
        """
        <div class="hero">
          <h1>Model Comparison</h1>
          <p>How all six regression models perform on the held-out test set.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    if metrics_df is None:
        st.warning("Metrics file not found. Run `python src/train_models.py` first.")
    else:
        mdf = metrics_df.copy().sort_values("R2", ascending=False).reset_index(drop=True)
        best = mdf.iloc[0]

        c1, c2, c3, c4 = st.columns(4)
        with c1: metric_card("Best Model", best["Model"], "highest R2", PLUM_2)
        with c2: metric_card("R2 Score", f"{best['R2']:.3f}", "variance explained", TEAL)
        with c3: metric_card("RMSE", fmt_pkr(best["RMSE"]), "typical error", CORAL)
        with c4: metric_card("MAE", fmt_pkr(best["MAE"]), "mean abs. error", AMBER)

        st.write("")
        section("R² by model (higher is better)")
        order = mdf.sort_values("R2")
        colors = [PLUM if m == best["Model"] else "#c9bdf0" for m in order["Model"]]
        fig = go.Figure(go.Bar(
            x=order["R2"], y=order["Model"], orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.3f}" for v in order["R2"]],
            textposition="outside", textfont=dict(color=INK), cliponaxis=False))
        style_fig(fig, height=360, legend=False)
        fig.update_xaxes(title="R²")
        st.plotly_chart(fig, use_container_width=True)

        section("Error metrics — RMSE vs MAE (lower is better)")
        em = mdf.sort_values("RMSE")
        fig = go.Figure()
        fig.add_trace(go.Bar(name="RMSE", x=em["Model"], y=em["RMSE"], marker_color=CORAL))
        fig.add_trace(go.Bar(name="MAE", x=em["Model"], y=em["MAE"], marker_color=TEAL))
        fig.update_layout(barmode="group")
        style_fig(fig, height=360)
        fig.update_yaxes(title="PKR", tickformat=".2s")
        st.plotly_chart(fig, use_container_width=True)

        preds_path = "outputs/test_predictions.csv"
        if os.path.exists(preds_path):
            pred_df = pd.read_csv(preds_path)
            model_cols = [c for c in pred_df.columns if c != "actual"]
            section("Predicted vs Actual")
            sel = st.selectbox("Show predictions for", model_cols,
                               index=model_cols.index(best["Model"])
                               if best["Model"] in model_cols else 0)
            lim = max(pred_df["actual"].max(), pred_df[sel].max())
            fig = px.scatter(pred_df, x="actual", y=sel,
                             color_discrete_sequence=[PLUM_2], opacity=0.65)
            fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines",
                          line=dict(color=CORAL, dash="dash", width=2),
                          name="Perfect prediction"))
            fig.update_traces(marker=dict(size=9, line=dict(width=1, color="white")),
                              selector=dict(mode="markers"))
            style_fig(fig, height=420)
            fig.update_xaxes(title="Actual price (PKR)", tickformat=".2s")
            fig.update_yaxes(title=f"Predicted price — {sel} (PKR)", tickformat=".2s")
            st.plotly_chart(fig, use_container_width=True)

        section("Full metrics table (all six models)")
        display_df = mdf.copy()
        for c in ["MAE", "MSE", "RMSE"]:
            display_df[c] = display_df[c].map(lambda x: f"{x:,.0f}")
        for c in ["R2", "Train_R2"]:
            display_df[c] = display_df[c].map(lambda x: f"{x:.4f}")
        st.dataframe(display_df, use_container_width=True, hide_index=True)


# PAGE 3 - DATA EXPLORER
elif page == "Data Explorer":
    st.markdown(
        f"""
        <div class="hero">
          <h1>Dataset Explorer</h1>
          <p>{len(df):,} listings across {df['Location'].nunique()} locations in Islamabad.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Listings", f"{len(df):,}", "total scraped", PLUM_2)
    with c2: metric_card("Avg Price", fmt_pkr(df["Price"].mean()), "mean listing", TEAL)
    with c3: metric_card("Median Price", fmt_pkr(df["Price"].median()), "midpoint", CORAL)
    with c4: metric_card("Avg Area", f"{df['Area_sqft'].mean():,.0f}", "sq ft", AMBER)

    st.write("")
    left, right = st.columns([1, 1])

    with left:
        section("Share by property type")
        share = df["Property_Type"].value_counts()
        fig = go.Figure(go.Pie(
            labels=share.index, values=share.values, hole=0.58,
            marker=dict(colors=PALETTE, line=dict(color="white", width=2)),
            textinfo="percent", textfont=dict(size=13, color="white")))
        fig.update_layout(
            height=360, margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)", font=dict(color=INK),
            annotations=[dict(text=f"{len(df)}<br>listings", x=0.5, y=0.5,
                              font=dict(size=16, family="Poppins", color=INK),
                              showarrow=False)],
            legend=dict(orientation="v", x=1.0, y=0.5, font=dict(color=INK)))
        st.plotly_chart(fig, use_container_width=True)

    # Price distribution 
    with right:
        section("Price distribution")
        pdata = df["Price"] / 10_000_000
        pdata = pdata[pdata <= pdata.quantile(0.98)]
        fig = px.histogram(pdata, nbins=30, color_discrete_sequence=[PLUM_2])
        fig.update_traces(marker_line_color="white", marker_line_width=1, opacity=0.9)
        style_fig(fig, height=360, legend=False)
        fig.update_xaxes(title="Price (Crore PKR)")
        fig.update_yaxes(title="Listings")
        st.plotly_chart(fig, use_container_width=True)

    # Avg price by location
    section("Top 12 locations by average price")
    loc_prices = (df.groupby("Location")["Price"].mean()
                    .sort_values(ascending=True).tail(12) / 10_000_000)
    fig = go.Figure(go.Bar(
        x=loc_prices.values, y=loc_prices.index, orientation="h",
        marker=dict(color=loc_prices.values, colorscale=[[0, TEAL], [1, PLUM]],
                    line=dict(width=0)),
        text=[f"{v:.1f} Cr" for v in loc_prices.values], textposition="outside",
        textfont=dict(color=INK), cliponaxis=False))
    style_fig(fig, height=420, legend=False)
    fig.update_xaxes(title="Average price (Crore PKR)")
    st.plotly_chart(fig, use_container_width=True)
    section("Sample listings")
    st.dataframe(df.head(15), use_container_width=True)


# PAGE 4 - ABOUT
else:
    st.markdown(
        """
        <div class="hero">
          <h1>About this Project</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown("""
A data-driven tool that estimates residential property prices in Islamabad
based on listings collected from Zameen.com.

**Pipeline**
1. **Data Collection** - `scraper/zameen_scraper.py` collects Islamabad
   listings from Zameen.com.
2. **Preprocessing** - `src/preprocessing.py` handles missing values,
   removes duplicates, encodes categorical fields, and derives `House_Age`.
3. **Modeling** - `src/train_models.py` trains and compares six regression
   models: Linear Regression, Decision Tree, Random Forest, Gradient Boosting,
   XGBoost and CatBoost.
4. **Evaluation** - reports MAE, MSE, RMSE and R² on a held-out test set.
5. **Deployment** - this Streamlit dashboard, where the user can choose any of
   the six models to make a prediction.

**How to run**
```bash
pip install -r requirements.txt
python src/train_models.py
python -m streamlit run dashboard.py
```
""")
