import io
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from auth import authenticate, register_user
from data_pipeline import (
    FACTORIES,
    PRODUCT_FACTORY_MAP,
    REGION_CITIES,
    build_recommendations,
    cluster_routes,
    load_data,
    precompute_simulation_matrix,
    train_and_evaluate_models,
)

st.set_page_config(page_title="Nassau Candy Optimization", layout="wide", initial_sidebar_state="expanded")

# Clean ocean-navy + vibrant teal + warm amber palette, rounded cards and charts, no purple gradients
st.markdown(
    """
<style>
    .stApp { background: #eef3f8; color: #0f2942; font-family: 'Segoe UI', system-ui, sans-serif; }
    section[data-testid="stSidebar"] { background: #0f2942; border-right: 1px solid #1c3d5e; }
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] span { color: #f1f5f9 !important; }
    section[data-testid="stSidebar"] .stButton > button {
        background: #0ea5a4; color: #fff; border: none; border-radius: 10px; font-weight: 600; width: 100%;
    }
    section[data-testid="stSidebar"] .stButton > button:hover { background: #0b8786; }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background: #ffffff !important; border: 2px dashed #0ea5a4 !important; border-radius: 10px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
        color: #0f2942 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
        background: #0f2942 !important; color: #ffffff !important; border-radius: 8px !important; border: none !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] * {
        color: #f1f5f9 !important;
    }
    .header-card {
        background: #ffffff; border: 1px solid #d7e2ec; border-left: 6px solid #0ea5a4;
        border-radius: 14px; padding: 18px 24px; margin-bottom: 18px;
        box-shadow: 0 2px 10px rgba(15, 41, 66, 0.06);
    }
    .header-card h1 { margin: 0; font-size: 1.55rem; font-weight: 800; color: #0f2942; }
    .header-card p { margin: 5px 0 0 0; font-size: 0.92rem; color: #475569; font-weight: 500; }
    .kpi-card {
        background: #ffffff; border: 1px solid #d7e2ec; border-radius: 14px;
        padding: 16px 20px; margin-bottom: 16px;
        box-shadow: 0 2px 10px rgba(15, 41, 66, 0.05);
    }
    .kpi-label { font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: #64748b; }
    .kpi-value { font-size: 1.65rem; font-weight: 800; color: #0f2942; margin: 4px 0; }
    .kpi-sub { font-size: 0.82rem; font-weight: 600; color: #0b8786; }
    .info-bar {
        background: #ffffff; border: 1px solid #d7e2ec; border-radius: 12px;
        padding: 12px 18px; margin-bottom: 16px; font-weight: 600; color: #0f2942;
        box-shadow: 0 1px 6px rgba(15, 41, 66, 0.04);
    }
    .stPlotlyChart {
        background: #ffffff; border: 1px solid #d7e2ec; border-radius: 16px;
        padding: 10px; overflow: hidden; margin-bottom: 14px;
        box-shadow: 0 3px 12px rgba(15, 41, 66, 0.06);
    }
    .alert-high, .alert-med, .alert-ok { border-radius: 12px; padding: 12px 16px; margin-bottom: 10px; font-weight: 500; }
    .alert-high { background: #fef2f2; border: 1px solid #fecaca; border-left: 5px solid #dc2626; color: #7f1d1d; }
    .alert-med { background: #fffbeb; border: 1px solid #fde68a; border-left: 5px solid #d97706; color: #78350f; }
    .alert-ok { background: #ecfdf5; border: 1px solid #a7f3d0; border-left: 5px solid #059669; color: #065f46; }
    .login-card {
        background: #ffffff; border: 1px solid #d7e2ec; border-top: 5px solid #0ea5a4;
        border-radius: 16px; padding: 26px 28px 18px 28px; margin-top: 44px; margin-bottom: 14px;
        box-shadow: 0 6px 20px rgba(15, 41, 66, 0.08);
    }
    .login-card h2 { margin: 0 0 6px 0; color: #0f2942; font-size: 1.45rem; font-weight: 800; }
    .login-card p { margin: 0; color: #64748b; font-size: 0.92rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 10px; margin-bottom: 14px; }
    .stTabs [data-baseweb="tab"] {
        background: #ffffff; border: 1px solid #d7e2ec; border-radius: 10px;
        padding: 8px 18px; color: #334155; font-weight: 700;
    }
    .stTabs [aria-selected="true"] { background: #0f2942 !important; color: #ffffff !important; border-color: #0f2942 !important; }
    div[data-testid="stHorizontalBlock"] { gap: 18px; }
</style>
""",
    unsafe_allow_html=True,
)

COLORS = {"navy": "#0f2942", "teal": "#0ea5a4", "amber": "#d97706", "red": "#dc2626", "green": "#059669", "slate": "#64748b"}
AXIS_STYLE = dict(tickfont=dict(size=12, color="#0f2942", family="Segoe UI"), title_font=dict(size=13, color="#0f2942", family="Segoe UI"), fixedrange=True)
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False, "staticPlot": False}


def style_fig(fig, title: str, height: int = 380):
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", font=dict(size=15, color="#0f2942")),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        height=height,
        dragmode=False,
        margin=dict(l=20, r=20, t=54, b=24),
        font=dict(color="#0f2942", size=12, family="Segoe UI"),
        legend=dict(font=dict(size=12, color="#0f2942")),
    )
    fig.update_xaxes(**AXIS_STYLE, gridcolor="#e8eef4")
    fig.update_yaxes(**AXIS_STYLE, gridcolor="#e8eef4")
    return fig


def render_auth_page():
    _, col, _ = st.columns([1.2, 1.35, 1.2])
    with col:
        st.markdown(
            '<div class="login-card"><h2>Nassau Candy Distributor</h2>'
            "<p>Factory Reallocation and Shipping Optimization System</p></div>",
            unsafe_allow_html=True,
        )
        t_in, t_up = st.tabs(["Sign In", "Create Account"])

        with t_in:
            with st.form("signin_form"):
                user = st.text_input("Username", placeholder="Enter your username")
                pwd = st.text_input("Password", type="password", placeholder="Enter your password")
                if st.form_submit_button("Sign In", use_container_width=True, type="primary"):
                    ok, err, role = authenticate(user, pwd)
                    if ok:
                        st.session_state.update(authenticated=True, username=user.strip().lower(), role=role)
                        st.rerun()
                    st.error(err)

        with t_up:
            with st.form("signup_form"):
                new_user = st.text_input("Choose Username", placeholder="e.g. john_doe")
                role = st.selectbox("Role", ["Supply Chain Analyst", "Logistics Planner", "Operations Director"])
                new_pwd = st.text_input("Create Password", type="password", placeholder="At least 6 characters")
                confirm = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                if st.form_submit_button("Create Account", use_container_width=True, type="primary"):
                    ok, msg = register_user(new_user, new_pwd, confirm, role)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)


@st.cache_data(show_spinner=False)
def get_dataset(file_bytes=None):
    return load_data(io.BytesIO(file_bytes) if file_bytes is not None else None)


@st.cache_resource(show_spinner=False)
def get_model_bundle(sig: int, _df: pd.DataFrame):
    return train_and_evaluate_models(_df)


@st.cache_data(show_spinner=False)
def get_sim_matrix(sig: int, region: str, ship_mode: str, _df: pd.DataFrame, _model):
    return precompute_simulation_matrix(_df, _model, region=region, ship_mode=ship_mode)


@st.cache_data(show_spinner=False)
def get_clusters(sig: int, _df: pd.DataFrame):
    return cluster_routes(_df)


def kpi_card(label: str, value: str, sub: str):
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def render_dashboard():
    with st.sidebar:
        st.markdown("### Control Panel")
        st.caption(f"{st.session_state.get('username')} | {st.session_state.get('role')}")
        st.divider()
        uploaded = st.file_uploader("Upload Orders CSV", type=["csv"])
        file_bytes = uploaded.getvalue() if uploaded is not None else None
        df = get_dataset(file_bytes)

        selected_product = st.selectbox("Product", sorted(df["Product Name"].unique()))
        selected_region = st.selectbox("Region", ["All"] + sorted(df["Region"].unique()))
        selected_ship_mode = st.selectbox("Ship Mode", ["All"] + sorted(df["Ship Mode"].unique()))
        speed_pct = st.slider("Speed vs Profit Priority", 0, 100, 60, 5)
        st.caption(f"Speed: {speed_pct}% | Profit: {100 - speed_pct}%")
        st.divider()
        if st.button("Sign Out"):
            for k in ("authenticated", "username", "role"):
                st.session_state.pop(k, None)
            st.rerun()

    sig = hash((len(df), round(float(df["Lead Time"].mean()), 4), len(file_bytes or b"")))
    bundle = get_model_bundle(sig, df)
    sim_matrix = get_sim_matrix(sig, selected_region, selected_ship_mode, df, bundle["best_model"])

    st.markdown(
        f'<div class="header-card"><h1>Factory Reallocation and Shipping Optimization</h1>'
        f'<p>Model: {bundle["best_name"]} | Orders: {len(df):,} | Region: {selected_region} | Ship Mode: {selected_ship_mode}</p></div>',
        unsafe_allow_html=True,
    )

    if sim_matrix.empty:
        st.warning("No orders match the selected filters.")
        return

    recs_df = build_recommendations(sim_matrix, speed_weight=speed_pct / 100.0)
    reassign_df = recs_df[recs_df["Action"] == "Reassign"]
    cur_p = float(recs_df["Current Profit ($)"].sum())
    new_p = float(recs_df["Projected Profit ($)"].sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Lead Time Reduction", f"{recs_df['Lead Time Reduction (%)'].mean():.1f}%", f"{len(reassign_df)} reassignments")
    with c2:
        stab = 100.0 if cur_p <= 0 else min(100.0, max(0.0, (new_p / cur_p) * 100.0))
        kpi_card("Profit Stability", f"{stab:.1f}%", f"Delta: ${new_p - cur_p:,.0f}")
    with c3:
        kpi_card("Confidence Score", f"{bundle['confidence_score']:.1f}%", f"{bundle['best_name']} R2")
    with c4:
        cov = (len(recs_df) / max(len(PRODUCT_FACTORY_MAP), 1)) * 100.0
        kpi_card("Coverage", f"{cov:.0f}%", f"{len(recs_df)} / {len(PRODUCT_FACTORY_MAP)} products")

    t1, t2, t3, t4 = st.tabs(["Factory Simulator", "What-If Analysis", "Recommendations", "Risk and Impact"])

    with t1:
        sim_df = sim_matrix[sim_matrix["Product Name"] == selected_product].sort_values("Predicted Lead Time (days)")
        cur_factory = PRODUCT_FACTORY_MAP.get(selected_product, "Unknown")
        orders_n = int(sim_df["Orders"].iloc[0]) if not sim_df.empty else 0
        st.markdown(
            f'<div class="info-bar">Product: {selected_product} &nbsp;|&nbsp; Current Factory: {cur_factory} &nbsp;|&nbsp; Orders: {orders_n}</div>',
            unsafe_allow_html=True,
        )
        left, right = st.columns([1.15, 1.0])
        with left:
            fig_lt = px.bar(
                sim_df,
                x="Factory",
                y="Predicted Lead Time (days)",
                color="Current",
                color_discrete_map={True: COLORS["navy"], False: COLORS["teal"]},
                text="Predicted Lead Time (days)",
            )
            fig_lt.update_traces(
                texttemplate="<b>%{text:.2f} d</b>",
                textposition="outside",
                textfont=dict(size=13, color="#0f2942"),
                cliponaxis=False,
            )
            st.plotly_chart(style_fig(fig_lt, "Predicted Lead Time by Factory"), use_container_width=True, config=PLOT_CONFIG)

        with right:
            map_rows = []
            for f, c in FACTORIES.items():
                match = sim_df[sim_df["Factory"] == f]
                lt_val = float(match["Predicted Lead Time (days)"].iloc[0]) if not match.empty else 0.0
                map_rows.append(
                    {
                        "Factory": f,
                        "lat": c["lat"],
                        "lon": c["lon"],
                        "Lead Time": lt_val,
                        "Status": "Current Factory" if f == cur_factory else "Candidate Factory",
                    }
                )
            map_df = pd.DataFrame(map_rows)
            fig_map = go.Figure()
            for status, col in [("Current Factory", COLORS["navy"]), ("Candidate Factory", COLORS["teal"])]:
                sub_m = map_df[map_df["Status"] == status]
                fig_map.add_trace(
                    go.Scattergeo(
                        lat=sub_m["lat"],
                        lon=sub_m["lon"],
                        text=sub_m["Lead Time"].map(lambda v: f"<b>{v:.2f}d</b>" if v > 0 else "<b>N/A</b>"),
                        hovertext=sub_m["Factory"] + " (" + sub_m["Lead Time"].astype(str) + " days)",
                        hoverinfo="text",
                        mode="markers+text",
                        name=status,
                        textposition="top center",
                        textfont=dict(size=12, color="#0f2942", family="Segoe UI"),
                        marker=dict(size=sub_m["Lead Time"].clip(lower=1.5) * 4.8, color=col, line=dict(width=2, color="#ffffff")),
                    )
                )
            # Also show destination cities when a specific region is chosen
            if selected_region != "All" and selected_region in REGION_CITIES:
                cities = REGION_CITIES[selected_region]
                fig_map.add_trace(
                    go.Scattergeo(
                        lat=[c[3] for c in cities],
                        lon=[c[4] for c in cities],
                        text=[f"<b>{c[0]}</b>" for c in cities],
                        hovertext=[f"{c[0]}, {c[1]} ({selected_region})" for c in cities],
                        hoverinfo="text",
                        mode="markers",
                        name=f"{selected_region} Hubs",
                        marker=dict(size=9, color=COLORS["amber"], symbol="diamond", line=dict(width=1.5, color="#ffffff")),
                    )
                )
            fig_map.update_geos(
                scope="usa",
                bgcolor="#f6f9fc",
                landcolor="#e8eff5",
                lakecolor="#ffffff",
                subunitcolor="#cbd5e1",
                projection_type="albers usa",
            )
            fig_map.update_layout(dragmode=False, legend=dict(orientation="h", y=1.06, x=0))
            st.plotly_chart(style_fig(fig_map, f"Factories and Region: {selected_region}"), use_container_width=True, config=PLOT_CONFIG)

        disp_cols = ["Factory", "Current", "Predicted Lead Time (days)", "Avg Distance (km)", "Lead Time Reduction (%)", "Projected Profit ($)", "Profit Change (%)", "Orders"]
        st.dataframe(sim_df[disp_cols], use_container_width=True, hide_index=True)

    with t2:
        col_a, col_b = st.columns(2)
        with col_a:
            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Bar(name="Current (d)", x=recs_df["Product Name"], y=recs_df["Current Lead Time (d)"], marker_color=COLORS["navy"], text=recs_df["Current Lead Time (d)"], texttemplate="<b>%{text:.1f}</b>", textposition="outside", textfont=dict(size=10, color="#0f2942")))
            fig_cmp.add_trace(go.Bar(name="Recommended (d)", x=recs_df["Product Name"], y=recs_df["New Lead Time (d)"], marker_color=COLORS["teal"], text=recs_df["New Lead Time (d)"], texttemplate="<b>%{text:.1f}</b>", textposition="outside", textfont=dict(size=10, color="#0b8786")))
            fig_cmp.update_layout(barmode="group", xaxis_tickangle=-35, legend=dict(orientation="h", y=1.08, x=1, xanchor="right"))
            st.plotly_chart(style_fig(fig_cmp, "Current vs Recommended Lead Time", height=420), use_container_width=True, config=PLOT_CONFIG)
        with col_b:
            fig_pr = go.Figure()
            fig_pr.add_trace(go.Bar(name="Current ($)", x=recs_df["Product Name"], y=recs_df["Current Profit ($)"], marker_color=COLORS["slate"]))
            fig_pr.add_trace(go.Bar(name="Projected ($)", x=recs_df["Product Name"], y=recs_df["Projected Profit ($)"], marker_color=COLORS["green"]))
            fig_pr.update_layout(barmode="group", xaxis_tickangle=-35, legend=dict(orientation="h", y=1.08, x=1, xanchor="right"))
            st.plotly_chart(style_fig(fig_pr, "Current vs Projected Profit", height=420), use_container_width=True, config=PLOT_CONFIG)
        st.dataframe(recs_df[["Product Name", "Current Factory", "Recommended Factory", "Lead Time Reduction (%)", "Profit Change (%)", "Action"]], use_container_width=True, hide_index=True)

    with t3:
        top_n = st.slider("Top-N Recommendations", 3, len(recs_df), min(10, len(recs_df)))
        only_changes = st.checkbox("Show only reassignments", value=False)
        view_df = (reassign_df if only_changes else recs_df).head(top_n)
        st.dataframe(view_df, use_container_width=True, hide_index=True)
        if not view_df.empty:
            st.download_button("Download CSV", view_df.to_csv(index=False).encode("utf-8"), "nassau_recommendations.csv", "text/csv")
        fig_sc = px.bar(
            recs_df.sort_values("Optimization Score").tail(top_n),
            x="Optimization Score", y="Product Name", color="Action", orientation="h", text="Optimization Score",
            color_discrete_map={"Reassign": COLORS["teal"], "Keep Current": COLORS["slate"]},
        )
        fig_sc.update_traces(texttemplate="<b>%{text:.1f}</b>", textposition="outside", textfont=dict(size=12, color="#0f2942"))
        st.plotly_chart(style_fig(fig_sc, "Optimization Score Ranking", height=400), use_container_width=True, config=PLOT_CONFIG)

    with t4:
        high = recs_df[recs_df["Risk Level"] == "High"]
        med = recs_df[recs_df["Risk Level"] == "Medium"]
        low = recs_df[recs_df["Risk Level"] == "Low"]

        r1, r2, r3 = st.columns(3)
        with r1:
            st.markdown(f'<div class="alert-high"><strong>HIGH RISK</strong><br><span style="font-size:1.5rem;font-weight:800;">{len(high)}</span> products (profit drop &gt; 3%)</div>', unsafe_allow_html=True)
        with r2:
            st.markdown(f'<div class="alert-med"><strong>MEDIUM RISK</strong><br><span style="font-size:1.5rem;font-weight:800;">{len(med)}</span> products (profit drop 1-3% or low gain)</div>', unsafe_allow_html=True)
        with r3:
            st.markdown(f'<div class="alert-ok"><strong>LOW RISK</strong><br><span style="font-size:1.5rem;font-weight:800;">{len(low)}</span> products (safe to execute)</div>', unsafe_allow_html=True)

        rk_l, rk_r = st.columns([0.9, 1.4])
        with rk_l:
            risk_counts = pd.DataFrame(
                {"Risk Level": ["Low", "Medium", "High"], "Products": [len(low), len(med), len(high)]}
            )
            fig_rk = px.pie(
                risk_counts, names="Risk Level", values="Products", hole=0.52,
                color="Risk Level",
                color_discrete_map={"Low": COLORS["green"], "Medium": COLORS["amber"], "High": COLORS["red"]},
            )
            fig_rk.update_traces(textinfo="label+value", textfont=dict(size=13, color="#ffffff"), marker=dict(line=dict(color="#ffffff", width=2)))
            st.plotly_chart(style_fig(fig_rk, "Risk Distribution", height=320), use_container_width=True, config=PLOT_CONFIG)
        with rk_r:
            risk_tbl = recs_df[["Product Name", "Current Factory", "Recommended Factory", "Risk Level", "Lead Time Reduction (%)", "Profit Change (%)"]].copy()
            risk_tbl["Guidance"] = risk_tbl["Risk Level"].map(
                {"High": "Hold - review freight cost", "Medium": "Pilot in 1 region first", "Low": "Safe to proceed"}
            )
            st.markdown("**Actionable Risk Summary**")
            st.dataframe(risk_tbl, use_container_width=True, hide_index=True, height=320)

        st.markdown("#### Model Evaluation")
        st.dataframe(bundle["metrics_df"], use_container_width=True, hide_index=True)

        cluster_df = get_clusters(sig, df)
        cl_l, cl_r = st.columns([1.15, 1.0])
        with cl_l:
            fig_cl = px.scatter(
                cluster_df, x="Avg_Distance_km", y="Avg_Lead_Time", color="Performance Tier", size="Orders",
                hover_data=["Factory", "Region", "Product Name"],
                color_discrete_map={"Fast / Optimal": COLORS["green"], "Balanced": COLORS["teal"], "Moderate Delay": COLORS["amber"], "Slow / Congested": COLORS["red"]},
            )
            st.plotly_chart(style_fig(fig_cl, "Route Clusters by Distance and Lead Time"), use_container_width=True, config=PLOT_CONFIG)
        with cl_r:
            st.markdown("**Slow / Congested Routes**")
            st.dataframe(cluster_df[cluster_df["Performance Tier"] == "Slow / Congested"].head(12)[["Factory", "Region", "Product Name", "Avg_Lead_Time", "Orders"]], use_container_width=True, hide_index=True)


if st.session_state.get("authenticated", False):
    render_dashboard()
else:
    render_auth_page()
