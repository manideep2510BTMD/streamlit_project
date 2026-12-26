from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).parent / "data" / "nassau_candy_orders.csv"

FACTORIES = {
    "Lot's O' Nuts": {"lat": 32.881893, "lon": -111.768036},
    "Wicked Choccy's": {"lat": 32.076176, "lon": -81.088371},
    "Sugar Shack": {"lat": 48.119140, "lon": -96.181150},
    "Secret Factory": {"lat": 41.446333, "lon": -90.565487},
    "The Other Factory": {"lat": 35.117500, "lon": -89.971107},
}

PRODUCT_CATALOG = [
    ("Chocolate", "Wonka Bar - Nutty Crunch Surprise", "Lot's O' Nuts", "CHO-101", 3.49, 1.85),
    ("Chocolate", "Wonka Bar - Fudge Mallows", "Lot's O' Nuts", "CHO-102", 3.79, 2.02),
    ("Chocolate", "Wonka Bar -Scrumdiddlyumptious", "Lot's O' Nuts", "CHO-103", 3.99, 2.15),
    ("Chocolate", "Wonka Bar - Milk Chocolate", "Wicked Choccy's", "CHO-104", 3.25, 1.65),
    ("Chocolate", "Wonka Bar - Triple Dazzle Caramel", "Wicked Choccy's", "CHO-105", 3.89, 2.08),
    ("Sugar", "Laffy Taffy", "Sugar Shack", "SUG-201", 1.99, 0.92),
    ("Sugar", "SweeTARTS", "Sugar Shack", "SUG-202", 2.25, 1.05),
    ("Sugar", "Nerds", "Sugar Shack", "SUG-203", 2.15, 0.98),
    ("Sugar", "Fun Dip", "Sugar Shack", "SUG-204", 2.49, 1.15),
    ("Other", "Fizzy Lifting Drinks", "Sugar Shack", "OTH-301", 4.50, 2.30),
    ("Sugar", "Everlasting Gobstopper", "Secret Factory", "SUG-205", 5.25, 2.55),
    ("Sugar", "Hair Toffee", "The Other Factory", "SUG-206", 3.15, 1.55),
    ("Other", "Lickable Wallpaper", "Secret Factory", "OTH-302", 6.50, 3.40),
    ("Other", "Wonka Gum", "Secret Factory", "OTH-303", 2.75, 1.28),
    ("Other", "Kazookles", "The Other Factory", "OTH-304", 4.25, 2.10),
]

PRODUCT_FACTORY_MAP = {p[1]: p[2] for p in PRODUCT_CATALOG}
PRODUCT_DIVISION_MAP = {p[1]: p[0] for p in PRODUCT_CATALOG}

REGION_CITIES = {
    "Atlantic": [
        ("New York", "New York", "10001", 40.7128, -74.0060),
        ("Boston", "Massachusetts", "02108", 42.3601, -71.0589),
        ("Philadelphia", "Pennsylvania", "19103", 39.9526, -75.1652),
        ("Atlanta", "Georgia", "30303", 33.7490, -84.3880),
        ("Miami", "Florida", "33131", 25.7617, -80.1918),
        ("Charlotte", "North Carolina", "28202", 35.2271, -80.8431),
    ],
    "Interior": [
        ("Chicago", "Illinois", "60601", 41.8781, -87.6298),
        ("Dallas", "Texas", "75201", 32.7767, -96.7970),
        ("Houston", "Texas", "77002", 29.7604, -95.3698),
        ("Minneapolis", "Minnesota", "55401", 44.9778, -93.2650),
        ("Kansas City", "Missouri", "64106", 39.0997, -94.5786),
        ("Columbus", "Ohio", "43215", 39.9612, -82.9988),
    ],
    "Gulf": [
        ("New Orleans", "Louisiana", "70112", 29.9511, -90.0715),
        ("Tampa", "Florida", "33602", 27.9506, -82.4572),
        ("Mobile", "Alabama", "36602", 30.6954, -88.0399),
        ("Austin", "Texas", "78701", 30.2672, -97.7431),
        ("Baton Rouge", "Louisiana", "70801", 30.4515, -91.1871),
    ],
    "Pacific": [
        ("Los Angeles", "California", "90012", 34.0522, -118.2437),
        ("San Francisco", "California", "94102", 37.7749, -122.4194),
        ("Seattle", "Washington", "98101", 47.6062, -122.3321),
        ("Portland", "Oregon", "97204", 45.5152, -122.6784),
        ("Phoenix", "Arizona", "85004", 33.4484, -112.0740),
        ("Denver", "Colorado", "80202", 39.7392, -104.9903),
    ],
}

SHIP_MODE_BASE = {
    "Standard Class": {"base_days": 4.2, "dist_factor": 0.00145, "cost_per_km": 0.00055},
    "Second Class": {"base_days": 2.9, "dist_factor": 0.00105, "cost_per_km": 0.00080},
    "First Class": {"base_days": 1.8, "dist_factor": 0.00068, "cost_per_km": 0.00115},
    "Same Day": {"base_days": 0.8, "dist_factor": 0.00032, "cost_per_km": 0.00175},
}

CITY_COORD_MAP = {
    (city, state): (lat, lon)
    for cities in REGION_CITIES.values()
    for city, state, _, lat, lon in cities
}
REGION_CENTROID_MAP = {
    r: (float(np.mean([c[3] for c in lst])), float(np.mean([c[4] for c in lst])))
    for r, lst in REGION_CITIES.items()
}
FALLBACK_COORD = (39.8283, -98.5795)


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def generate_dataset(n_rows: int = 2500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start_date = pd.Timestamp("2023-01-01")
    regions = list(REGION_CITIES.keys())
    ship_modes = list(SHIP_MODE_BASE.keys())
    rows = []

    for i in range(1, n_rows + 1):
        division, product_name, factory, product_id, unit_price, unit_cost = PRODUCT_CATALOG[
            int(rng.integers(0, len(PRODUCT_CATALOG)))
        ]
        region = str(rng.choice(regions, p=[0.30, 0.28, 0.16, 0.26]))
        city, state, postal, dlat, dlon = REGION_CITIES[region][int(rng.integers(0, len(REGION_CITIES[region])))]
        ship_mode = str(rng.choice(ship_modes, p=[0.55, 0.22, 0.16, 0.07]))
        units = int(rng.integers(1, 13))
        order_date = start_date + pd.Timedelta(days=int(rng.integers(0, 730)))

        dist_km = float(haversine_km(FACTORIES[factory]["lat"], FACTORIES[factory]["lon"], dlat, dlon))
        params = SHIP_MODE_BASE[ship_mode]
        congestion = (
            (0.9 if factory == "Sugar Shack" and region in ("Gulf", "Pacific") else 0.0)
            + (0.8 if factory == "Wicked Choccy's" and region == "Pacific" else 0.0)
            + (0.7 if factory == "Lot's O' Nuts" and region == "Atlantic" else 0.0)
        )
        lead_time = max(1, int(round(params["base_days"] + dist_km * params["dist_factor"] + congestion + rng.normal(0.0, 0.55))))
        ship_date = order_date + pd.Timedelta(days=lead_time)
        sales = round(unit_price * units * float(rng.uniform(0.95, 1.05)), 2)
        cost = round(unit_cost * units + dist_km * params["cost_per_km"] * units * 0.25, 2)

        rows.append(
            {
                "Row ID": i,
                "Order ID": f"NC-{order_date.year}-{10000 + i}",
                "Order Date": order_date.strftime("%Y-%m-%d"),
                "Ship Date": ship_date.strftime("%Y-%m-%d"),
                "Ship Mode": ship_mode,
                "Customer ID": f"CUST-{int(rng.integers(1000, 1850))}",
                "Country/Region": "United States",
                "City": city,
                "State/Province": state,
                "Postal Code": postal,
                "Division": division,
                "Region": region,
                "Product ID": product_id,
                "Product Name": product_name,
                "Sales": sales,
                "Units": units,
                "Gross Profit": round(sales - cost, 2),
                "Cost": cost,
            }
        )

    df = pd.DataFrame(rows)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df


def load_data(uploaded_file=None) -> pd.DataFrame:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    elif DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        df = generate_dataset()
    return prepare_features(df)


def prepare_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], errors="coerce")
    df = df.dropna(subset=["Order Date", "Ship Date", "Product Name", "Region", "Ship Mode"]).copy()
    df["Lead Time"] = (df["Ship Date"] - df["Order Date"]).dt.days.astype(float)
    df = df[df["Lead Time"] >= 0].copy()

    df["Factory"] = df["Product Name"].map(PRODUCT_FACTORY_MAP).fillna("The Other Factory")
    if "Division" not in df.columns:
        df["Division"] = df["Product Name"].map(PRODUCT_DIVISION_MAP).fillna("Other")

    q1, q3 = df["Lead Time"].quantile([0.25, 0.75])
    iqr = max(q3 - q1, 1.0)
    df = df[(df["Lead Time"] >= max(0.0, q1 - 2.5 * iqr)) & (df["Lead Time"] <= q3 + 2.5 * iqr)].copy()

    df["Factory Lat"] = df["Factory"].map(lambda f: FACTORIES[f]["lat"])
    df["Factory Lon"] = df["Factory"].map(lambda f: FACTORIES[f]["lon"])
    coords = [
        CITY_COORD_MAP.get((c, s), REGION_CENTROID_MAP.get(str(r), FALLBACK_COORD))
        for c, s, r in zip(df["City"], df["State/Province"], df["Region"])
    ]
    df["Dest Lat"] = [c[0] for c in coords]
    df["Dest Lon"] = [c[1] for c in coords]
    df["Distance km"] = haversine_km(df["Factory Lat"], df["Factory Lon"], df["Dest Lat"], df["Dest Lon"])

    for col in ["Sales", "Units", "Cost", "Gross Profit"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    df["Margin Pct"] = np.where(df["Sales"] > 0, (df["Gross Profit"] / df["Sales"]) * 100.0, 0.0)
    return df.reset_index(drop=True)


def train_and_evaluate_models(df: pd.DataFrame) -> dict:
    cat_cols = ["Product Name", "Factory", "Region", "Ship Mode"]
    num_cols = ["Distance km", "Units"]
    X_train, X_test, y_train, y_test = train_test_split(
        df[cat_cols + num_cols], df["Lead Time"], test_size=0.2, random_state=42
    )
    prep = ColumnTransformer(
        [("num", StandardScaler(), num_cols), ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)]
    )
    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=40, max_depth=8, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=60, learning_rate=0.1, max_depth=3, random_state=42),
    }
    metrics, trained = [], {}
    for name, est in candidates.items():
        pipe = Pipeline([("prep", prep), ("model", est)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        metrics.append(
            {
                "Model": name,
                "RMSE": round(float(np.sqrt(mean_squared_error(y_test, preds))), 3),
                "MAE": round(float(mean_absolute_error(y_test, preds)), 3),
                "R2": round(float(r2_score(y_test, preds)), 3),
            }
        )
        trained[name] = pipe

    metrics_df = pd.DataFrame(metrics).sort_values("RMSE").reset_index(drop=True)
    best_name = metrics_df.iloc[0]["Model"]
    return {
        "best_name": best_name,
        "best_model": trained[best_name],
        "metrics_df": metrics_df,
        "confidence_score": round(max(0.0, min(100.0, float(metrics_df.iloc[0]["R2"]) * 100.0)), 1),
    }


def cluster_routes(df: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    grouped = (
        df.groupby(["Factory", "Region", "Product Name"], as_index=False)
        .agg(
            Avg_Lead_Time=("Lead Time", "mean"),
            Avg_Distance_km=("Distance km", "mean"),
            Avg_Margin_Pct=("Margin Pct", "mean"),
            Orders=("Order ID", "count"),
        )
    )
    if len(grouped) < n_clusters:
        grouped["Performance Tier"] = "Balanced"
        return grouped
    scaled = StandardScaler().fit_transform(grouped[["Avg_Lead_Time", "Avg_Distance_km", "Avg_Margin_Pct"]].values)
    grouped["Cluster ID"] = KMeans(n_clusters=n_clusters, random_state=42, n_init=5).fit_predict(scaled)
    order = grouped.groupby("Cluster ID")["Avg_Lead_Time"].mean().sort_values().index.tolist()
    labels = {order[0]: "Fast / Optimal", order[1]: "Balanced", order[2]: "Moderate Delay", order[3]: "Slow / Congested"}
    grouped["Performance Tier"] = grouped["Cluster ID"].map(labels)
    return grouped.sort_values("Avg_Lead_Time", ascending=False).reset_index(drop=True)


def precompute_simulation_matrix(df: pd.DataFrame, model, region: str = "All", ship_mode: str = "All") -> pd.DataFrame:
    """Fast single-batch prediction across all product-factory combinations."""
    sub = df
    if region != "All":
        sub = sub[sub["Region"] == region]
    if ship_mode != "All":
        sub = sub[sub["Ship Mode"] == ship_mode]
    if sub.empty:
        return pd.DataFrame()

    feats = ["Product Name", "Factory", "Region", "Ship Mode", "Distance km", "Units"]
    base_pred = model.predict(sub[feats])
    cost_rate = sub["Ship Mode"].map(lambda m: SHIP_MODE_BASE.get(m, SHIP_MODE_BASE["Standard Class"])["cost_per_km"]).values

    frames = []
    for factory, coords in FACTORIES.items():
        sim = sub[feats].copy()
        sim["Factory"] = factory
        new_dist = haversine_km(coords["lat"], coords["lon"], sub["Dest Lat"].values, sub["Dest Lon"].values)
        sim["Distance km"] = new_dist
        sim["Pred LT"] = model.predict(sim[feats])
        sim["Base LT"] = base_pred
        sim["Freight Delta"] = (new_dist - sub["Distance km"].values) * cost_rate * sub["Units"].values * 0.25
        sim["Gross Profit"] = sub["Gross Profit"].values
        sim["Sales"] = sub["Sales"].values
        frames.append(sim)

    big = pd.concat(frames, ignore_index=True)
    agg = big.groupby(["Product Name", "Factory"], as_index=False).agg(
        Pred_LT=("Pred LT", "mean"),
        Base_LT=("Base LT", "mean"),
        Avg_Dist=("Distance km", "mean"),
        Freight_Delta=("Freight Delta", "sum"),
        Base_Profit=("Gross Profit", "sum"),
        Base_Sales=("Sales", "sum"),
        Orders=("Units", "count"),
    )
    agg["Current"] = agg["Factory"] == agg["Product Name"].map(PRODUCT_FACTORY_MAP)
    retool = np.where(agg["Current"], 0.0, agg["Base_Sales"] * 0.015)
    agg["Projected Profit ($)"] = (agg["Base_Profit"] - agg["Freight_Delta"] - retool).round(2)
    agg["Lead Time Reduction (%)"] = np.where(agg["Base_LT"] > 0, ((agg["Base_LT"] - agg["Pred_LT"]) / agg["Base_LT"]) * 100.0, 0.0).round(2)
    agg["Profit Change (%)"] = np.where(agg["Base_Profit"].abs() > 0, ((agg["Projected Profit ($)"] - agg["Base_Profit"]) / agg["Base_Profit"].abs()) * 100.0, 0.0).round(2)
    agg["Predicted Lead Time (days)"] = agg["Pred_LT"].round(2)
    agg["Avg Distance (km)"] = agg["Avg_Dist"].round(1)
    return agg


def build_recommendations(sim_matrix: pd.DataFrame, speed_weight: float = 0.6) -> pd.DataFrame:
    if sim_matrix.empty:
        return pd.DataFrame()
    profit_weight = 1.0 - speed_weight
    recs = []
    for product, grp in sim_matrix.groupby("Product Name"):
        cur = grp[grp["Current"]]
        if cur.empty:
            continue
        cur_row = cur.iloc[0]
        lt_vals = grp["Lead Time Reduction (%)"].values
        pr_vals = grp["Profit Change (%)"].values
        lt_span = max(lt_vals.max() - lt_vals.min(), 1e-6)
        pr_span = max(pr_vals.max() - pr_vals.min(), 1e-6)

        scores = (
            speed_weight * ((lt_vals - lt_vals.min()) / lt_span)
            + profit_weight * ((pr_vals - pr_vals.min()) / pr_span)
        )
        best = grp.iloc[int(np.argmax(scores))]
        best_score = float(np.max(scores)) * 100.0
        action = "Keep Current" if best["Factory"] == cur_row["Factory"] else "Reassign"
        p_chg = float(best["Profit Change (%)"])
        lt_gain = float(best["Lead Time Reduction (%)"])
        risk = "High" if p_chg < -3.0 else ("Medium" if (p_chg < -1.0 or (action == "Reassign" and lt_gain < 2.0)) else "Low")

        recs.append(
            {
                "Product Name": product,
                "Division": PRODUCT_DIVISION_MAP.get(product, "Other"),
                "Current Factory": cur_row["Factory"],
                "Recommended Factory": best["Factory"],
                "Action": action,
                "Current Lead Time (d)": round(float(cur_row["Predicted Lead Time (days)"]), 2),
                "New Lead Time (d)": round(float(best["Predicted Lead Time (days)"]), 2),
                "Lead Time Reduction (%)": round(lt_gain, 2),
                "Current Profit ($)": round(float(cur_row["Base_Profit"]), 2),
                "Projected Profit ($)": round(float(best["Projected Profit ($)"]), 2),
                "Profit Change (%)": round(p_chg, 2),
                "Optimization Score": round(best_score, 1),
                "Risk Level": risk,
                "Orders": int(cur_row["Orders"]),
            }
        )
    return pd.DataFrame(recs).sort_values(["Action", "Optimization Score"], ascending=[False, False]).reset_index(drop=True)
