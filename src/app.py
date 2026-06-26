"""
Parking Hotspot Intelligence Dashboard
A command-center style dashboard for traffic enforcement teams to
identify illegal parking hotspots, quantify their congestion impact,
and get actionable enforcement recommendations.

Run with: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from data_processing import load_and_process
from hotspot_detection import (
    detect_hotspots,
    compute_cluster_summary,
    compute_time_bucket_breakdown,
    recommend_enforcement,
)
from validation import (
    reordering_evidence,
    road_importance_corroboration,
    concentration_stat,
    interpret_reordering,
    controlled_reordering_demo,
)
from persistence import analyze_persistence
from traffic_validation import correlate_with_traffic, interpret_traffic_corr

st.set_page_config(
    page_title="Parking Congestion Intelligence",
    page_icon=None,
    layout="wide",
)

# ---------------------------------------------------------------
# Command-center styling: dark navy chrome (sidebar + header bar)
# with a clean light main panel so maps and charts stay readable.
# Pure CSS injection -- no logic changes.
# ---------------------------------------------------------------
st.markdown("""
<style>
    /* ---- import a clean professional font ---- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ================================================================
       THEME TOKENS
       Light: soft neutral background, dark text
       Dark:  inherit Streamlit's dark background, light text
       The sidebar is always dark navy — it's intentional branding and
       already has light text locked in, so it needs no token switching.
    ================================================================ */
    :root {
        --bg-main:        #EEF1F5;
        --text-heading:   #0E1726;
        --text-subhead:   #16243A;
        --text-muted:     #64748B;
        --card-bg:        #FFFFFF;
        --card-border:    #DDE3EC;
        --divider:        rgba(0, 0, 0, 0.12);
        --metric-value:   #0E1726;
    }

    @media (prefers-color-scheme: dark) {
        :root {
            --bg-main:       transparent;
            --text-heading:  #E8EDF5;
            --text-subhead:  #C9D4E3;
            --text-muted:    #94A3B8;
            --card-bg:       rgba(255, 255, 255, 0.06);
            --card-border:   rgba(255, 255, 255, 0.12);
            --divider:       rgba(255, 255, 255, 0.12);
            --metric-value:  #E8EDF5;
        }
    }

    /* Streamlit also sets a data-theme attribute we can hook into,
       which is more reliable than prefers-color-scheme when the user
       overrides the theme inside the app settings. */
    [data-theme="dark"] {
        --bg-main:       transparent;
        --text-heading:  #E8EDF5;
        --text-subhead:  #C9D4E3;
        --text-muted:    #94A3B8;
        --card-bg:       rgba(255, 255, 255, 0.06);
        --card-border:   rgba(255, 255, 255, 0.12);
        --divider:       rgba(255, 255, 255, 0.12);
        --metric-value:  #E8EDF5;
    }

    /* ---- main app background ---- */
    .stApp { background-color: var(--bg-main); }
    .block-container { padding-top: 1rem; padding-bottom: 3rem; max-width: 1400px; }

    /* ---- dark navy sidebar (always dark — intentional branding) ---- */
    section[data-testid="stSidebar"] {
        background-color: #0E1726;
        border-right: 1px solid #1E2A3D;
    }
    section[data-testid="stSidebar"] * { color: #C9D4E3 !important; }
    section[data-testid="stSidebar"] label { color: #8FA0B5 !important; font-weight: 500; }
    section[data-testid="stSidebar"] input {
        background-color: #1A2638 !important;
        color: #FFFFFF !important;
        border: 1px solid #2C3B52 !important;
        border-radius: 6px !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 { color: #FFFFFF !important; }
    /* slider accent */
    section[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
        background-color: #3B82F6 !important;
    }

    /* ---- metric cards: themed card with blue top accent ---- */
    div[data-testid="stMetric"] {
        background: var(--card-bg);
        border: 1px solid var(--card-border);
        border-top: 3px solid #2563EB;
        border-radius: 10px;
        padding: 18px 20px;
        box-shadow: 0 1px 3px rgba(16,23,38,0.06);
    }
    div[data-testid="stMetric"] label { color: var(--text-muted) !important; font-weight: 500; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: var(--metric-value) !important; font-weight: 700;
    }

    /* ---- headings ---- */
    h1 { font-weight: 800 !important; color: var(--text-heading) !important; letter-spacing: -0.5px; }
    h2, h3 { font-weight: 700 !important; color: var(--text-subhead) !important; }

    /* ---- section dividers ---- */
    hr { border-color: var(--divider); }

    /* ---- dataframes: rounded, bordered ---- */
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--card-border); border-radius: 10px; overflow: hidden;
    }

    /* ---- the custom header bar ---- */
    .cc-header {
        background: linear-gradient(90deg, #0E1726 0%, #15233C 100%);
        border-radius: 12px;
        padding: 24px 28px;
        margin-bottom: 22px;
        margin-top: 30px;

        display: flex;
        align-items: flex-start;   /* changed */
        gap: 16px;

        box-shadow: 0 2px 8px rgba(14,23,38,0.18);
    }
    .cc-badge {
        width: 46px; height: 46px; border-radius: 10px;
        background: #2563EB; display: flex; align-items: center;
        justify-content: center; font-size: 24px; flex-shrink: 0;
    }
    .cc-title {
        color: #FFFFFF;
        font-size: 30px;
        font-weight: 800;
        line-height: 1.3;
        letter-spacing: -0.5px;
        margin: 0;
        padding: 0;
    }
    .cc-sub { color: #93A4BC; font-size: 13.5px; margin: 2px 0 0 0; }
    .cc-live {
        margin-left: auto; color: #4ADE80; font-size: 12px; font-weight: 600;
        display: flex; align-items: center; gap: 6px; white-space: nowrap;
    }
    .cc-content {
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .cc-dot { width: 8px; height: 8px; border-radius: 50%; background: #4ADE80; box-shadow: 0 0 8px #4ADE80; }
    /* ===== File uploader matches sidebar ===== */

section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background-color: #0E1726 !important;
    border: 1px solid #2C3B52 !important;
    border-radius: 10px !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background-color: #1A2638 !important;
    border: 2px dashed #3B82F6 !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
    color: #C9D4E3 !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
    background-color: #2563EB !important;
    color: white !important;
    border: none !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="cc-header">
    <div class="cc-badge">🅿️</div>
    <div>
        <div class="cc-content">
            <div class="cc-title">Parking-Induced Congestion Intelligence</div>
            <div class="cc-sub">
                AI-driven hotspot detection &amp; traffic-impact quantification for targeted enforcement &middot; Bengaluru Traffic Police
            </div>
        </div>
    </div>
    <div class="cc-live"><span class="cc-dot"></span>OPERATIONAL</div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------
# Sidebar: file uploader (works on Streamlit Cloud) + optional local
# path as a fallback for local / self-hosted runs.
st.sidebar.markdown("### 📂 Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload parking_data.csv",
    type=["csv"],
    help=(
        "Upload the hackathon CSV directly from your machine. "
        "The file is processed in memory and never stored on the server."
    ),
)

DATA_PATH = st.sidebar.text_input(
    "…or enter a local file path",
    value="",
    placeholder="data/parking_data.csv",
    help=(
        "Leave blank when using the uploader above. "
        "On a local / server deployment you can type the path here instead."
    ),
)

st.sidebar.markdown("---")

eps_km = st.sidebar.slider(
    "Hotspot cluster radius (km)", 0.05, 1.0, 0.15, 0.05,
    help=(
        "Maximum distance between violations to be considered the same "
        "hotspot. If your top hotspot covers an implausibly large area "
        "or violation count, lower this value -- DBSCAN can 'chain' "
        "through a string of nearby points and merge what should be "
        "separate hotspots into one."
    )
)
min_samples = st.sidebar.slider(
    "Minimum violations to form a hotspot", 5, 50, 15, 5,
    help="A cluster needs at least this many violations to be flagged"
)
top_n = st.sidebar.slider("Number of hotspots to rank", 5, 30, 10, 1)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Note on methodology**\n\n"
    "This dataset does not include a direct traffic-speed or congestion "
    "measurement. The Impact Score below is a transparent proxy: "
    "violation density x severity weight x road-importance factor. "
    "See the approach document for full methodology."
)

st.sidebar.markdown("---")
traffic_api_key = st.sidebar.text_input(
    "TomTom traffic API key (optional)",
    value="",
    type="password",
    help=(
        "Leave blank to validate the Impact Score against an offline "
        "road-importance proxy. Paste a TomTom Traffic Flow API key to "
        "validate against REAL live congestion (free-flow vs current "
        "speed) at each hotspot instead. Requires internet access."
    ),
)


# ---------------------------------------------------------------
# Resolve what data source to use
# Priority: uploaded file > typed path > sample fallback
# ---------------------------------------------------------------
_sample = os.path.join(
    os.path.dirname(__file__), "..", "data", "sample_parking_data.csv"
)


def _usable_path(path):
    """True if path string points to a non-trivially-sized file."""
    try:
        return bool(path) and os.path.exists(path) and os.path.getsize(path) > 100
    except OSError:
        return False


# Determine the data source: uploaded file object, local path, or sample.
if uploaded_file is not None:
    _data_source = uploaded_file          # file-like object
    _source_label = uploaded_file.name
elif _usable_path(DATA_PATH):
    _data_source = DATA_PATH              # local path string
    _source_label = DATA_PATH
elif _usable_path(_sample):
    _data_source = _sample
    _source_label = "bundled sample"
    st.warning(
        "No dataset uploaded and no local path provided. "
        "Using the **bundled sample dataset** so you can explore the app. "
        "Upload `parking_data.csv` via the sidebar for full results."
    )
else:
    st.error(
        "No dataset found. Please either:\n"
        "- Upload `parking_data.csv` via the sidebar file uploader, or\n"
        "- Enter the path to the CSV in the text field below the uploader."
    )
    st.stop()
    _data_source = None   # unreachable; silences type-checkers
    _source_label = ""


# ---------------------------------------------------------------
# Caching helpers
# ---------------------------------------------------------------
# When the source is an uploaded file we cache on the file name + size
# rather than the object itself (which isn't hashable by default).
def _cache_key(source):
    if hasattr(source, "name"):          # UploadedFile
        return f"upload::{source.name}::{source.size}"
    return source                        # path string


@st.cache_data(show_spinner=False)
def get_processed_data(cache_key, source):
    # If source is an UploadedFile, reset its read-pointer before passing
    # to pandas (Streamlit may have already read it for the cache key check).
    if hasattr(source, "seek"):
        source.seek(0)
    return load_and_process(source)


@st.cache_data(show_spinner="Detecting hotspots...")
def get_clustered(cache_key, source, eps_km, min_samples):
    """Load + cluster + summarise, cached on (source identity, eps, min_samples).
    Because this is cached, moving a slider only re-runs when the
    parameters actually change, and repeated views are instant -- the
    298k-row clustering does not re-run on every interaction."""
    if hasattr(source, "seek"):
        source.seek(0)
    df = get_processed_data(cache_key, source)
    df_clustered = detect_hotspots(df, eps_km=eps_km, min_samples=min_samples)
    summary = compute_cluster_summary(df_clustered)
    return df, df_clustered, summary


@st.cache_data(show_spinner="Analyzing hotspot persistence...")
def get_persistence(cache_key, source, eps_km, min_samples, top_n, max_km):
    """Cached persistence analysis keyed on parameters so it doesn't
    re-run the split-period clustering on every interaction."""
    if hasattr(source, "seek"):
        source.seek(0)
    df_local = get_processed_data(cache_key, source)
    return analyze_persistence(
        df_local, eps_km=eps_km, min_samples=min_samples, top_n=top_n, max_km=max_km
    )


def _circle_points(lat, lon, radius_km, n=40):
    """Return lat/lon arrays tracing a circle of given radius (km)
    around a centroid, for drawing patrol-zone rings on the map."""
    import numpy as np
    angles = np.linspace(0, 2 * np.pi, n)
    # 1 deg latitude ~= 111 km; longitude scaled by cos(latitude)
    dlat = (radius_km / 111.0) * np.cos(angles)
    dlon = (radius_km / (111.0 * np.cos(np.radians(lat)))) * np.sin(angles)
    return (lat + dlat).tolist(), (lon + dlon).tolist()


_ck = _cache_key(_data_source)

try:
    df, df_clustered, summary = get_clustered(_ck, _data_source, eps_km, min_samples)
except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError) as e:
    # Last-resort guard: if the chosen source turns out to be unreadable,
    # try the sample before giving up.
    if _data_source != _sample and _usable_path(_sample):
        st.warning(
            f"Could not read '{_source_label}' ({type(e).__name__}). "
            f"Falling back to the bundled sample dataset."
        )
        _data_source = _sample
        _source_label = "bundled sample"
        _ck = _cache_key(_data_source)
        df, df_clustered, summary = get_clustered(_ck, _data_source, eps_km, min_samples)
    else:
        st.error(f"Could not read dataset '{_source_label}': {type(e).__name__}: {e}")
        st.stop()

n_clusters = len(summary)
n_noise = (df_clustered["cluster_id"] == -1).sum()

breakdown = compute_time_bucket_breakdown(
    df_clustered, summary["cluster_id"].head(top_n).tolist()
)
recommendations = recommend_enforcement(summary, breakdown, top_n=top_n)

# ---------------------------------------------------------------
# Validation + concentration (computed once, used in several places)
# ---------------------------------------------------------------
conc = concentration_stat(df_clustered, summary, top_n=min(5, n_clusters))
reorder = reordering_evidence(summary)
road_corr = road_importance_corroboration(summary)

# ---------------------------------------------------------------
# Top-level metrics
# ---------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total violations analyzed", f"{len(df):,}")
col2.metric("Hotspots detected", n_clusters)
col3.metric("Highest impact score", f"{summary['impact_score'].max():.0f} / 100")
col4.metric(
    f"Top {conc['top_n']} hotspots = % of all violations",
    f"{conc['pct_captured']:.0f}%",
    help=(
        "The core argument for targeted enforcement: a small number of "
        "hotspots account for a large share of all violations, so "
        "concentrating patrols there is far more efficient than blanket "
        "patrolling."
    ),
)

max_radius = summary["approx_radius_km"].max()
if max_radius > 2.0:
    st.warning(
        f"The largest hotspot spans roughly {max_radius:.1f} km, which is "
        f"too big to be a single enforceable hotspot. This usually means "
        f"DBSCAN has 'chained' through closely-spaced points and merged "
        f"separate areas. Try lowering 'Hotspot cluster radius' in the "
        f"sidebar until top hotspots are tight (under ~1 km)."
    )

st.markdown("---")

# ---------------------------------------------------------------
# Map + ranking side by side
# ---------------------------------------------------------------
map_col, rank_col = st.columns([3, 2])

with map_col:
    st.subheader("Hotspot map")
    st.caption(
        "OpenStreetMap (Leaflet) view of detected hotspots. Marker colour "
        "encodes rank by Impact Score: red = highest-impact hotspot, "
        "orange = top 3, yellow = remaining. Click a marker for details. "
        "The shaded ring is the approximate enforceable patrol radius."
    )
    map_df = summary.head(top_n).copy().reset_index(drop=True)

    # Attach recommended patrol units to each hotspot for the popup.
    rec_lookup = recommendations.set_index("cluster_id")["recommended_patrol_units"]
    map_df["patrol_units"] = map_df["cluster_id"].map(rec_lookup).fillna(0).astype(int)

    # Center on the mean of the hotspots (falls back to Bengaluru center).
    center_lat = float(map_df["centroid_lat"].mean()) if len(map_df) else 12.9716
    center_lon = float(map_df["centroid_lon"].mean()) if len(map_df) else 77.5946

    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=11,
        tiles="OpenStreetMap",
    )

    # Color-coded ranked pin icons, matching the ranked scheme:
    # red = #1, orange = top 3, yellow = rest.
    base = "https://raw.githubusercontent.com/pointhi/leaflet-color-markers/master/img/"
    shadow = "https://unpkg.com/leaflet@1.9.4/dist/images/marker-shadow.png"

    def ranked_icon(rank):
        if rank == 0:
            color = "marker-icon-red.png"
        elif rank < 3:
            color = "marker-icon-orange.png"
        else:
            color = "marker-icon-yellow.png"
        return folium.CustomIcon(
            icon_image=base + color,
            shadow_image=shadow,
            icon_size=(25, 41),
            icon_anchor=(12, 41),
            popup_anchor=(1, -34),
        )

    for rank, row in map_df.iterrows():
        # Patrol-radius ring around the hotspot (capped so a chained
        # cluster doesn't dominate the view).
        radius_km = max(0.2, float(row.get("approx_radius_km", 0.2) or 0.2))
        radius_km = min(radius_km, 2.0)
        ring_color = "#D32F2F" if rank == 0 else ("#F57C00" if rank < 3 else "#FBC02D")
        folium.Circle(
            location=[row["centroid_lat"], row["centroid_lon"]],
            radius=radius_km * 1000,  # folium expects metres
            color=ring_color,
            weight=1,
            fill=True,
            fill_opacity=0.12,
        ).add_to(fmap)

        popup_html = (
            f"<strong>{row['top_junction']}</strong><br>"
            f"Rank: #{rank + 1}<br>"
            f"Impact score: {row['impact_score']:.1f} / 100<br>"
            f"Violations: {int(row['violation_count']):,}<br>"
            f"Recommended patrol units: {int(row['patrol_units'])}"
        )
        folium.Marker(
            location=[row["centroid_lat"], row["centroid_lon"]],
            icon=ranked_icon(rank),
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=row["top_junction"],
        ).add_to(fmap)

    st_folium(fmap, use_container_width=True, height=520, returned_objects=[])

with rank_col:
    st.subheader("Top hotspots by impact")
    chart_df = summary.head(top_n).sort_values("impact_score").copy()
    # Guard against any duplicate junction labels collapsing onto the
    # same y-category (which would overlap two bars). Make labels unique.
    if chart_df["top_junction"].duplicated().any():
        seen = {}
        labels = []
        for name in chart_df["top_junction"]:
            if name in seen:
                seen[name] += 1
                labels.append(f"{name} ({seen[name]})")
            else:
                seen[name] = 1
                labels.append(name)
        chart_df["chart_label"] = labels
    else:
        chart_df["chart_label"] = chart_df["top_junction"]

    fig2 = go.Figure(go.Bar(
        x=chart_df["impact_score"],
        y=chart_df["chart_label"],
        orientation="h",
        marker_color=chart_df["impact_score"],
        marker_colorscale="OrRd",
    ))
    fig2.update_layout(
        height=500,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Impact score",
        xaxis_range=[0, 100],
        yaxis_title=None,
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#16243A"),
    )
    st.plotly_chart(fig2, use_container_width=True)

st.markdown("---")

# ---------------------------------------------------------------
# Time-of-day pattern for selected hotspot
# ---------------------------------------------------------------
st.subheader("Time-of-day violation logging pattern")
st.caption(
    "Caveat: the dataset's only timestamp is 'created_datetime', which "
    "likely reflects when a violation was entered into the system "
    "(often in batches) rather than precisely when it occurred on the "
    "street. Treat this chart as indicative, not a precise enforcement "
    "schedule -- see approach.md for the full discussion."
)
selected_junction = st.selectbox(
    "Select a hotspot to inspect",
    options=summary.head(top_n)["top_junction"].tolist(),
)
selected_row = summary[summary["top_junction"] == selected_junction].iloc[0]
selected_cid = selected_row["cluster_id"]

if selected_cid in breakdown.index:
    time_order = ["morning_peak", "midday", "evening_peak", "night", "late_night"]
    time_data = breakdown.loc[selected_cid].reindex(time_order, fill_value=0)
    fig3 = px.bar(
        x=time_data.index,
        y=time_data.values,
        labels={"x": "Time of day", "y": "Violation count"},
        template="plotly_white",
    )
    fig3.update_traces(marker_color="#2563EB")
    fig3.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#16243A"),
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig3, use_container_width=True)

st.markdown("---")

# ---------------------------------------------------------------
# Enforcement recommendations table
# ---------------------------------------------------------------
st.subheader("Enforcement recommendations")
st.caption(
    "Patrol allocation (where to deploy) is driven by the Impact Score, "
    "tiered relative to the top hotspot so the deployment always spreads "
    "across the ranked list: >=90% of the top score -> 3 units (Critical), "
    "75-90% -> 2 (High), 60-75% -> 1 (Moderate), below -> monitor only. "
    "The 'busiest_time' column (when to deploy) is based on created_datetime "
    "and should be treated as indicative only, given the data-entry timing "
    "caveat noted above. The violation_share_pct column lets an officer "
    "cross-check each hotspot's share of total violations."
)


def highlight_impact(val):
    if val > 70:
        return "color: #D85A30; font-weight: 600"
    elif val > 40:
        return "color: #BA7517; font-weight: 600"
    return "color: #639922; font-weight: 600"


display_recs = recommendations.copy()
styled = display_recs.style.map(
    highlight_impact, subset=["impact_score"]
)
st.dataframe(styled, use_container_width=True, hide_index=True)

csv = recommendations.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download recommendations as CSV",
    data=csv,
    file_name="enforcement_recommendations.csv",
    mime="text/csv",
)

st.markdown("---")

# ---------------------------------------------------------------
# Hotspot persistence over time
# ---------------------------------------------------------------
st.subheader("Do hotspots stay hot? (Persistence over time)")
st.caption(
    "We split the historical data into an earlier and a later period, "
    "detect hotspots independently in each, and check whether the "
    "earlier hotspots are still hotspots later. High persistence means "
    "these are durable, plannable enforcement locations -- not one-off "
    "noise. This also demonstrates the rolling-window approach using "
    "only the historical data provided."
)

persistence = get_persistence(
    _ck, _data_source, eps_km, max(5, min_samples - 5), top_n, 0.75
)

if "error" in persistence:
    st.info(f"Persistence analysis unavailable: {persistence['error']}")
else:
    pc1, pc2, pc3 = st.columns(3)
    pc1.metric(
        "Hotspot persistence rate",
        f"{persistence['persistence_rate']:.0f}%",
        help=(
            f"{persistence['n_persistent']} of {persistence['n_checked']} "
            f"early-period hotspots were still hotspots in the later period "
            f"(within 0.75 km)."
        ),
    )
    pc2.metric("Split date", persistence["split_date"])
    pc3.metric(
        "Periods compared",
        f"{persistence['early_count']:,} vs {persistence['late_count']:,}",
        help="Violations in the early vs late period.",
    )
    st.dataframe(
        persistence["matches"],
        use_container_width=True,
        hide_index=True,
    )

st.markdown("---")

# ---------------------------------------------------------------
# Impact Score validation
# ---------------------------------------------------------------
st.subheader("Impact Score validation")
st.caption(
    "Because the Impact Score is a proxy (no direct congestion ground "
    "truth in the data), we test whether it actually adds information "
    "over a naive sort-by-violation-count, and whether high-impact "
    "hotspots really concentrate on major roads."
)

vc1, vc2, vc3 = st.columns(3)
vc1.metric(
    "Rank correlation vs raw count",
    f"{reorder['spearman_vs_count']}",
    help=(
        "Spearman correlation between the Impact-Score ranking and a "
        "naive sort-by-count. 1.0 means severity is near-uniform on this "
        "data so the score tracks count; below 1.0 means the weighting "
        "reorders hotspots."
    ),
)
vc2.metric(
    "Top hotspots on major roads",
    f"{road_corr['share_top_hotspots_on_major_roads']:.0f}%",
    help="Share of top-quartile-impact hotspots that sit mostly on main roads.",
)
vc3.metric(
    "Impact vs road-importance",
    f"{road_corr['impact_vs_road_importance']}",
    help=(
        "Independent check: rank correlation between Impact Score and a "
        "road-importance index built from violation type/location "
        "(not from the count)."
    ),
)

st.markdown(f"**Interpretation.** {interpret_reordering(reorder, road_corr)}")

st.markdown(
    "**Controlled demonstration** — the score correctly promotes a smaller "
    "but higher-severity main-road hotspot above a larger low-severity one "
    "whenever severity actually differs:"
)
st.dataframe(
    controlled_reordering_demo(),
    use_container_width=True,
    hide_index=True,
)

st.markdown("---")

# ---------------------------------------------------------------
# Traffic-flow validation (the core PS question)
# ---------------------------------------------------------------
st.subheader("Traffic-flow validation")
st.caption(
    "The problem statement asks us to quantify parking's impact on "
    "traffic flow. The Impact Score is violation-derived, so here we "
    "correlate our hotspot ranking against an external traffic signal -- "
    "either live congestion data (if a TomTom key is provided in the "
    "sidebar) or an offline road-importance proxy -- to test whether "
    "high-impact hotspots really sit on high-traffic roads."
)

with st.spinner("Correlating hotspots with the external traffic signal..."):
    traffic = correlate_with_traffic(
        summary, api_key=traffic_api_key or None, top_n=top_n
    )

tmode = "LIVE traffic data" if traffic["mode"] == "live" else "Offline proxy"
tc1, tc2, tc3 = st.columns(3)
tc1.metric("Validation mode", tmode)
tc2.metric(
    "Impact vs traffic signal",
    f"{traffic['spearman_impact_vs_traffic']}",
    help=(
        "Spearman rank correlation between the Impact Score and the "
        "external traffic/road signal. Higher = our hotspots track real "
        "road importance / congestion."
    ),
)
tc3.metric(
    "Raw count vs traffic signal",
    f"{traffic['spearman_count_vs_traffic']}",
    help="Baseline: how well a naive violation count tracks the same signal.",
)

st.markdown(f"**Interpretation.** {interpret_traffic_corr(traffic)}")
st.dataframe(
    traffic["comparison_table"],
    use_container_width=True,
    hide_index=True,
)
if traffic["mode"] == "offline":
    st.info(
        "Currently in offline mode. Paste a TomTom Traffic Flow API key in "
        "the sidebar (and ensure internet access) to replace the proxy with "
        "real free-flow-vs-current speed at each hotspot -- the correlation "
        "then becomes direct evidence of impact on traffic flow."
    )

if traffic["mode"] == "live" and traffic.get("debug"):
    with st.expander("Live API diagnostics (why some calls returned no data)"):
        for msg in traffic["debug"]:
            st.code(msg)
        st.caption(
            "Common causes: the key isn't activated yet (wait a few minutes "
            "after creating it), the key lacks the Traffic Flow API product, "
            "a firewall is blocking api.tomtom.com, or the free-tier rate "
            "limit was hit. TomTom returns HTTP 403 for key/permission "
            "issues and 429 for rate limits."
        )

st.markdown("---")

st.caption(
    "Built for Gridlock Hackathon 2.0 -- Round 2 Prototype Phase. "
    "Impact scoring methodology and limitations documented in approach.md."
)