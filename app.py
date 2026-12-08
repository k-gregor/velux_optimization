from pathlib import Path

import streamlit as st
import toml
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import generic_optimization as go
from optimization import InfeasibleConstraintsError
import multilevel_plot as mp

# Start with:
# conda activate velux_opt && streamlit run app.py

# Branding: colours and fonts are in .streamlit/config.toml, the rest in branding/ (see branding/README.md)
APP_DIR = Path(__file__).parent
BRANDING = toml.load(APP_DIR / "branding" / "branding.toml")
CSS = (APP_DIR / "branding" / "style.css").read_text()


def branding_image(value):
    """A path relative to the app folder becomes an absolute one; anything else (an emoji) stays."""
    return str(APP_DIR / value) if value and (APP_DIR / value).is_file() else value or None


st.set_page_config(page_title=BRANDING["title"], page_icon=branding_image(BRANDING.get("page_icon")), layout="wide")
st.html(f"<style>{CSS}</style>")
# Logo next to the title rather than with st.logo, which Streamlit limits to 32 px height in the top bar.
if BRANDING.get("logo"):
    logo_width = BRANDING.get("logo_width", 120)
    logo_col, title_col = st.columns([logo_width, 1000], vertical_alignment="center")
    logo_col.image(branding_image(BRANDING["logo"]), width=logo_width)
    title_col.title(BRANDING["title"])
else:
    st.title(BRANDING["title"])

st.markdown(
    "Upload a CSV in long format: one row per **grid cell × climate scenario × ecosystem service**, "
    "with the coordinates, a scenario column, an ecosystem-service column and one column per management option. "
    "For global constraints, also add a column with the area of each cell."
)

st.markdown("Example (column names are arbitrary, you map them below; lower values are not better, higher is always better):")
st.code(
    "Lon;Lat;ssp;variable;spbau_manbau;spbau_shortrot;tobd_manbau\n"
    "-8.75;42.75;ssp126;cpool;9.24;9.24;9.24\n"
    "-8.75;42.75;ssp126;shannon;1.10;0.95;1.32\n"
    "-8.75;42.75;ssp585;cpool;8.90;8.71;9.01\n"
    "-8.75;42.75;ssp585;shannon;1.05;0.90;1.28\n"
    "-8.25;42.25;ssp126;cpool;16.93;16.64;17.31\n"
    "...",
    language="text",
)
st.caption("Every grid cell needs one row for each combination of climate scenario and ecosystem service. "
           "Your data does **not** need to be normalized: for each cell, scenario and service the values are "
           "automatically rescaled across the management columns to 0 (worst) – 1 (best). "
           "Already normalized data works too.")

uploaded = st.file_uploader("Data file (csv, ';' / ',' / tab separated)", type=["csv", "txt", "gz"])
if uploaded is None:
    st.stop()


@st.cache_data
def load(file):
    return go.read_table(file)


df = load(uploaded)
st.caption(f"{len(df):,} rows, {len(df.columns)} columns")
with st.expander("Preview"):
    st.dataframe(df.head(20))

# ---- column mapping ----
cols = list(df.columns)


def pick(label, candidates):
    guess = go.guess_column(cols, candidates)
    return st.selectbox(label, cols, index=cols.index(guess) if guess is not None else 0)


c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    lon_col = pick("Longitude column", ["lon", "longitude", "x"])
with c2:
    lat_col = pick("Latitude column", ["lat", "latitude", "y"])
with c3:
    scen_col = pick("Climate scenario column", ["scenario", "ssp", "rcp", "climate"])
with c4:
    es_col = pick("Ecosystem service column", ["es", "ecoservice", "variable", "service"])
used = {lon_col, lat_col, scen_col, es_col}
with c5:
    area_options = [None] + [c for c in cols if c not in used and pd.api.types.is_numeric_dtype(df[c])]
    area_guess = next((c for c in area_options[1:] if "area" in str(c).lower()), None)
    area_col = st.selectbox("Area column (for global constraints)", area_options,
                            index=area_options.index(area_guess),
                            format_func=lambda c: "none" if c is None else c)

remaining = [c for c in cols if c not in used and c != area_col]
numeric_remaining = [c for c in remaining if pd.api.types.is_numeric_dtype(df[c])]
managements = st.multiselect("Management columns", remaining, default=numeric_remaining, key="managements")


def management_chip_css(managements):
    """Colours the selected chips like the pie slices: the n-th selected column gets the n-th chart colour."""
    rules = []
    for i, rgba in enumerate(mp.default_colors(managements, st.get_option("theme.chartCategoricalColors")).values()):
        r, g, b = rgba[:3]
        text = "#000000" if 0.299 * r + 0.587 * g + 0.114 * b > 150 else "#FFFFFF"  # readable on light and dark colours
        # Chips are BaseWeb tags up to Streamlit 1.5x and carry data-tag-index in newer versions; match both.
        rules.append(f'.st-key-managements [data-baseweb="tag"]:nth-child({i + 1}), '
                     f'.st-key-managements [data-tag-index="{i}"] '
                     f'{{ background-color: rgb({r},{g},{b}) !important; color: {text} !important; }}')
    return "\n".join(rules)


st.html(f"<style>{management_chip_css(managements)}</style>")
if len(managements) < 2 or len(used) < 4:
    st.info("Select distinct columns for the four roles and at least two management columns.")
    st.stop()

# ---- selections ----
all_scenarios = sorted(df[scen_col].astype(str).unique())
all_es = sorted(df[es_col].astype(str).unique())

@st.cache_data
def area_totals(data, lon, lat, scenario, es, managements, es_name, area):
    return go.prepare_area_totals(data, lon, lat, scenario, es, managements, es_name, area)


def add_global_constraint():
    st.session_state.gc_next_id = st.session_state.get("gc_next_id", 0) + 1
    st.session_state.gc_ids = st.session_state.get("gc_ids", []) + [st.session_state.gc_next_id]


def remove_global_constraint(constraint_id):
    st.session_state.gc_ids = [i for i in st.session_state.gc_ids if i != constraint_id]


def global_constraint_rows(scenarios):
    """One row (service, >= or <=, value) per constraint, added with the plus button."""
    st.subheader("Global constraints")
    st.caption("Limits on the area-weighted total over **all** grid cells (sum of area × raw, not normalized, value), "
               "which must hold in every selected scenario. The total is in units of the data times units of the area "
               "column. With global constraints, all cells are optimized together.")
    rows = []
    for constraint_id in st.session_state.get("gc_ids", []):
        r1, r2, r3, r4 = st.columns([3, 1, 3, 1], vertical_alignment="bottom")
        with r1:
            harvest_guess = next((i for i, e in enumerate(all_es) if "harvest" in e.lower()), 0)
            es_name = st.selectbox("Service", all_es, index=harvest_guess, key=f"gc_es_{constraint_id}")
        with r2:
            sense = st.selectbox("Type", [">=", "<="], key=f"gc_sense_{constraint_id}")
        with r3:
            value = st.number_input("Total", value=None, format="%.6g", key=f"gc_value_{constraint_id}",
                                    placeholder="e.g. 1.5e11")
        with r4:
            st.button("Remove", key=f"gc_remove_{constraint_id}", on_click=remove_global_constraint,
                      args=(constraint_id,))
        if area_col is not None and scenarios:
            totals = area_totals(df, lon_col, lat_col, scen_col, es_col, managements, es_name, area_col)
            present = [s for s in scenarios if s in totals.index.get_level_values("scenario")]
            st.caption(f"Possible totals of '{es_name}' (all cells): " + "; ".join(
                f"{s}: {low:.4g} to {high:.4g}" for s, (low, high) in go.total_range(totals, present).items()))
        rows.append((es_name, sense, value))
    st.button("➕ Add constraint", on_click=add_global_constraint)
    if rows and area_col is None:
        st.warning("Select an area column above to use global constraints.")
    return rows


# A fragment keeps widget changes cheap: only the settings are rerun, not the whole page with the map.
@st.fragment
def settings_panel():
    st.subheader("Climate scenarios")
    scenarios = st.multiselect("Scenarios to be robust against", all_scenarios, default=all_scenarios)

    st.subheader("Ecosystem service weights")
    weight_cols = st.columns(min(len(all_es), 5))
    weights, lower_better = {}, []
    for i, e in enumerate(all_es):
        with weight_cols[i % len(weight_cols)]:
            weights[e] = st.slider(e, 0, 5, 3, key=f"w_{e}")
            if st.checkbox("lower is better", key=f"lb_{e}"):
                lower_better.append(e)

    global_rows = global_constraint_rows(scenarios)

    if st.button("Start optimization", type="primary"):
        st.session_state.run_requested = True
        st.rerun()  # rerun the whole page, not only this fragment
    return scenarios, weights, lower_better, global_rows


scenarios, weights, lower_better, global_rows = settings_panel()
start = st.session_state.pop("run_requested", False)

radar = st.checkbox("Overlay ecosystem service scores (radar outline)", value=True)

# everything that influences the result; used to tell whether the displayed result is still up to date
settings = dict(file=uploaded.name, size=uploaded.size, cols=(lon_col, lat_col, scen_col, es_col),
                managements=managements, scenarios=scenarios, weights=weights, lower_better=lower_better,
                global_constraints=global_rows, area=area_col)

if start:
    es_used = [e for e in all_es if weights[e] > 0]
    if not scenarios or not es_used:
        st.error("Select at least one scenario and give at least one ecosystem service a weight > 0.")
        st.stop()
    prepared = go.prepare_data(df, lon_col, lat_col, scen_col, es_col, managements, lower_is_better=lower_better)
    prepared, n_dropped = go.drop_incomplete_cells(prepared, scenarios, es_used)
    if n_dropped:
        st.warning(f"{n_dropped} grid cells lack some selected scenario/service combination and were skipped.")
    if prepared.empty:
        st.error("No complete grid cells left.")
        st.stop()

    global_constraints = []
    if global_rows:
        if area_col is None:
            st.error("Global constraints need an area column.")
            st.stop()
        if any(value is None for _, _, value in global_rows):
            st.error("Enter a total for every global constraint or remove it.")
            st.stop()
        n_before = prepared["unit"].nunique()
        for es_name, sense, value in global_rows:
            totals = area_totals(df, lon_col, lat_col, scen_col, es_col, managements, es_name, area_col)
            totals = totals[totals.index.get_level_values("scenario").isin(scenarios)]
            counts = totals.groupby("unit").size()
            prepared = prepared[prepared["unit"].isin(counts.index[counts == len(scenarios)])]
            global_constraints.append(dict(es=es_name, totals=totals, sense=sense, value=value))
        n_missing = n_before - prepared["unit"].nunique()
        if n_missing:
            st.warning(f"{n_missing} grid cells lack data for a global constraint and were skipped.")
        if prepared.empty:
            st.error("No grid cells with data for the global constraints left.")
            st.stop()

    bar = st.progress(0.0, text="Optimizing grid cells...")
    try:
        cells = go.run_optimization(prepared, managements, scenarios, {e: weights[e] for e in es_used},
                                    progress=lambda f: bar.progress(f, text="Optimizing grid cells..."),
                                    global_constraints=global_constraints)
    except InfeasibleConstraintsError as err:
        bar.empty()
        hint = ""
        for c in global_constraints:
            used_totals = c["totals"][c["totals"].index.get_level_values("unit").isin(prepared["unit"])]
            hint += f"\n\n'{c['es']}' {c['sense']} {c['value']:.4g}; possible on its own at most within: " + "; ".join(
                f"{s}: {low:.4g} to {high:.4g}" for s, (low, high) in go.total_range(used_totals, scenarios).items())
        st.error(f"The constraints are infeasible ({err}). Relax the constraint values.{hint}")
        st.stop()
    bar.empty()
    achieved = [dict(constraint=f"{c['es']} {c['sense']} {c['value']:.6g}",
                     **{s: f"{v:.6g}" for s, v in totals.items()})
                for c, totals in zip(global_constraints, cells.attrs.get("totals", []))]
    with st.spinner("Assigning regions..."):
        cells = go.assign_regions(cells)
    st.session_state.upload_result = dict(cells=cells, managements=managements, es=es_used, settings=settings,
                                          global_totals=achieved)

res = st.session_state.get("upload_result")
if res is None:
    st.stop()

if res["settings"] != settings:
    st.warning("The settings or the data have changed since this result was computed. "
               "Click \"Start optimization\" to update it.")

cells, managements, es_used = res["cells"], res["managements"], res["es"]
cells = cells.assign(name=cells["lon"].round(2).astype(str) + ", " + cells["lat"].round(2).astype(str))
value_cols = managements + es_used
states = go.aggregate(cells, value_cols, ["country", "state"])
countries = go.aggregate(cells, value_cols, "country")

# pie radius ~ 40% of the median distance to the nearest neighbouring cell (capped for isolated cells)
xy = cells[["lon", "lat"]].to_numpy() * [np.cos(np.deg2rad(cells["lat"].mean())), 1.0]
nn = cKDTree(xy).query(xy, k=2)[0][:, 1] if len(xy) > 1 else np.array([0.5])
radius_km = 0.4 * float(np.median(nn)) * 111

st.subheader("Result")
if res.get("global_totals"):
    st.markdown("**Achieved totals per scenario**")
    st.dataframe(pd.DataFrame(res["global_totals"]), hide_index=True)
st.caption("Zoom out to aggregate: grid cells → states/provinces → countries (mean portfolio of the cells in each region).")
colors = mp.default_colors(managements, st.get_option("theme.chartCategoricalColors"), BRANDING["pie_opacity"])
html = mp.multilevel_html(cells, states, countries, managements, colors, es_used,
                          cell_radius_km=radius_km, show_radar=radar, map_style=BRANDING["map_style"], css=CSS,
                          radar_color=st.get_option("theme.textColor") or "#000000",
                          radar_line_width=BRANDING["radar_line_width"])
components.html(html, height=700)

legend = " &nbsp; ".join(
    f"<span style='color:rgb({c[0]},{c[1]},{c[2]})'>&#9632;</span> {m}" for m, c in colors.items())
st.markdown(legend, unsafe_allow_html=True)

with st.expander("Results table"):
    st.dataframe(cells.drop(columns="name"))
    st.download_button("Download cell results (csv)", cells.drop(columns="name").to_csv(index=False), "optimization_result.csv")
