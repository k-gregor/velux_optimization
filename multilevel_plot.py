"""Pie-chart map with three zoom levels (cells -> states -> countries), switched client side via deck.gl min/max zoom."""
import numpy as np
import pandas as pd
import json

PALETTE = [
    "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
    "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF",
]
MAP_STYLE = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"


def hex_to_rgb(color):
    color = color.lstrip("#")
    if len(color) == 3:
        color = "".join(c * 2 for c in color)
    return [int(color[i:i + 2], 16) for i in (0, 2, 4)]


def default_colors(managements, palette=None, opacity=0.86):
    """RGBA lists (as deck.gl wants them) per management, from a list of hex colours."""
    palette = palette or PALETTE
    return {m: hex_to_rgb(palette[i % len(palette)]) + [round(255 * opacity)] for i, m in enumerate(managements)}


def _pie_polygons(lon, lat, shares, radius_km):
    total = float(np.sum(shares))
    if total <= 0:
        return []
    lon_factor = np.cos(np.deg2rad(lat))
    start, out = 0.0, []
    for share in shares:
        frac = share / total
        if frac <= 0:
            out.append(None)
            continue
        end = start + frac * 360
        angles = np.deg2rad(np.linspace(start, end, max(2, int(frac * 40))))
        pts = [[lon, lat]] + [[lon + radius_km / 111 * np.cos(a) / lon_factor,
                               lat + radius_km / 111 * np.sin(a)] for a in angles] + [[lon, lat]]
        out.append(pts)
        start = end
    return out


def _radar_polygon(lon, lat, values, radius_km):
    lon_factor = np.cos(np.deg2rad(lat))
    angles = np.deg2rad(np.linspace(0, 360, len(values), endpoint=False))
    pts = [[lon + radius_km * v / 111 * np.cos(a) / lon_factor, lat + radius_km * v / 111 * np.sin(a)]
           for v, a in zip(values, angles)]
    return pts + [pts[0]]


def _records_for_level(df, managements, colors, es_list, radius_km, show_radar):
    slices, radars = [], []
    for _, row in df.iterrows():
        shares = row[managements].to_numpy(dtype=float)
        info = f"{row['name']} ({int(row['n_cells'])} cells)" if "n_cells" in row else row["name"]
        for m, share, poly in zip(managements, shares, _pie_polygons(row["lon"], row["lat"], shares, radius_km)):
            if poly is None:
                continue
            slices.append({"polygon": poly, "name": info, "slice": m, "value": f"{share:.1%}", "color": colors[m]})
        if show_radar:
            radars.append({"polygon": _radar_polygon(row["lon"], row["lat"], row[es_list].to_numpy(dtype=float), radius_km),
                           "name": info, "slice": "ES scores (" + ", ".join(es_list) + ")",
                           "value": ", ".join(f"{v:.2f}" for v in row[es_list])})
    return {"slices": slices, "radars": radars}


_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8">
<script src="https://unpkg.com/deck.gl@8.9.35/dist.min.js"></script>
<script src="https://unpkg.com/maplibre-gl@2.4.0/dist/maplibre-gl.js"></script>
<link href="https://unpkg.com/maplibre-gl@2.4.0/dist/maplibre-gl.css" rel="stylesheet"/>
<style>html,body{margin:0;height:100%;} #map{position:absolute;inset:0;}
#zoom{position:absolute;left:8px;bottom:8px;z-index:5;}</style>
<style>__CSS__</style>
</head><body><div id="map"></div><div id="zoom"></div><script>
const LEVELS = __LEVELS__;           // [{name, minZoom, maxZoom, slices, radars}]
const INITIAL = __VIEW__;
const RADAR_COLOR = __RADAR_COLOR__, RADAR_WIDTH = __RADAR_WIDTH__;
function makeLayers(zoom) {
  const layers = [];
  for (const lv of LEVELS) {
    const visible = zoom >= lv.minZoom && zoom < lv.maxZoom;
    if (!visible) continue;
    layers.push(new deck.PolygonLayer({id: 'pie_' + lv.name, data: lv.slices, getPolygon: d => d.polygon,
      getFillColor: d => d.color, pickable: true, autoHighlight: true}));
    if (lv.radars.length) layers.push(new deck.PolygonLayer({id: 'radar_' + lv.name, data: lv.radars,
      getPolygon: d => d.polygon, filled: false, stroked: true, getLineColor: RADAR_COLOR, lineWidthUnits: 'pixels',
      getLineWidth: RADAR_WIDTH, pickable: true}));
  }
  return layers;
}
const zoomLabel = document.getElementById('zoom');
function show(z) { zoomLabel.textContent = 'zoom ' + z.toFixed(1); }
show(INITIAL.zoom);
const d = new deck.DeckGL({
  container: 'map', mapLib: maplibregl,
  mapStyle: __MAP_STYLE__,
  initialViewState: INITIAL, controller: true, layers: makeLayers(INITIAL.zoom),
  onViewStateChange: ({viewState}) => { show(viewState.zoom); d.setProps({layers: makeLayers(viewState.zoom)}); },
  getTooltip: ({object}) => object && (object.name + '\\n' + object.slice + ': ' + object.value),
});
</script></body></html>"""


def multilevel_html(cells, states, countries, managements, colors, es_list, cell_radius_km,
                    show_radar=True, zoom_cells=6.0, zoom_states=4.0, map_style=MAP_STYLE, css="",
                    radar_color="#000000", radar_line_width=1.5):
    """Standalone deck.gl page (for st.components.v1.html). Zoom switching happens in the browser:
    cells at zoom >= zoom_cells, states in [zoom_states, zoom_cells), countries below zoom_states.
    css is added to the page as a style sheet."""
    levels = [
        ("cell", zoom_cells, 30, cells, cell_radius_km),
        ("state", zoom_states, zoom_cells, states, 60),
        ("country", 0, zoom_states, countries, 250),
    ]
    payload = []
    for name, lo, hi, df, radius in levels:
        payload.append({"name": name, "minZoom": lo, "maxZoom": hi,
                        **_records_for_level(df, managements, colors, es_list, radius, show_radar)})
    view = {"latitude": float(cells["lat"].mean()), "longitude": float(cells["lon"].mean()),
            "zoom": zoom_cells + 1, "pitch": 0, "bearing": 0}
    replacements = {"__CSS__": css.replace("</", "<\\/"), "__MAP_STYLE__": json.dumps(map_style),
                    "__RADAR_COLOR__": json.dumps(hex_to_rgb(radar_color)), "__RADAR_WIDTH__": json.dumps(radar_line_width),
                    "__VIEW__": json.dumps(view), "__LEVELS__": json.dumps(payload)}
    html = _HTML
    for key, value in replacements.items():
        html = html.replace(key, value)
    return html
