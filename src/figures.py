"""Generate manuscript Figures 1-8 and Supplementary Figure S1 from repository tables."""
from decimal import Decimal, ROUND_HALF_UP
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch, PathPatch, Rectangle
from matplotlib.path import Path as MPath
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd

from .paths import CHECKPOINT_DIR, FIGURES_DIR, PRIMARY_SEED, PROCESSED_DIR, RAW_DIR, TABLES_DIR

NAVY = "#263F65"
RED = "#BE493D"
TEAL = "#278684"
ORANGE = "#D98735"
GRAY = "#677884"
BLUE = "#5C89A3"


def configure_paper_style():
    plt.rcdefaults()
    mpl.rcParams.update(
        {
            "font.family": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8,
            "mathtext.fontset": "stix",
            "axes.titleweight": "bold",
            "axes.titlesize": 9.2,
            "axes.titlepad": 5,
            "axes.labelsize": 8.2,
            "axes.linewidth": 0.62,
            "axes.labelpad": 3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#1c2025",
            "axes.labelcolor": "#111111",
            "axes.prop_cycle": mpl.cycler(color=[NAVY, RED, TEAL, ORANGE, GRAY, BLUE]),
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "xtick.minor.size": 1.6,
            "ytick.minor.size": 1.6,
            "xtick.major.pad": 2.2,
            "ytick.major.pad": 2.2,
            "legend.frameon": False,
            "legend.fontsize": 6.75,
            "legend.title_fontsize": 7,
            "legend.handlelength": 2.1,
            "legend.handletextpad": 0.48,
            "legend.borderaxespad": 0.38,
            "legend.labelspacing": 0.32,
            "legend.columnspacing": 0.95,
            "legend.borderpad": 0.22,
            "lines.linewidth": 1.28,
            "lines.markersize": 3.7,
            "lines.markeredgewidth": 0.65,
            "axes.axisbelow": True,
            "axes.grid": True,
            "grid.color": "#c2cbd1",
            "grid.alpha": 0.65,
            "grid.linestyle": (0, (2.3, 2.3)),
            "grid.linewidth": 0.38,
            "axes.unicode_minus": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.pad_inches": 0.04,
        }
    )


def _save_pdf(fig, filename: str, tight: bool = True):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    kwargs = {"metadata": {"Title": filename, "CreationDate": None}}
    if tight:
        kwargs["bbox_inches"] = "tight"
    fig.savefig(FIGURES_DIR / filename, **kwargs)
    plt.close(fig)


def plot_gis_figures():
    """Render Figures 2, 3, and 4 (gis-orders-sample, gis-regions, gis-wind, gis-traffic)."""
    from pyproj import Transformer
    from shapely.geometry import Point, box, shape
    from shapely.ops import transform

    gis_dir = RAW_DIR / "gis"
    flow = pd.read_csv(gis_dir / "station_daily.csv")
    audit = pd.read_csv(PROCESSED_DIR / "station_audit.csv")
    st = audit[audit.included].set_index("station_id")
    roads_by_id = flow.drop_duplicates("station_id").set_index("station_id").road
    net = flow.pivot(index="station_id", columns="date", values="net")
    net.columns = pd.to_datetime(net.columns).day
    county = pd.read_csv(gis_dir / "county_coverage.csv", dtype={"fips": str}).set_index("county")
    mand = county.first_mandatory_sep.dropna().astype(int)
    train = county.n_training[county.n_training > 0].sort_values(ascending=False)
    wx = pd.read_csv(gis_dir / "weather_snapshots.csv")
    risk = wx.pivot(index="county", columns="date", values="p34_48")
    risk.columns = pd.to_datetime(risk.columns).day
    proxy = wx.loc[wx.proxy == 1, "county"].unique()
    order_ids = [140199, 140190, 100106, 100080, 100162, 100373, 109953, 150183]

    plt.rcdefaults()
    mpl.rcParams.update(
        {
            "font.family": ["Times New Roman", "DejaVu Serif"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 8.8,
            "axes.linewidth": 0.49,
            "axes.edgecolor": "#9aabb3",
            "savefig.facecolor": "white",
            "lines.solid_capstyle": "round",
            "path.simplify_threshold": 0.04,
        }
    )
    ink, navy, teal, red, gray = "#172431", "#243f65", "#087670", "#b34537", "#52646d"
    land, sea, border = "#faf9f4", "#e9f3f7", "#a3afb1"
    w_pt = 500

    def load_features(path):
        return json.loads(path.read_text(encoding="utf-8"))["features"]

    crs = Transformer.from_crs(4326, 3086, always_xy=True)

    def xy(lon, lat):
        a, b = crs.transform(lon, lat)
        return np.asarray(a) / 1000, np.asarray(b) / 1000

    def project(feat):
        return transform(xy, shape(feat["geometry"]))

    base = load_features(gis_dir / "counties.geojson")
    regions = {f["properties"]["name"]: project(f) for f in base}
    centers = {f["properties"]["name"]: xy(*f["properties"]["anchor"]) for f in base}
    adjacent = [project(f) for f in load_features(gis_dir / "adjacent.geojson")]
    roads = [(f["properties"]["kind"], project(f)) for f in load_features(gis_dir / "roads.geojson")]
    places = {f["properties"]["name"]: xy(*f["geometry"]["coordinates"]) for f in load_features(gis_dir / "places.geojson")}
    station = {i: xy(v.lon, v.lat) for i, v in st.iterrows()}

    def bits(geom):
        return geom.geoms if hasattr(geom, "geoms") else (geom,)

    def make_canvas(height):
        fig = plt.figure(figsize=(w_pt / 72, height / 72))
        page = fig.add_axes([0, 0, 1, 1], xlim=(0, w_pt), ylim=(height, 0), frameon=False)
        page.set_axis_off()
        return fig, page, height

    def extent(loc, w, h):
        x, y = xy(*loc[:2])
        span = loc[2]
        return (x - span / 2, x + span / 2, y - h * span / (2 * w), y + h * span / (2 * w))

    def fill_map(ax, geom, fc, ec, lw, z=1):
        pp = []
        for p in bits(geom):
            if p.geom_type != "Polygon" or p.is_empty:
                continue
            for ring in (p.exterior, *p.interiors):
                pp.append(MPath(np.asarray(ring.coords), closed=True))
        if pp:
            ax.add_patch(PathPatch(MPath.make_compound_path(*pp), fc=fc, ec=ec, lw=lw, joinstyle="round", zorder=z))

    def mapview(fig, h_pt, x, y, w, h, loc, colors=None, land_c=land, sea_c=sea, border_c=border, lw=0.34, streets=False):
        ax = fig.add_axes([x / w_pt, 1 - (y + h) / h_pt, w / w_pt, h / h_pt], facecolor=sea_c)
        left, right, bottom, top = extent(loc, w, h)
        ax.set(xlim=(left, right), ylim=(bottom, top), xticks=[], yticks=[], aspect="equal")
        area = box(left, bottom, right, top)
        if loc[2] > 700:
            for g in adjacent:
                if g.intersects(area):
                    fill_map(ax, g.intersection(area), "#f5f5f2", "#c9d1d1", 0.26, 0.5)
        for k, g in regions.items():
            if g.intersects(area):
                fill_map(ax, g.intersection(area), land_c if colors is None else colors.get(k, land_c), border_c, lw)
        if streets:
            keys_view = loc[1] < 26
            road_specs = [
                ("secondary", "#dcded9", 0.40),
                ("highway", "#909d9f" if keys_view else "#b9c1be", 0.87 if keys_view else 0.58),
                ("freeway", "#87969b", 0.94),
            ]
            for typ, stroke, width in road_specs:
                lines = [
                    np.asarray(line.coords)
                    for kind, g in roads
                    if typ == kind and g.intersects(area)
                    for line in bits(g.intersection(area))
                    if line.geom_type == "LineString" and not line.is_empty
                ]
                ax.add_collection(LineCollection(lines, colors=stroke, lw=width, zorder=2, capstyle="round"))
        return ax

    def panel(ax, k, tx=0.034, ty=0.932):
        ax.text(tx, ty, f"({k})", color="#101c28", fontsize=11, weight="bold", transform=ax.transAxes, ha="left", va="center", zorder=15)

    def marker(ax, pt, fc, sz=31, m="o", ec="white", lw=0.8, z=7):
        ax.scatter(*pt, s=sz, marker=m, c=fc, edgecolors=ec, lw=lw, zorder=z)

    def note(ax, pt, s, off=(0, 0), sz=8.8, c=ink, bold=False, leader=False, align="center", shield=True, shrink=3.3):
        ar = dict(arrowstyle="-", color="#455762", lw=0.58, shrinkA=2.3, shrinkB=shrink) if leader else None
        opts = dict(xytext=off, textcoords="offset points", ha=align, va="center", fontsize=sz, weight="bold" if bold else "normal")
        if shield:
            ax.annotate(s, pt, color="white", zorder=9, arrowprops=ar, path_effects=[pe.Stroke(linewidth=2.1, foreground="white", alpha=0.92)], **opts)
        ax.annotate(s, pt, color=c, zorder=10, arrowprops=None if shield else ar, **opts)

    def water(ax, x, y, s, sz=9, angle=0):
        ax.text(x, y, s, ha="center", va="center", transform=ax.transAxes, fontsize=sz, rotation=angle, style="italic", color="#648496", zorder=3)

    def scale_bar(ax, km, x=0.055, y=0.06):
        l, r = ax.get_xlim()
        b, t = ax.get_ylim()
        xx, yy = l + x * (r - l), b + y * (t - b)
        dh = (r - l) * 2.35 / (ax.get_position().width * w_pt)
        ax.plot([xx, xx, xx + km, xx + km], [yy + dh, yy, yy, yy + dh], lw=0.75, color=ink, zorder=6)
        note(ax, (xx + km / 2, yy), f"{km} km", (0, 7), 7.85, ink)

    def north(ax, h_pt, x=0.938, y=0.85):
        h = ax.get_position().height * h_pt
        ax.text(x, y + 11 / h, "N", ha="center", va="center", transform=ax.transAxes, fontsize=8, weight="bold", color=ink, zorder=8, bbox=dict(boxstyle="square,pad=.12", fc=ax.get_facecolor(), ec="none"))
        ax.annotate("", (x, y + 7 / h), (x, y - 11 / h), xycoords="axes fraction", arrowprops=dict(arrowstyle="-|>", color=ink, lw=0.95, mutation_scale=8.6), zorder=7)

    # Study regions (gis-regions.pdf)
    fig, page, h_pt = make_canvas(252)
    tp, ky = (-82.456, 27.953, 131), (-81.065, 24.91, 204)
    a = mapview(fig, h_pt, 1, 1, 245, 250, (-83.76, 27.895, 819), land_c="#fdfcf8", lw=0.32)
    panel(a, "a", 0.033, 0.954)
    north(a, h_pt, 0.929, 0.824)
    scale_bar(a, 100, 0.066, 0.069)
    water(a, 0.244, 0.46, "Gulf of Mexico", 9.5)
    water(a, 0.935, 0.494, "Atlantic Ocean", 8.6, -73)
    note(a, xy(-81.77, 28.9), "F L O R I D A", sz=8.8, c=gray, bold=True)
    for name, loc, wh, offset, col in [("Tampa", tp, (245, 134), (-49, 6), navy), ("Florida Keys", ky, (245, 110), (-63, 13), teal)]:
        l, r, b_y, t_y = extent(loc, *wh)
        a.add_patch(Rectangle((l, b_y), r - l, t_y - b_y, lw=1.08, fc=col + "10", ec=col, zorder=6))
        note(a, (l, (t_y + b_y) / 2), name, offset, 10.1, col, True, True, shield=False, shrink=1)
    for yy, m_sym, col, name in [(0.315, "D", navy, "Forecast city"), (0.255, "o", red, "Traffic station")]:
        a.scatter(0.085, yy, s=33, c=col, marker=m_sym, ec="white", lw=0.78, transform=a.transAxes, zorder=8)
        a.text(0.124, yy, name, va="center", ha="left", color=ink, fontsize=8.9, transform=a.transAxes)
    b = mapview(fig, h_pt, 254, 1, 245, 134, tp, streets=True)
    panel(b, "b", 0.032, 0.905)
    scale_bar(b, 20, 0.790, 0.075)
    tampa_offs = {140199: (-23, -11), 140190: (28, -6), 100106: (10, 17), 100080: (36, 4), 100162: (39, -2), 100373: (-8, -19), 109953: (27, -16), 150183: (-27, 7)}
    for i, off in tampa_offs.items():
        marker(b, station[i], red, 30)
        note(b, station[i], roads_by_id.loc[i], off, 8.55, ink, False, True)
    marker(b, places["Tampa"], navy, 30, "D")
    note(b, places["Tampa"], "Tampa", (-19, 12), 9.8, navy, True)
    note(b, places["St. Petersburg"], "St. Petersburg", (-19, 1), 8.1, gray)
    c = mapview(fig, h_pt, 254, 141, 245, 110, ky, streets=True)
    panel(c, "c", 0.032, 0.882)
    scale_bar(c, 25, 0.802, 0.092)
    marker(c, places["Key West"], navy, 30, "D")
    note(c, places["Key West"], "Key West", (-1, 15), 9.4, navy, True, True)
    note(c, places["Marathon"], "Marathon", (-5, -13), 8.15, gray, False, True)
    marker(c, station[900164], red, 33)
    note(c, station[900164], "Key Largo", (-32, 8), 9, ink, True, True)
    us1 = [project(f) for f in load_features(gis_dir / "roads.geojson") if f["properties"]["name"] == "US Hwy 1"]
    query = Point(*xy(-80.87, 24.83))
    nearest = min(us1, key=query.distance)
    note(c, nearest.interpolate(nearest.project(query)).coords[0], "US-1", (-10, 13), 8.2, ink, False, True, shrink=0.7)
    water(c, 0.337, 0.63, "Florida Bay", 8.9)
    water(c, 0.702, 0.211, "Straits of Florida", 8.3, 18)
    _save_pdf(fig, "gis-regions.pdf", tight=False)

    # Tampa traffic stations (gis-traffic.pdf)
    fig, page, h_pt = make_canvas(213)
    a = mapview(fig, h_pt, 1, 1, 225, 211, (-82.463, 27.944, 88), streets=True)
    panel(a, "a", 0.035, 0.934)
    scale_bar(a, 10, 0.065, 0.062)
    north(a, h_pt, 0.843, 0.779)
    vals = net.loc[order_ids, range(3, 11)].to_numpy()
    bounds = np.array([-60, -30, -10, -2, 0, 2, 10, 30, 60])
    palette = ["#a4322c", "#d96549", "#f2a184", "#f9d8c5", "#cdece5", "#81c9ba", "#29988e", "#076460"]

    def tone(v):
        return palette[int(np.searchsorted(bounds[1:-1], v / 1000, side="right"))]

    for i, off in zip(order_ids, [(19, 12), (20, 13), (-11, 21), (19, 12), (30, -1), (-23, -16), (26, -15), (-24, 12)]):
        marker(a, station[i], tone(net.loc[i, 9]), 47, "o", "#394e57", 0.54)
        note(a, station[i], f"{roads_by_id.loc[i]} {st.at[i, 'out_dir']}", off, 8.6, ink, False, True, shrink=4.2)
    note(a, places["Tampa"], "Tampa", (-19, 6), 9.8, navy, True)
    note(a, places["St. Petersburg"], "St. Petersburg", (-6, 2), 8.5, gray)
    water(a, 0.072, 0.53, "Gulf of Mexico", 8.7, 77)
    x0, y0, cw, ch = 291, 20, 25.75, 17.4
    page.text(236, 10.5, "(b)", fontsize=11, color=ink, weight="bold", va="center")
    for k in range(8):
        page.text(x0 + cw * (k + 0.5), 10.5, str(3 + k), fontsize=9, color=navy if k == 6 else ink, weight="bold" if k == 6 else "normal", ha="center", va="center")
    for j, row in enumerate(vals):
        i = order_ids[j]
        page.text(x0 - 8, y0 + (j + 0.5) * ch, f"{roads_by_id.loc[i]} {st.at[i, 'out_dir']}", fontsize=8.9, color=ink, ha="right", va="center")
        for k, v in enumerate(row):
            page.add_patch(Rectangle((x0 + k * cw, y0 + j * ch), cw, ch, fc=tone(v), ec="white", lw=0.87))
    page.add_patch(Rectangle((x0 + cw * 6, y0), cw, 8 * ch, fc="none", ec=navy, lw=1.22))
    page.text(x0 + 4 * cw, y0 + 8 * ch + 10, "September 2017", fontsize=9, color=ink, ha="center", va="center")
    bx0 = 241
    for j, col in enumerate(palette):
        page.add_patch(Rectangle((bx0 + j * 31.2, 181), 31.2, 7.4, fc=col, ec="white", lw=0.46))
    for j, bound in enumerate(bounds):
        page.text(bx0 + 31.2 * j, 194.8, str(bound).replace("-", "−"), fontsize=8.1, color=ink, ha="center", va="center")
    page.text(bx0 + 31.2 * 4, 207, "Net outbound traffic (thousand vehicle passages)", fontsize=8.65, color=ink, ha="center", va="center")
    _save_pdf(fig, "gis-traffic.pdf", tight=False)

    # Evacuation orders and training sample (gis-orders-sample.pdf)
    fig, page, h_pt = make_canvas(263)
    loc = (-83.76, 28.015, 884)
    ord_cols = ["#842e39", "#b74138", "#df6d42", "#f4a455", "#f6cd7b", "#fff0bd"]
    nodata = "#d9e2e6"
    a = mapview(fig, h_pt, 1, 1, 245, 224, loc, colors={k: ord_cols[int(v) - 5] for k, v in mand.items()}, sea_c="#f6fafc", land_c=nodata, border_c="#939fa2", lw=0.33)
    panel(a, "a", 0.033, 0.954)
    north(a, h_pt, 0.944, 0.823)
    scale_bar(a, 100, 0.065, 0.075)
    for name, off in [("Monroe", (-65, 7)), ("Pinellas", (-48, -12)), ("Hillsborough", (-57, 15))]:
        marker(a, centers[name], ink, 13, "o", "white", 0.58)
        note(a, centers[name], name, off, 9.05, ink, False, True, shield=False)
    b = mapview(fig, h_pt, 254, 1, 245, 224, loc, land_c="#fcfbf7", sea_c="#f6fafc", border_c="#a8b3b3", lw=0.32)
    panel(b, "b", 0.033, 0.954)
    scale_bar(b, 100, 0.065, 0.075)
    for name, n in train.items():
        marker(b, centers[name], "#12817ccb", 2.20 * n, "o", "#086a68", 0.39)
    for name, off in [("Brevard", (-64, 7)), ("Lee", (-49, 5)), ("Collier", (-53, -9))]:
        note(b, centers[name], name, off, 9.05, ink, False, True, shield=True, shrink=0.5 * np.sqrt(2.20 * train[name]) + 0.7)
    page.text(73, 235, "Announcement date (Sep)", fontsize=8.6, color=ink, ha="center", va="center")
    for i, col in enumerate(ord_cols):
        page.add_patch(Rectangle((5 + i * 22.5, 243), 22.5, 7.5, fc=col, ec="white", lw=0.45))
        page.text(5 + (i + 0.5) * 22.5, 256, str(i + 5), fontsize=8.35, color=ink, ha="center", va="center")
    page.add_patch(Rectangle((157, 241), 10, 8, fc=nodata, ec="#8c9ca6", lw=0.38))
    page.text(173, 245, "None recorded", fontsize=8.65, color=ink, va="center")
    page.text(258, 245, "Households", fontsize=8.75, color=ink, va="center")
    for x, n in [(319, 1), (350, 10), (394, 100), (456, 250)]:
        page.scatter(x, 245, s=2.20 * n, fc="#12817ccb", ec="#086a68", lw=0.39)
        page.text(x + 0.5 * np.sqrt(2.20 * n) + 4.2, 245, str(n), fontsize=8.5, color=ink, va="center")
    _save_pdf(fig, "gis-orders-sample.pdf", tight=False)

    # Wind speed probability snapshots (gis-wind.pdf)
    fig, page, h_pt = make_canvas(188)
    loc = (-83.745, 27.87, 866)
    na = "#cfdae0"
    cm = LinearSegmentedColormap.from_list("wind", ["#fffae1", "#ffd57e", "#fa9a53", "#d35041", "#802741"], N=256)
    for i, day in enumerate((7, 8, 9)):
        x = 1 + i * 168
        page.text(x + 81, 7, f"({'abc'[i]})  {day} September", fontsize=10.3, color=ink, weight="bold", ha="center", va="center")
        a = mapview(fig, h_pt, x, 17, 162, 149, loc, colors={k: cm(float(v)) for k, v in risk[day].items()}, land_c=na, sea_c="#f6fafc", border_c="#89999f", lw=0.29)
        if i == 0:
            north(a, h_pt, 0.94, 0.797)
        scale_bar(a, 100, 0.067, 0.087)
        for k in proxy:
            marker(a, centers[k], ink, 5.6, "o", "white", 0.4, z=4)
        for city, k, offs in [("Tampa", "Hillsborough", (-48, 6)), ("Key West", "Monroe", (-48, 17))]:
            marker(a, places[city], navy, 20, "D", "white", 0.8)
            val = 100 * risk.at[k, day]
            lbl = ("<1" if val < 1 else str(round(val))) + "%"
            lbl = f"{city}   {lbl}" if i == 0 else lbl
            note(a, places[city], lbl, offs if i == 0 else (-33, offs[1]), 9.1, navy, True, True, shield=False)
    page.text(1, 176, "Probability (%)", fontsize=8.55, color=ink, va="center")
    for n in range(200):
        page.add_patch(Rectangle((64 + n * 0.724, 171), 0.755, 6.25, fc=cm(n / 199), ec="none"))
    for v in range(0, 101, 20):
        page.text(64 + v * 1.448, 183, str(v), fontsize=8.05, color=ink, ha="center", va="center")
    page.scatter([227], [177.5], s=22, c=navy, marker="D")
    page.text(234, 177.5, "Forecast city", fontsize=8.7, color=ink, va="center")
    page.scatter([299], [177.5], s=7, c=ink, marker="o")
    page.text(305, 177.5, "Out-of-county forecast", fontsize=8.7, color=ink, va="center")
    page.add_patch(Rectangle((402, 174), 10, 7.5, fc=na, ec="#8c9ca6", lw=0.38))
    page.text(417, 177.5, "Unassigned county", fontsize=8.7, color=ink, va="center")
    _save_pdf(fig, "gis-wind.pdf", tight=False)


def plot_overview_figure():
    """Render Figure 1 (Overview_Workflow.pdf)."""
    gis_dir = RAW_DIR / "gis"
    w_pt, h_pt = 620.0, 424.0
    ink, muted, frame_c, hair, border_l = "#11161C", "#4E5A65", "#222930", "#6E7A85", "#B9C4CE"
    navy, teal, red = "#263F65", "#1F7A77", "#BE493D"
    g_fc, g_ec = "#D8EAD2", "#8FB585"
    b_fc, b_ec = "#D4E3F3", "#87A6C7"
    r_fc, r_ec = "#F3D5D2", "#C98E88"
    sea, land, unass, coast = "#EAF3F8", "#FAF8F2", "#E2E7EB", "#9AAAB6"
    cmap_h = LinearSegmentedColormap.from_list("irma", ["#FAF8F2", "#FBE09C", "#E58A4B", "#A63232"])
    ord_cols = {5: "#862E37", 6: "#BC483A", 7: "#E37449", 8: "#F2AB60", 9: "#F6D693", 10: "#FFF0C9"}

    plt.rcdefaults()
    mpl.rcParams.update({"font.family": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8.0, "axes.unicode_minus": True, "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white"})

    cos0 = float(np.cos(np.radians(27.75)))
    xy = lambda lon, lat: ((np.asarray(lon) + 84.0) * 111.32 * cos0, (np.asarray(lat) - 24.0) * 110.80)
    raw_c = json.loads((gis_dir / "counties.geojson").read_text(encoding="utf-8"))["features"]
    polys_t, polys_f, centres, all_x, all_y = {}, {}, {}, [], []
    for f in raw_c:
        nm = f["properties"]["name"]
        centres[nm] = tuple(map(float, xy(*f["properties"]["anchor"])))
        plist = f["geometry"]["coordinates"] if f["geometry"]["type"] == "MultiPolygon" else [f["geometry"]["coordinates"]]
        rt_list, rf_list = [], []
        for poly in plist:
            rt, rf = [], []
            for ring in poly:
                arr = np.asarray(ring, dtype=float)
                rx, ry = xy(arr[:, 0], arr[:, 1])
                all_x.append(rx)
                all_y.append(ry)
                pts = np.column_stack([rx, ry])
                rf.append(pts)
                if len(pts) > 60:
                    idx = np.linspace(0, len(pts) - 1, max(32, len(pts) // 5), dtype=int)
                    pts_t = pts[idx].copy()
                    pts_t[-1] = pts_t[0]
                else:
                    pts_t = pts
                rt.append(pts_t)
            rt_list.append(rt)
            rf_list.append(rf)
        polys_t[nm], polys_f[nm] = rt_list, rf_list
    xs, ys = np.concatenate(all_x), np.concatenate(all_y)
    fl_ext = (float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max()))

    roads = {"secondary": [], "highway": [], "freeway": []}
    for f in json.loads((gis_dir / "roads.geojson").read_text(encoding="utf-8"))["features"]:
        lines = f["geometry"]["coordinates"] if f["geometry"]["type"] == "MultiLineString" else [f["geometry"]["coordinates"]]
        for ln in lines:
            arr = np.asarray(ln, dtype=float)
            if len(arr) >= 2:
                roads[f["properties"]["kind"]].append(np.column_stack(xy(arr[:, 0], arr[:, 1])))
    cities = {f["properties"]["name"]: tuple(map(float, xy(*f["geometry"]["coordinates"]))) for f in json.loads((gis_dir / "places.geojson").read_text(encoding="utf-8"))["features"]}
    cov = pd.read_csv(gis_dir / "county_coverage.csv").set_index("county")
    wx = pd.read_csv(gis_dir / "weather_snapshots.csv")
    wind9 = wx[wx["date"] == "2017-09-09"].set_index("county")["p34_48"]
    st_all = pd.read_csv(gis_dir / "station_daily.csv")
    stations = [(r.region, *map(float, xy(r.lon, r.lat))) for _, r in st_all[["station_id", "region", "lon", "lat"]].drop_duplicates().iterrows()]
    tampa9 = st_all[(st_all["region"] == "Tampa") & (st_all["date"] == "2017-09-09")]
    keys6 = st_all[(st_all["region"] == "Keys") & (st_all["date"] == "2017-09-06")]

    fig = plt.figure(figsize=(w_pt / 72.0, h_pt / 72.0))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w_pt), ylim=(h_pt, 0), frameon=False)
    ax.set_axis_off()

    def add_box(x, y, w, h, fc="none", ec=frame_c, lw=0.65, ls="-", z=2):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, joinstyle="miter", zorder=z))

    def add_txt(x, y, s, size=7.8, color=ink, bold=False, italic=False, ha="center", va="center", z=6, **kw):
        ax.text(x, y, s, fontsize=size, color=color, fontweight="bold" if bold else "normal", fontstyle="italic" if italic else "normal", ha=ha, va=va, zorder=z, **kw)

    def add_line(pts, color=frame_c, lw=0.65, ls="-", z=3):
        px, py = zip(*pts)
        ax.plot(px, py, color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=z)

    def add_arrow(pts, color=frame_c, lw=0.72, scale=6.0, ls="-", z=5):
        if len(pts) > 2:
            add_line(pts[:-1], color=color, lw=lw, ls=ls, z=z)
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=scale, color=color, linewidth=lw, linestyle=ls, shrinkA=0, shrinkB=0.2, zorder=z))

    def layer_bar(x, y, w, h, n_cells, fc, ec, z=3):
        add_box(x, y, w, h, fc=fc, ec=ec, lw=0.55, z=z)
        for k in range(1, n_cells):
            yk = y + k * (h / n_cells)
            add_line([(x + 0.4, yk), (x + w - 0.4, yk)], color="white", lw=0.65, z=z + 0.2)

    def encoder_stack(x0, y0, w, h, show_label=True):
        col_w, gap = w * 0.125, w * 0.055
        ym, cx = y0 + h * 0.5, x0
        for idx, (hr, (fc, ec)) in enumerate(zip([1.0, 0.92, 0.84, 0.76], [(g_fc, g_ec), (g_fc, g_ec), (b_fc, b_ec), (b_fc, b_ec)])):
            ch = h * hr
            layer_bar(cx, ym - ch / 2, col_w, ch, 8 - idx, fc, ec)
            cx += col_w + gap
        lat_x, lat_w, lat_h = cx + gap * 0.5, col_w * 1.15, h * 0.58
        layer_bar(lat_x, ym - lat_h / 2, lat_w, lat_h, 5, r_fc, r_ec)
        if show_label:
            add_txt(lat_x + lat_w / 2, ym + lat_h / 2 + 8.5, r"$\mathbf{h}_{i,t}$", size=7.2)
        return lat_x + lat_w, ym

    def state_ax(x, y, w, h):
        sax = fig.add_axes([x / w_pt, 1.0 - (y + h) / h_pt, w / w_pt, h / h_pt], facecolor=sea)
        cy = 0.5 * (fl_ext[2] + fl_ext[3]) - 4.0
        hh = 0.56 * (fl_ext[3] - fl_ext[2])
        hw = hh * (w / h)
        rx = fl_ext[1] + 28.0
        sax.set(xlim=(rx - 2 * hw, rx), ylim=(cy - hh, cy + hh), xticks=[], yticks=[], aspect="equal")
        for sp in sax.spines.values():
            sp.set_edgecolor(border_l)
            sp.set_linewidth(0.5)
        return sax

    def draw_land(sax, fc_map=None, edges=False):
        all_p, c_paths = [], []
        for cname, prings in polys_t.items():
            paths = []
            for rings in prings:
                for pts in rings:
                    if len(pts) >= 3:
                        p = MPath(pts, [MPath.MOVETO] + [MPath.LINETO] * (len(pts) - 2) + [MPath.CLOSEPOLY])
                        paths.append(p)
                        all_p.append(p)
            if paths:
                c_paths.append((cname, MPath.make_compound_path(*paths)))
        if all_p:
            sax.add_patch(PathPatch(MPath.make_compound_path(*all_p), fc=coast, ec=coast, lw=0.9, zorder=1, joinstyle="round"))
        for cname, cp in c_paths:
            col = fc_map.get(cname, land) if fc_map else land
            sax.add_patch(PathPatch(cp, fc=col, ec="#B2BEC6" if edges else col, lw=0.22 if edges else 0.3, zorder=2, joinstyle="round"))

    def bounds(cx, cy, span, w, h):
        px, py = xy(cx, cy)
        return float(px) - span / 2, float(px) + span / 2, float(py) - span * h / (2 * w), float(py) + span * h / (2 * w)

    def local_ax(x, y, w, h, loc, bcol):
        lax = fig.add_axes([x / w_pt, 1.0 - (y + h) / h_pt, w / w_pt, h / h_pt], facecolor=sea)
        l, r, b_y, t_y = bounds(*loc, w, h)
        lax.set(xlim=(l, r), ylim=(b_y, t_y), xticks=[], yticks=[], aspect="equal")
        for sp in lax.spines.values():
            sp.set_edgecolor(bcol)
            sp.set_linewidth(1.05)
        all_p = [
            MPath(pts, [MPath.MOVETO] + [MPath.LINETO] * (len(pts) - 2) + [MPath.CLOSEPOLY])
            for prings in polys_f.values()
            for rings in prings
            if not (rings[0][:, 0].max() < l or rings[0][:, 0].min() > r or rings[0][:, 1].max() < b_y or rings[0][:, 1].min() > t_y)
            for pts in rings
            if len(pts) >= 3
        ]
        if all_p:
            comp = MPath.make_compound_path(*all_p)
            lax.add_patch(PathPatch(comp, fc=coast, ec=coast, lw=0.85, zorder=1, joinstyle="round"))
            lax.add_patch(PathPatch(comp, fc=land, ec="#C8D0CE", lw=0.25, zorder=2, joinstyle="round"))
        for kind, lc, lw in [("secondary", "#DCDED8", 0.35), ("highway", "#B5BCB4", 0.6), ("freeway", "#768284", 0.95)]:
            segs = [pts for pts in roads[kind] if not (pts[:, 0].max() < l or pts[:, 0].min() > r or pts[:, 1].max() < b_y or pts[:, 1].min() > t_y)]
            if segs:
                lax.add_collection(LineCollection(segs, colors=lc, linewidths=lw, zorder=3))
        return lax

    # Top tier
    add_box(8, 8, w_pt - 16, 190, lw=0.75)
    yt, yb, ym = 46.0, 184.0, 115.0
    add_txt(89, 28, "Open Training Data", size=8.6, bold=True)
    ax1 = state_ax(16, yt, 58, 120)
    draw_land(ax1)
    for cname, row in cov.iterrows():
        if int(row["n_training"]) > 0 and cname in centres:
            ax1.scatter(*centres[cname], s=4.5 + 34 * (int(row["n_training"]) / 287.0), color=teal, alpha=0.85, edgecolors="white", linewidths=0.3, zorder=4)
    add_txt(45, 175.0, "Ian & Irma surveys", size=6.45)

    ax2 = state_ax(84, yt, 74, 58)
    draw_land(ax2, fc_map={c: (unass if pd.isna(wind9.get(c, np.nan)) else mpl.colors.to_hex(cmap_h(float(np.clip(wind9[c], 0, 1))))) for c in polys_t})
    for _, sx, sy in stations:
        ax2.scatter(sx, sy, s=5.0, color=navy, edgecolors="white", linewidths=0.3, zorder=5)
    add_txt(121, 112.0, "Irma wind & orders", size=6.35)

    add_box(84, 123, 74, 43, fc="white", ec=border_l, lw=0.55)
    focal = (108.0, 153.5)
    for px_n, py_n, col, fill in [(93.5, 133.5, red, "#FCEFED"), (108.0, 131.5, teal, "#EBF6F5"), (122.5, 133.5, hair, "white")]:
        ax.add_patch(Circle((px_n, py_n), 3.4, fc=fill, ec=col, lw=0.7, zorder=4))
        dx, dy = focal[0] - px_n, focal[1] - py_n
        d = float(np.hypot(dx, dy))
        pts = [(px_n + dx * 3.8 / d, py_n + dy * 3.8 / d), (focal[0] - dx * 4.4 / d, focal[1] - dy * 4.4 / d)]
        add_arrow(pts, color=col, lw=0.68, scale=3.8) if col != hair else add_line(pts, color=border_l, lw=0.55, ls="--")
    ax.add_patch(Circle(focal, 4.0, fc=b_fc, ec=navy, lw=0.8, zorder=5))
    add_line([(133, 127), (133, 162)], color="#E1E7EC", lw=0.5)
    for ix, iy in [(143.0, 134.5), (150.5, 145.0), (143.0, 155.5)]:
        ax.add_patch(Circle((ix, iy), 3.1, fc="white", ec=hair, lw=0.65, zorder=4))
    add_txt(121, 175.0, "Evacuation experiment", size=6.4)
    add_arrow([(164, ym), (186, ym)])

    add_txt(253, 28, "Trajectory Synthesis", size=8.6, bold=True)
    add_box(186, yt, 134, yb - yt, ls=(0, (3.5, 2.5)), lw=0.65)
    add_box(199, 55, 108, 13, fc=b_fc, ec=b_ec, lw=0.5)
    add_txt(253, 61.5, "Logit rules (0.95)", size=6.45, color=navy, bold=True)
    add_box(199, 70.5, 108, 13, fc=r_fc, ec=r_ec, lw=0.5)
    add_txt(253, 77.0, "Minitaur-8B (0.05)", size=6.45, color=red, bold=True)
    for step_k in range(8):
        add_box(201.0 + step_k * 13.2, 97, 11.2, 11.0, fc=g_fc if step_k < 7 else b_fc, ec=g_ec if step_k < 7 else b_ec, lw=0.5)
    add_txt(253, 116.5, r"8 $\times$ 155-D state histories", size=6.4)
    add_box(199, 134, 108, 34, fc="#F9FAFB", ec="#C5CFD8", lw=0.55)
    add_txt(253, 144.5, "1.10M synthetic decisions", size=6.6, bold=True)
    add_txt(253, 157.5, r"Soft probs $\mathbf{q}$ + choices $y$", size=6.45, color=muted)
    for ay in (69.0, ym, 151.0):
        add_arrow([(320, ay), (344, ay)])

    add_txt(410, 28, "Evac-SLM Distillation", size=8.6, bold=True)
    add_box(344, yt, 132, yb - yt, ls=(0, (3.5, 2.5)), lw=0.65)
    encoder_stack(356, 56, 112, 102, show_label=True)
    add_txt(410, 172.0, "6 layers · 6 heads · d = 384", size=6.35, color=muted)
    add_arrow([(476, 82), (500, 82)])
    add_arrow([(476, 146), (500, 146)])

    add_txt(550, 28, "Predicted Distributions", size=8.6, bold=True)
    add_box(500, 56, 100, 52, fc="white", ec=border_l, lw=0.6)
    layer_bar(510, 65, 13, 34, 2, b_fc, b_ec)
    add_txt(532, 74.5, r"Action $\mathbf{p}_{\mathrm{act}}$", size=7.1, color=navy, bold=True, ha="left")
    add_txt(532, 88.5, "Wait / Evacuate", size=6.35, color=muted, ha="left")
    add_box(500, 120, 100, 52, fc="white", ec=border_l, lw=0.6)
    layer_bar(510, 127, 13, 38, 3, r_fc, r_ec)
    add_txt(532, 138.5, r"Message $\mathbf{p}_{\mathrm{msg}}$", size=7.1, color=red, bold=True, ha="left")
    add_txt(532, 152.5, "Sil / Safe / Danger", size=6.35, color=muted, ha="left")
    add_arrow([(550, 20.5), (550, 14.5), (253, 14.5), (253, 20.5)], lw=0.65, scale=5.2)
    add_txt(401.5, 14.5, r"Distillation Loss: $0.95\,D_{\mathrm{KL}}(\mathbf{q}\Vert\mathbf{p}) - 0.05\log p(y)$", size=6.75, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

    # Bottom tier
    yt2, yb2, ym2 = 240.0, 392.0, 316.0
    add_arrow([(281, 198), (281, yt2)], lw=0.85, scale=6.8)
    add_txt(287, 218, "Freeze weights", size=6.9, color=navy, bold=True, ha="left")
    add_txt(112, 224, "Input", size=8.6, bold=True)
    add_box(8, yt2, 208, yb2 - yt2, ls=(0, (3.5, 2.5)), lw=0.65)
    ax_reg = state_ax(16, 248, 58, 118)
    draw_land(ax_reg)
    for loc, wh, col in [((-82.461, 27.958, 145), (271, 165), navy), ((-81.055, 24.905, 225), (271, 145), teal)]:
        l, r, b_y, t_y = bounds(*loc, *wh)
        ax_reg.add_patch(Rectangle((l, b_y), r - l, t_y - b_y, ec=col, fc=col + "28", lw=1.15, zorder=5))
    add_txt(45, 375.0, "Tampa & Keys", size=6.25, bold=True)
    add_txt(45, 384.0, "N = 10,000", size=5.95, color=muted)

    add_box(84, 248, 124, 58, fc="white", ec=border_l, lw=0.55)
    ax_ord = state_ax(88, 252, 38, 50)
    draw_land(ax_ord, fc_map={cname: (unass if pd.isna(row["first_mandatory_sep"]) else ord_cols.get(int(row["first_mandatory_sep"]), land)) for cname, row in cov.iterrows()}, edges=True)
    add_txt(131, 260.0, "Public Warnings", size=6.5, color=navy, bold=True, ha="left")
    add_txt(131, 273.0, "6-h wind forecasts", size=6.05, ha="left")
    add_txt(131, 284.5, "Mandatory orders", size=6.05, ha="left")
    add_txt(131, 296.0, "56 six-hour steps", size=5.85, color=muted, ha="left")

    add_box(84, 313, 124, 72, fc="white", ec=border_l, lw=0.55)
    c_i = (113.5, 350.0)
    for nx, ny, col, fill in [(92.5, 331.0, red, "#FCEFED"), (90.0, 343.6, teal, "#EBF6F5"), (90.0, 356.4, hair, "white"), (92.5, 369.0, red, "#FCEFED")]:
        ax.add_patch(Circle((nx, ny), 2.8, fc=fill, ec=col, lw=0.68, zorder=4))
        dx, dy = c_i[0] - nx, c_i[1] - ny
        d = float(np.hypot(dx, dy))
        pts = [(nx + dx * 3.2 / d, ny + dy * 3.2 / d), (c_i[0] - dx * 4.2 / d, c_i[1] - dy * 4.2 / d)]
        add_arrow(pts, color=col, lw=0.62, scale=3.4) if col != hair else add_line(pts, color=border_l, lw=0.5, ls="--")
    ax.add_patch(Circle(c_i, 3.8, fc=b_fc, ec=navy, lw=0.8, zorder=5))
    add_txt(103.0, 378.5, "k = 4 contacts", size=5.75, color=muted)
    add_arrow([(119.5, 350.0), (128.5, 350.0)], color=hair, lw=0.6, scale=4.0)

    sx0, sy0, sw, cgap, sh = 165.0, 330.0, 17.0, 2.5, 8.8
    add_txt(sx0 + sw * 0.5, sy0 - 5.8, "Danger", size=5.3, color=red, bold=True)
    add_txt(sx0 + sw + cgap + sw * 0.5, sy0 - 5.8, "Safety", size=5.3, color=teal, bold=True)
    for r_i, (lbl, d_on, s_on) in enumerate([("S0 None", 0, 0), ("S1 Danger", 1, 0), ("S2 Safety", 0, 1), ("S3 Both", 1, 1)]):
        ry = sy0 + r_i * sh
        add_txt(sx0 - 3.5, ry + sh / 2, lbl, size=5.65, ha="right")
        add_box(sx0, ry, sw, sh, fc=r_fc if d_on else "white", ec=r_ec if d_on else "#9AA6B2", lw=0.5)
        add_box(sx0 + sw + cgap, ry, sw, sh, fc=g_fc if s_on else "white", ec=g_ec if s_on else "#9AA6B2", lw=0.5)
    add_txt(171.0, 378.5, "Delivery switch (S0–S3)", size=5.75, color=muted)
    add_arrow([(216, 277.0), (234, 277.0)])
    add_arrow([(216, 349.0), (234, 349.0)])

    add_box(234, yt2, 94, yb2 - yt2, lw=0.75)
    add_txt(281, 254, "Frozen Evac-SLM", size=7.7, bold=True)
    lat_r, m_ym = encoder_stack(243, 266, 76 * 0.72, 56, show_label=False)
    hx, hw = lat_r + 76 * 0.09, 76 * 0.13
    layer_bar(hx, m_ym - 56 * 0.38, hw, 56 * 0.28, 2, b_fc, b_ec)
    layer_bar(hx, m_ym + 56 * 0.06, hw, 56 * 0.38, 3, r_fc, r_ec)
    add_arrow([(lat_r + 1, m_ym - 3.5), (hx - 1, m_ym - 56 * 0.24)], color=hair, lw=0.5, scale=4.0)
    add_arrow([(lat_r + 1, m_ym + 3.5), (hx - 1, m_ym + 56 * 0.25)], color=hair, lw=0.5, scale=4.0)
    add_txt(281, 339, "Fixed 10.71M weights", size=6.3, color=navy, bold=True)
    add_txt(281, 355, "Evacuate → exit", size=6.2)
    add_txt(281, 371, "Wait → signal (t + 1)", size=6.2)
    add_arrow([(328, ym2), (346, ym2)])

    add_txt(406, 224, "Collective Outcomes", size=8.6, bold=True)
    add_box(346, yt2, 120, yb2 - yt2, ls=(0, (3.5, 2.5)), lw=0.65)
    add_box(354, 248, 104, 92, fc="#F9FAFB", ec="#C5CFD8", lw=0.55)
    add_txt(406, 258.5, "Regional Aggregation", size=6.6, color=navy, bold=True)
    add_txt(406, 276.0, r"$n_r(t) = \sum_{i\in r}\mathbf{1}(T_i = t)$", size=6.65)
    add_txt(406, 291.5, "→ Peak departure interval", size=5.95, color=muted, italic=True)
    add_line([(362, 300.5), (450, 300.5)], color="#DCE3EA", lw=0.5)
    add_txt(406, 315.5, r"$F_r(t) = \frac{1}{N_r}\sum_{\tau=1}^{t} n_r(\tau)$", size=6.65)
    add_txt(406, 331.5, "→ Final evacuation rate", size=5.95, color=muted, italic=True)
    add_box(354, 348, 104, 15.0, fc=b_fc, ec=b_ec, lw=0.5)
    add_txt(406, 355.5, "Survey & experiment tests", size=6.2, color=navy, bold=True)
    add_box(354, 367, 104, 15.0, fc=g_fc, ec=g_ec, lw=0.5)
    add_txt(406, 374.5, "Highway net outflow tests", size=6.2, color=teal, bold=True)
    add_arrow([(466, 274), (484, 274)])
    add_arrow([(466, 355), (484, 355)])

    add_txt(548, 224, "Spatial Output (GIS)", size=8.6, bold=True)
    ax_gt = local_ax(484.0, yt2, 128.0, 62.0, (-82.46, 27.958, 150.0), navy)
    for _, srow in tampa9.iterrows():
        ax_gt.scatter(*xy(srow["lon"], srow["lat"]), s=18, color=teal if float(srow["net"]) >= 0 else red, edgecolors="white", linewidths=0.5, zorder=6)
    ax_gt.scatter(*cities["Tampa"], s=15, marker="D", color=navy, edgecolors="white", linewidths=0.45, zorder=7)
    ax_gt.text(0.035, 0.84, "Tampa", transform=ax_gt.transAxes, fontsize=6.1, fontweight="bold", color=navy, bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.8))
    add_txt(548.0, yt2 + 71.5, "Tampa corridor (8 traffic stations)", size=6.3, color=navy, bold=True)

    ax_gk = local_ax(484.0, 321.0, 128.0, 62.0, (-81.055, 24.89, 212.0), teal)
    for _, srow in keys6.iterrows():
        ax_gk.scatter(*xy(srow["lon"], srow["lat"]), s=20, color=teal, edgecolors="white", linewidths=0.5, zorder=6)
    ax_gk.scatter(*cities["Key West"], s=15, marker="D", color=navy, edgecolors="white", linewidths=0.45, zorder=7)
    mx_c, my_c = cities["Marathon"]
    ax_gk.text(mx_c, my_c - 7.5, "US-1", fontsize=5.6, color=muted, ha="center", style="italic")
    ax_gk.text(0.035, 0.82, "Florida Keys", transform=ax_gk.transAxes, fontsize=6.1, fontweight="bold", color=teal, bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.8))
    add_txt(548.0, 392.5, "Florida Keys corridor (US-1 station)", size=6.3, color=teal, bold=True)

    ax.scatter([382], [411.0], s=14, marker="D", color=navy, zorder=6)
    add_txt(388, 411.0, "Forecast city", size=6.2, ha="left")
    ax.scatter([452], [411.0], s=18, marker="o", color=teal, zorder=6)
    add_txt(458, 411.0, "Net outflow station", size=6.2, ha="left")
    ax.scatter([542], [411.0], s=18, marker="o", color=red, zorder=6)
    add_txt(548, 411.0, "Net inflow station", size=6.2, ha="left")
    _save_pdf(fig, "Overview_Workflow.pdf", tight=False)


def plot_synthetic_figure():
    """Render Figure 5 (synthetic.pdf)."""
    configure_paper_style()
    w_pt, h_pt = 506, 158
    fig = plt.figure(figsize=(w_pt / 72, h_pt / 72))

    ax1 = fig.add_axes([29 / w_pt, 28 / h_pt, 124 / w_pt, 110 / h_pt])
    ax1.set_title("(a) Validation KL Divergence")
    for fname, name, color, marker, ls in [
        ("training_hard_only.csv", "Hard targets only", RED, "s", "--"),
        ("training_distill.csv", "Soft and hard targets", NAVY, "o", "-"),
    ]:
        fit = pd.read_csv(CHECKPOINT_DIR / fname)
        ax1.plot(fit.epoch, fit.valid_kl * 1000, color=color, ls=ls, marker=marker, ms=3.2, label=name)
    ax1.set(xlabel="Training epoch", ylabel=r"Mean KL divergence ($10^{-3}$)", xlim=(0.7, 10.3), ylim=(0, 8.7), xticks=[1, 2, 4, 6, 8, 10], yticks=range(0, 9, 2))
    ax1.legend(loc="upper right", handlelength=1.7)

    ax2 = fig.add_axes([198 / w_pt, 28 / h_pt, 110 / w_pt, 110 / h_pt])
    ax2.set_title("(b) Confidence Calibration")
    bins = pd.read_csv(TABLES_DIR / "synthetic_calibration.csv")
    ax2.plot([0.3, 1], [0.3, 1], color=GRAY, lw=0.95, ls=":")
    for head, name, color, marker, ls in [(0, "Action", NAVY, "o", "-"), (1, "Message", RED, "^", "--")]:
        rows = bins.loc[bins["head"] == head].sort_values("bin")
        ax2.plot(rows.confidence, rows.accuracy, color=color, marker=marker, ms=3.4, lw=1, ls=ls, mfc="white" if not head else color, label=name)
    ticks = [0.4, 0.6, 0.8, 1.0]
    ax2.set(xlabel="Mean confidence", ylabel="Observed accuracy", xlim=(0.3, 1.02), ylim=(0.3, 1.02), xticks=ticks, yticks=ticks)
    ax2.legend(loc="upper left", handlelength=1.55)

    ax3 = fig.add_axes([379 / w_pt, 28 / h_pt, 122 / w_pt, 110 / h_pt])
    ax3.set_title("(c) Difference in Log Loss")
    gaps = pd.read_csv(TABLES_DIR / "synthetic_paired_ci.csv")
    refs = ["lr", "lgb", "lr_soft", "lgb_soft"]
    ax3.axvline(0, color="#414952", lw=0.62)
    for task, name, color, offset in [("action", "Action", NAVY, 0.16), ("message", "Message", RED, -0.16)]:
        rows = gaps[(gaps.task == task) & (gaps["first"] == "main")].set_index("reference").loc[refs]
        x = rows.delta.to_numpy() * 1000
        y = np.arange(3, -1, -1) + offset
        ax3.barh(y, x, height=0.28, color=color, alpha=0.93, label=name)
        ax3.errorbar(x, y, xerr=[x - 1000 * rows.lo, 1000 * rows.hi - x], fmt="none", ecolor="#242b39", capsize=1.55, lw=0.68)
    ax3.set(xlim=(-5.4, 0.4), ylim=(-0.7, 4.45), xticks=range(-5, 1), xlabel="Δ log loss (×1,000)")
    ax3.set_yticks([3, 2, 1, 0], ["Logistic", "LightGBM", "Logistic*", "LightGBM*"], fontsize=7.15)
    ax3.legend(ncol=2, loc="upper center", handlelength=0.95)
    _save_pdf(fig, "synthetic.pdf", tight=False)


def plot_behavior_figure():
    """Render Figure 6 (behavior.pdf)."""
    configure_paper_style()
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.25))
    fig.subplots_adjust(left=0.077, right=0.985, top=0.947, bottom=0.083, wspace=0.245, hspace=0.42)

    ax = axs[0, 0]
    ax.set_title("(a) Irma Evacuation by Mandatory Order Receipt")
    table = pd.read_csv(TABLES_DIR / "irma_groups.csv")
    rows = table[table.variable.isin(["all", "mandatory"])].set_index("level").loc[["all", "Yes", "No", "unknown"]]
    ax.grid(False, axis="x")
    w, x = 0.245, np.arange(len(rows))
    for idx, (name, col, c) in enumerate([("Observed", "observed_pct", TEAL), ("Empirical rules", "rule_pct", RED), ("Evac-SLM", "student_pct", NAVY)]):
        y = rows[col].to_numpy()
        xx = x + (idx - 1) * w
        ax.bar(xx, y, width=w * 0.94, color=c, label=name)
        if idx == 0:
            ax.errorbar(xx, y, yerr=[y - rows.observed_lo_pct, rows.observed_hi_pct - y], fmt="none", ecolor="#25292b", elinewidth=0.62, capsize=1.75, capthick=0.62)
            loc = rows.observed_hi_pct.to_numpy()
        else:
            loc = y
        for a, b_val, h in zip(xx, y, loc):
            ax.annotate(f"{b_val:.1f}", (a, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=6.35)
    ax.set(xticks=x, xticklabels=[f"{lbl}\n($n={n}$)" for lbl, n in zip(["All", "Yes", "No", "Missing"], rows.n)], ylabel="Households evacuating (%)", yticks=range(0, 101, 20), ylim=(0, 109), xlim=(-0.52, 3.52))
    ax.tick_params(axis="x", length=0, pad=4)
    ax.legend(ncol=3, loc="upper center", columnspacing=1.25, handlelength=1.35)

    def draw_series(target_ax, xv, u, v, q, lo, hi, pos):
        target_ax.fill_between(xv, lo, hi, color=TEAL, alpha=0.13, lw=0)
        target_ax.plot(xv, u, color=TEAL, marker="o", ms=3.4, ls=":", lw=1.1, label="Observed", zorder=3)
        target_ax.plot(xv, v, color=NAVY, lw=1.55, label="Evac-SLM", zorder=2)
        target_ax.plot(xv, q, color=RED, lw=1.21, ls=(0, (3.3, 2)), label="Empirical rules", zorder=4)
        handles, labels = target_ax.get_legend_handles_labels()
        target_ax.legend([handles[i] for i in [0, 2, 1]], [labels[i] for i in [0, 2, 1]], loc=pos)

    ax = axs[0, 1]
    ax.set_title("(b) Irma Departure Timing ($n=94$)")
    d = pd.read_csv(TABLES_DIR / "irma_daily.csv").query("cohort == 'dated'")
    p, q = d[d.method == "student"], d[d.method == "rule"]
    days = pd.to_datetime(p.date).dt.day.to_numpy()
    draw_series(ax, days, p.observed_pct, p.predicted_pct, q.predicted_pct, p.observed_lo_pct, p.observed_hi_pct, "lower right")
    ax.set(xlim=(2.9, 16.15), ylim=(-2, 105), xticks=[3, 5, 7, 9, 11, 13, 16], yticks=range(0, 101, 20), xlabel="Day of September 2017", ylabel="Cumulative departures (%)")

    game_df = pd.read_csv(TABLES_DIR / "game_curves.csv")
    for hazard, ax in enumerate(axs[1]):
        ax.set_title(["(c) Static Network vs. Independent, No Disaster", "(d) Static Network vs. Independent, Disaster"][hazard])
        sub = game_df[(game_df.disaster == hazard) & (game_df["round"] == 0)]
        p, q = sub[sub.method == "student"], sub[sub.method == "rule"]
        ax.axhline(0, color=GRAY, ls="-", lw=0.58, zorder=1)
        draw_series(ax, p.seconds, p.observed_gap_pp, p.predicted_gap_pp, q.predicted_gap_pp, p.obs_lo_pp, p.obs_hi_pp, "lower right" if hazard else "upper right")
        ax.set(xlim=(4.7, 40.3), ylim=(-30, 15), xticks=p.seconds, yticks=[-30, -20, -10, 0, 10], xlabel="Elapsed time (s)", ylabel="Evacuation gap (percentage points)")
    _save_pdf(fig, "behavior.pdf")


def plot_delivery_figure():
    """Render Figure 7 (delivery.pdf)."""
    configure_paper_style()
    curves = pd.read_csv(TABLES_DIR / "ablation_curves.csv").query("train_seed == @PRIMARY_SEED")
    effects = pd.read_csv(TABLES_DIR / "ablation_paired_summary.csv").query("train_seed == @PRIMARY_SEED and metric == 'total_pct'")
    pairs = ["S3-S0", "S1-S0", "S3-S2", "S2-S0", "S3-S1"]
    specs = [(GRAY, (0, (1, 1.3))), (RED, (0, (3.2, 1.5))), (TEAL, (0, (4, 1.2, 1.3, 1.2))), (NAVY, "-")]

    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.25))
    fig.subplots_adjust(left=0.081, right=0.979, bottom=0.089, top=0.952, hspace=0.46, wspace=0.25)

    for k, (city, title_top, title_bot) in enumerate([("Keys", "(a) Cumulative Evacuation in the Florida Keys", "(c) Signal Effects in the Florida Keys"), ("Tampa", "(b) Cumulative Evacuation in Tampa", "(d) Signal Effects in Tampa")]):
        ax = axs[0, k]
        ax.set_title(title_top)
        labels = ["S0  No delivery", "S1  Danger only", "S2  Safety only", "S3  Both signals"]
        zoom = ax.inset_axes([0.545, 0.155, 0.405, 0.31])
        for i, (color, ls) in enumerate(specs):
            s = curves[(curves.region == city) & (curves["mode"] == f"S{i}")].sort_values("to_h")
            xv = np.r_[3, 3 + s.to_h.to_numpy() / 24]
            yv = np.r_[0, s["mean"].to_numpy()]
            ax.plot(xv, yv, lw=[1.2, 1.35, 1.35, 0.95][i], color=color, ls=ls)
            zoom.plot(xv[-5:], yv[-5:], lw=1.05, ls=ls, color=color)
        zoom.set_facecolor("#F9FAFC")
        zoom.set_xlim(16, 17)
        zoom.set_xticks([16, 16.5, 17], ["00:00", "12:00", "24:00"])
        zoom.set_yticks([53.2, 53.8, 54.4] if k == 0 else [67.4, 67.8, 68.2])
        zoom.set_ylim((53.02, 54.68) if k == 0 else (67.22, 68.36))
        zoom.set_title("September 16", weight="normal", fontsize=6.7, pad=2)
        for spine in zoom.spines.values():
            spine.set_visible(True)
            spine.set_color("#738393")
            spine.set_linewidth(0.42)
        zoom.tick_params(length=1.3, pad=1.2, labelsize=5.9, width=0.4)
        zoom.grid(True, color="#cdd6df", lw=0.32, ls=":")
        ax.set(xlim=(3, 17), xticks=np.arange(3, 18, 2), ylim=(0, 80), yticks=[0, 20, 40, 60, 80], ylabel="Cumulative evacuation (%)", xlabel="Day of September 2017")
        ax.legend([Line2D([], [], ls=ls, lw=1.22, color=c) for c, ls in specs], labels, loc="upper left", frameon=False, handlelength=2.1, handletextpad=0.55, borderpad=0.15, labelspacing=0.27, prop={"size": 6.8})

        axb = axs[1, k]
        axb.set_title(title_bot)
        d = effects[effects.region == city].set_index("contrast").loc[pairs]
        yv, sd = d["mean"].to_numpy(), d["std"].to_numpy()
        xx = np.array([0, 1.12, 2.12, 3.24, 4.24])
        axb.grid(False, axis="x")
        axb.bar(xx, yv, color=[NAVY, RED, RED, TEAL, TEAL], width=0.66, alpha=0.88, linewidth=0)
        axb.errorbar(xx, yv, yerr=sd, color="black", fmt="none", linewidth=0.67, capsize=2.25, capthick=0.67)
        for xp, val, err in zip(xx, yv, sd):
            axb.annotate(f"{val:+.3f}".replace("-", "−"), (xp, val + np.sign(val) * err), xytext=(0, 2 if val > 0 else -2), textcoords="offset points", va="bottom" if val > 0 else "top", ha="center", fontsize=7.35)
        axb.axhline(0, lw=0.57, color="black")
        axb.set(xlim=(-0.52, 4.76), ylim=(-0.48, 0.91), yticks=[-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8], ylabel="Final evacuation difference (pp)", xlabel="Paired delivery scenarios")
        axb.set_xticks(xx, [p.replace("-", "−") for p in pairs])
        axb.legend([Patch(facecolor=c, alpha=0.88) for c in [NAVY, RED, TEAL]], ["Add both signals", "Add danger signals", "Add safety signals"], loc="upper right", frameon=False, handlelength=1.55, handletextpad=0.55, borderpad=0.14, labelspacing=0.32, prop={"size": 6.8})
    _save_pdf(fig, "delivery.pdf")


def plot_timing_figure():
    """Render Figure 8 (timing.pdf)."""
    configure_paper_style()
    weather = pd.read_csv(PROCESSED_DIR / "county_wind_6h.csv")
    places = ["Monroe", "Miami-Dade", "Broward", "Collier", "Lee", "Palm Beach", "Hillsborough", "Brevard", "Duval"]
    cols = ["Key West", "Miami", "Fort Lauderdale", "Naples", "Fort Myers", "W. Palm Beach", "Tampa", "Cocoa Beach", "Jacksonville"]
    q = weather[(weather.county.isin(places)) & (weather.t < 9)].copy()
    q["step"] = q.t * 4 + q.hour // 6
    w = q.pivot(index="county", columns="step", values="p34_48").loc[places] * 100
    w.index = cols

    gaps = pd.read_csv(TABLES_DIR / "timing_summary.csv")
    x = gaps.query("train_seed in [0, @PRIMARY_SEED] and proxy == '6h' and point in ['start10', 'peak']").set_index(["point", "mode"])
    traffic = pd.read_csv(PROCESSED_DIR / "traffic_daily.csv")
    old = pd.read_csv(TABLES_DIR / "regional_daily_baseline.csv").query("mode == 'on'")
    new = pd.read_csv(TABLES_DIR / "regional_daily_s3.csv").query("mode == 'on' and train_seed == @PRIMARY_SEED")
    for label, df_src in [("previous", old), ("shared", new)]:
        traffic = traffic.merge(df_src.groupby(["region", "t"]).departures.mean().rename(label).reset_index(), on=["region", "t"], validate="1:1")
    for k in ["net_out", "previous", "shared"]:
        traffic[k + "_scale"] = traffic[k] / traffic.groupby("region")[k].transform("max") * 100

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    fig.subplots_adjust(top=0.94, left=0.13, right=0.988, bottom=0.093, hspace=0.48, wspace=0.27)
    h, j = axes[0]
    h.grid(False)
    h.set_title("(a) 48-Hour Probability of 34-kt Winds (%)")
    cmap = LinearSegmentedColormap.from_list("wind", ["#082e57", "#294c72", "#8a93a0", "#d6b871", "#ffe06c"])
    img = h.imshow(w.values, extent=(3, 12, 8.5, -0.5), aspect="auto", cmap=cmap, interpolation="nearest", vmin=0, vmax=100)
    h.set(yticks=range(len(cols)), xticks=np.arange(3.5, 12, 1.0), xticklabels=range(3, 12), xlabel="Day of September 2017")
    h.set_yticklabels(cols, fontsize=6.95)
    h.tick_params(length=0, pad=3)
    for sp in h.spines.values():
        sp.set_visible(False)
    pos = h.get_position()
    h.set_position([pos.x0, pos.y0, pos.width * 0.92, pos.height])
    cb = fig.colorbar(img, cax=fig.add_axes([pos.x1 - 0.023, pos.y0, 0.009, pos.height]), ticks=[0, 25, 50, 75, 100])
    cb.ax.tick_params(labelsize=6.4, length=1.7, pad=1.7)
    cb.outline.set_linewidth(0.38)

    j.set_title("(b) Tampa Lag Relative to the Florida Keys")
    modes = ["report", "S0", "S3", "ABM"]
    for k, (lab, c) in enumerate(zip(["Traffic report", "S0", "S3", "Rule-based ABM"], [TEAL, GRAY, NAVY, RED])):
        yy = np.array([x.loc[pt, "S0"]["target"] if k == 0 else x.loc[pt, modes[k]]["gap_mean"] for pt in ["start10", "peak"]])
        xx = np.arange(2) + (k - 1.5) * 0.20
        j.bar(xx, yy, color=c, width=0.192, label=lab, alpha=0.96)
        for xp, yp in zip(xx, yy):
            j.text(xp, yp + 1.8, f"{yp:g}", ha="center", va="bottom", fontsize=6.8)
    j.set(xticks=[0, 1], xticklabels=["Onset", "Peak"], ylabel="Time difference (h)", ylim=(0, 122), yticks=[0, 20, 40, 60, 80, 100])
    j.grid(False, axis="x")
    j.legend(loc="upper center", ncol=2, handlelength=1.4, columnspacing=1.1, fontsize=6.6)

    for ax, region, title in zip(axes[1], ["Keys", "Tampa"], ["(c) Florida Keys", "(d) Tampa"]):
        d = traffic[traffic.region == region].sort_values("t")
        days = d.t + 3
        ax.set_title(title)
        ax.axhline(0, color=GRAY, lw=0.55)
        ax.bar(days, d.net_out_scale, width=0.67, color=TEAL, alpha=0.34, label="Net road outflow")
        ax.plot(days, d.previous_scale, ls="--", color=RED, marker="^", ms=3.8, label="Daily model")
        ax.plot(days, d.shared_scale, color=NAVY, marker="o", ms=3.5, label="Evac-SLM (S3)")
        ax.set(xlim=(2.48, 10.52), ylim=(-9, 136), xticks=range(3, 11), yticks=[0, 25, 50, 75, 100, 125], xlabel="Day of September 2017", ylabel="Share of series peak (%)")
        handles, labels = ax.get_legend_handles_labels()
        ax.legend([handles[i] for i in [2, 0, 1]], [labels[i] for i in [2, 0, 1]], loc="upper left", ncol=2, fontsize=6.45, columnspacing=0.9, handlelength=1.6)
    _save_pdf(fig, "timing.pdf")


def plot_stepwise_figure():
    """Render Supplementary Figure S1 (stepwise.pdf) with stages A0-A4."""
    df = pd.read_csv(TABLES_DIR / "stepwise_source.csv", parse_dates=["interval_start"])
    src_stages = ["S0", "S1", "S2", "S3", "S4"]
    regions_map = {"Overall": "Overall", "Keys": "Florida Keys", "Tampa": "Tampa"}
    order = pd.MultiIndex.from_product([list(regions_map), src_stages, range(56)], names=["region", "stage", "step"])
    df = df.set_index(["region", "stage", "step"]).loc[order]
    rates = df.rate_pct.to_numpy().reshape(3, 5, 56)
    deltas = df.delta_pp.to_numpy().reshape(3, 5, 56)[:, 1:]
    stages = [f"A{i}" for i in range(5)]

    def val_label(x, signed=False):
        q = Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
        return ("+" if signed and q > 0 else "") + str(q).replace("-", "−")

    plt.rcdefaults()
    mpl.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white"})
    rate_cmap, change_cmap = mpl.colormaps["Blues"], mpl.colormaps["RdBu_r"]
    rate_scale = Normalize(vmin=0, vmax=80)
    change_scale = AsinhNorm(linear_width=0.10, vmin=-70, vmax=70)

    width, height = 518, 340
    left, right, start_y = 37, 283, 49
    block_h, day = 80, 13.5
    block_w = day * 14
    inches = 180 / 25.4
    unit = inches * 72 / width
    fig = plt.figure(figsize=(inches, inches * height / width))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    ink = "#141414"

    def label(x, y, s, size=8, bold=False, color=ink, align="center", angle=0):
        ax.text(x, y, s, fontsize=size * unit, weight="bold" if bold else "normal", color=color, va="center", ha=align, rotation=angle)

    def rect(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, linewidth=0, fc=color, snap=False))

    def rule(x0, y0, x1, y1, color="#677884", lw=0.48):
        ax.plot([x0, x1], [y0, y1], color=color, lw=lw * unit, solid_capstyle="butt", snap=False)

    label(left - 13, 12, "(a)  Cumulative Evacuation Rate (%)", 8.8, True, align="left")
    label(right - 19, 12, "(b)  Change from the Previous Stage (pp)", 8.8, True, align="left")

    for k in range(240):
        rect(left + k * (block_w / 240), 22, block_w / 239, 5.8, rate_cmap(k / 239))
        rect(right + k * (block_w / 240), 22, block_w / 239, 5.8, change_cmap(k / 239))
    for v in (0, 20, 40, 60, 80):
        xx = left + block_w * float(rate_scale(v))
        rule(xx, 27.8, xx, 30.2)
        label(xx, 35.8, str(v), 7.2)
    for v in (-70, -10, -1, -0.2, 0, 0.2, 1, 10, 70):
        xx = right + block_w * float(change_scale(v))
        rule(xx, 27.8, xx, 30.2)
        label(xx, 35.8, str(v).replace("-", "−"), 7.0)
    label(left + block_w + 20, 25, "Final", 7.3, True)
    label(left + block_w + 20, 35.5, "(%)", 7.1, color="#4d5b65")
    label(right + block_w + 23, 25, "Final Δ", 7.3, True)
    label(right + block_w + 23, 35.5, "(pp)", 7.1, color="#4d5b65")

    pitch = block_h / 5
    for idx_r, reg_title in enumerate(regions_map.values()):
        y0 = start_y + idx_r * 93
        label(10.5, y0 + block_h / 2, reg_title, 8.3, True, angle=90)
        for row_i, stg in enumerate(stages):
            ry = y0 + row_i * pitch
            label(left - 5.5, ry + pitch / 2, stg, 7.6, align="right")
            for step in range(56):
                rect(left + step * (day / 4), ry + 0.4, day / 4 + 0.05, pitch - 0.8, rate_cmap(rate_scale(rates[idx_r, row_i, step])))
            label(left + block_w + 20, ry + pitch / 2, val_label(rates[idx_r, row_i, -1]), 7.4)
        for row_i in range(4):
            mid = y0 + (row_i + 1) * pitch
            dy = 0.409 * pitch
            x0, x1, x2, x3 = right - 19.2, right - 15.4, right - 10.8, right - 6.0
            ax.plot([x0, x1, x2, x1, x0], [mid - dy, mid - dy, mid, mid + dy, mid + dy], color="#778b97", lw=0.72 * unit, solid_joinstyle="round", solid_capstyle="butt", snap=False)
            rule(x2, mid, x3, mid, "#778b97", 0.72)
            cy = mid - pitch / 2
            for step in range(56):
                rect(right + step * (day / 4), cy + 0.5, day / 4 + 0.05, pitch - 1.0, change_cmap(change_scale(deltas[idx_r, row_i, step])))
            fin = deltas[idx_r, row_i, -1]
            label(right + block_w + 23, mid, val_label(fin, signed=True), 7.4, True, color="#9e2a2b" if fin > 0 else "#1f5a8a")

    bottom = start_y + 2 * 93 + block_h
    for base_x in (left, right):
        for d_idx in range(14):
            xx = base_x + (d_idx + 0.5) * day
            label(xx, bottom + 9.5, str(3 + d_idx), 7.1)
        label(base_x + block_w / 2, bottom + 21.5, "September 2017", 7.8)
    _save_pdf(fig, "stepwise.pdf", tight=False)


def build_all_figures():
    plot_overview_figure()
    try:
        plot_gis_figures()
    except ImportError:
        print("Skipping GIS map regeneration (install pyproj and shapely to rebuild gis-*.pdf).")
    plot_synthetic_figure()
    plot_behavior_figure()
    plot_delivery_figure()
    plot_timing_figure()
    plot_stepwise_figure()
    print(f"Generated manuscript PDF figures in {FIGURES_DIR}")


if __name__ == "__main__":
    build_all_figures()
