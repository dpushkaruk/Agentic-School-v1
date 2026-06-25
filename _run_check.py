import os, re, json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.colors import LinearSegmentedColormap

warnings.filterwarnings("ignore")

# ---- House theme: red + black/white, no hard grid, big bold left titles -----
RED, DARK, MUTE = "#c1121f", "#1a1a1a", "#9a9a9a"
RED_CMAP = LinearSegmentedColormap.from_list(
    "kr", ["#ffffff", "#f3a3a3", "#d83a3a", "#7d0a0a", "#1a1a1a"])
DIV_CMAP = LinearSegmentedColormap.from_list(
    "krdiv", ["#1a1a1a", "#ffffff", "#c1121f"])
sns.set_style("white")
plt.rcParams.update({
    "figure.figsize": (11, 5),
    "figure.dpi": 110,
    "font.family": "DejaVu Sans",
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": MUTE,
    "axes.linewidth": 0.8,
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.titlecolor": DARK,
    "axes.titlelocation": "left",
    "axes.titlepad": 12,
    "axes.labelcolor": DARK,
    "axes.labelsize": 11,
    "xtick.color": DARK,
    "ytick.color": DARK,
})

PROJ = os.getcwd()
DATA_DIR = os.path.join(PROJ, "data")
MODEL_DIR = os.path.join(PROJ, "model")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

CSV_PATH = os.path.join(DATA_DIR, "official_data_en.csv")
RAW_URL = ("https://raw.githubusercontent.com/Vadimkin/"
           "ukrainian-air-raid-sirens-dataset/main/datasets/official_data_en.csv")
BIN_MINUTES = 30
print("Project dir:", PROJ)

import requests

if (not os.path.exists(CSV_PATH)) or os.path.getsize(CSV_PATH) < 1_000_000:
    print("Downloading real dataset ...")
    try:
        resp = requests.get(RAW_URL, timeout=90)
        resp.raise_for_status()
    except Exception as e:
        raise RuntimeError(
            "FATAL: could not download the real air-raid dataset "
            "(real-download-only mode; no synthetic fallback).\n"
            f"URL: {RAW_URL}\nError: {e}"
        )
    with open(CSV_PATH, "wb") as f:
        f.write(resp.content)
    print(f"Saved {len(resp.content)/1e6:.1f} MB -> {CSV_PATH}")
else:
    print(f"Using cached dataset ({os.path.getsize(CSV_PATH)/1e6:.1f} MB)")

raw = pd.read_csv(CSV_PATH)
print("Raw shape:", raw.shape, "| columns:", list(raw.columns))

def _find(cols, pattern):
    for c in cols:
        if re.search(pattern, c, re.I):
            return c
    return None

col_region = _find(raw.columns, r"oblast|region")
col_start  = _find(raw.columns, r"start")
col_end    = _find(raw.columns, r"finish|end")
assert col_region and col_start and col_end, f"Column auto-detect failed: {list(raw.columns)}"
print(f"Detected -> region='{col_region}'  start='{col_start}'  end='{col_end}'")

df = raw[[col_region, col_start, col_end]].copy()
df.columns = ["region", "started_at", "finished_at"]
df["region"] = df["region"].astype(str).str.strip()
df["started_at"]  = pd.to_datetime(df["started_at"],  utc=True, errors="coerce")
df["finished_at"] = pd.to_datetime(df["finished_at"], utc=True, errors="coerce")

df = df.dropna(subset=["region", "started_at"])
df = df[df["region"].str.len() > 1]
df = df[~df["region"].str.lower().isin(["nan", "none", "test"])]
# open alerts (missing end) -> impute a 40-min onset window so the bin still counts
df["finished_at"] = df["finished_at"].fillna(df["started_at"] + pd.Timedelta(minutes=40))
df = df[df["finished_at"] > df["started_at"]]
df["duration_min"] = (df["finished_at"] - df["started_at"]).dt.total_seconds() / 60.0
df = df[df["duration_min"] <= 24 * 60]                       # drop data-artifact mega-alerts
df = df.sort_values("started_at").reset_index(drop=True)

print("Clean intervals:", df.shape[0])
print("Date range:", df["started_at"].min(), "->", df["started_at"].max())
print("Distinct regions:", df["region"].nunique())
df.head()

t0 = df["started_at"].min().floor(f"{BIN_MINUTES}min")
t1 = df["finished_at"].max().ceil(f"{BIN_MINUTES}min")
bins = pd.date_range(t0, t1, freq=f"{BIN_MINUTES}min", tz="UTC")
n_bins = len(bins)
regions = sorted(df["region"].unique().tolist())
ridx = {r: i for i, r in enumerate(regions)}
print(f"Grid: {n_bins:,} bins x {len(regions)} regions = {n_bins*len(regions):,} cells")

step_ns = BIN_MINUTES * 60 * 1_000_000_000
b0 = bins[0].value
s_ns = df["started_at"].dt.tz_localize(None).values.astype("datetime64[ns]").astype("int64")
e_ns = df["finished_at"].dt.tz_localize(None).values.astype("datetime64[ns]").astype("int64")
s_idx = np.clip((s_ns - b0) // step_ns, 0, n_bins - 1)
e_idx = np.clip((e_ns - b0) // step_ns, 0, n_bins - 1)
r_idx = df["region"].map(ridx).to_numpy()

active = np.zeros((n_bins, len(regions)), dtype=np.int8)
for si, ei, ri in zip(s_idx, e_idx, r_idx):
    active[si:ei + 1, ri] = 1

panel = pd.DataFrame(active, index=bins, columns=regions)
panel.index.name = "bin"
print("Panel shape:", panel.shape, "| overall active rate:",
      round(active.mean(), 4))

# Persist the FULL panel (all regions / all time) for reference
panel.to_pickle(os.path.join(DATA_DIR, "panel_full.pkl"))
panel.iloc[:3, :6]

FRONTLINE = ["Luhanska oblast", "Donetska oblast", "Dnipropetrovska oblast",
             "Sumska oblast", "Kharkivska oblast", "Zaporizka oblast", "Khersonska oblast"]
ANALYSIS_DAYS = 365
cutoff = t1 - pd.Timedelta(days=ANALYSIS_DAYS)

focus_regions = [r for r in regions if r not in FRONTLINE]
panel = panel.loc[panel.index >= cutoff, focus_regions]
df = df[(df["started_at"] >= cutoff) & (~df["region"].isin(FRONTLINE))].reset_index(drop=True)
regions = focus_regions

print(f"Focus window : {cutoff.date()} -> {t1.date()}  ({ANALYSIS_DAYS} days)")
print(f"Excluded     : {len(FRONTLINE)} frontline oblasts")
print(f"Focus panel  : {panel.shape}  | {len(regions)} regions"
      f"  | active rate {panel.to_numpy().mean():.4f}")

# Persist focused panel for the model + app
panel.to_pickle(os.path.join(DATA_DIR, "panel.pkl"))
meta = {"bin_minutes": BIN_MINUTES, "regions": regions,
        "t0": str(panel.index.min()), "t1": str(panel.index.max()),
        "n_bins": int(panel.shape[0]), "excluded_frontline": FRONTLINE,
        "analysis_days": ANALYSIS_DAYS}
with open(os.path.join(MODEL_DIR, "panel_meta.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

bin_h = BIN_MINUTES / 60
any_active = (panel.sum(axis=1) > 0).astype(int)            # >=1 monitored region active
daily_hours = (any_active.groupby(any_active.index.normalize()).sum() * bin_h)

ax = daily_hours.plot(color=RED, lw=1.3)
ax.fill_between(daily_hours.index, daily_hours.values, color=RED, alpha=0.12)
ax.axhline(daily_hours.mean(), color=DARK, ls="--", lw=1,
           label=f"mean {daily_hours.mean():.1f} h/day")
ax.set_title("Hours per day Ukraine was under air-raid alert")
ax.set_ylabel("hours under alert / day"); ax.set_xlabel("")
ax.set_ylim(0, 24); ax.legend(frameon=False)
plt.tight_layout(); plt.show()

region_hours = (df.groupby("region")["duration_min"].sum() / 60).sort_values(ascending=False)
top = region_hours.head(20)
ax = top[::-1].plot(kind="barh", color=DARK)
ax.set_title("Cumulative hours under air-raid alert (top 20 regions)")
ax.set_xlabel("hours"); ax.set_ylabel("")
plt.tight_layout(); plt.show()
region_hours.head(10).round(0)

ph = panel.copy()
ph_hour = ph.groupby(ph.index.hour).mean()
focus = region_hours.head(18).index.tolist()
plt.figure(figsize=(12, 7))
sns.heatmap(ph_hour[focus].T, cmap=RED_CMAP, cbar_kws={"label": "active fraction"})
plt.title("Active fraction by hour-of-day (UTC) — top 18 regions")
plt.xlabel("hour of day (UTC)"); plt.ylabel("")
plt.tight_layout(); plt.show()

dow = panel.mean(axis=1).groupby(panel.index.dayofweek).mean()
dow.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
ax = dow.plot(kind="bar", color=RED)
ax.set_title("National avg active fraction by day-of-week")
ax.set_ylabel("active fraction"); ax.set_xlabel("")
plt.xticks(rotation=0); plt.tight_layout(); plt.show()

d = df["duration_min"].clip(upper=300)
ax = d.plot(kind="hist", bins=60, color=RED, edgecolor="white", linewidth=0.3)
ax.set_title("Air-raid alert duration distribution")
ax.set_xlabel("duration (minutes)")
plt.axvline(d.median(), color=DARK, ls="--", lw=1, label=f"median {d.median():.0f}m")
plt.legend(); plt.tight_layout(); plt.show()

dfm = df.copy()
dfm["month"] = dfm["started_at"].dt.to_period("M").dt.to_timestamp()
rm = (dfm.groupby(["region", "month"])["duration_min"].sum() / 60).unstack(fill_value=0)
rm = rm.loc[region_hours.head(15).index]
plt.figure(figsize=(13, 6))
sns.heatmap(rm, cmap=RED_CMAP, cbar_kws={"label": "alert hours / month"})
plt.title("Monthly alert-hours by region (top 15)")
plt.xlabel(""); plt.ylabel("")
plt.tight_layout(); plt.show()

focus2 = region_hours.head(16).index.tolist()
corr = panel[focus2].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, cmap=DIV_CMAP, center=0, square=True,
            cbar_kws={"label": "active-state correlation"})
plt.title("Simultaneous-alert correlation (top 16 regions)")
plt.tight_layout(); plt.show()

A = panel.to_numpy().astype(np.float32)
onset = np.zeros_like(A); onset[1:] = ((A[1:] == 1) & (A[:-1] == 0))
bfut = np.zeros_like(A); bfut[:-1] = A[1:]                      # active in next bin
base = bfut.mean(axis=0)                                        # per-region base rate
co = onset.T @ bfut                                             # [a,b] joint counts
onset_n = onset.sum(axis=0)
cond = co / np.maximum(onset_n[:, None], 1)                     # P(bfut_b | onset_a)
lift = cond / np.maximum(base[None, :], 1e-9)

rows = []
R = len(regions)
for a in range(R):
    if onset_n[a] < 60:                                        # require support
        continue
    for b in range(R):
        if a == b or base[b] < 1e-4:
            continue
        rows.append((regions[a], regions[b], onset_n[a], cond[a, b], lift[a, b]))
cas = (pd.DataFrame(rows, columns=["from", "to", "onsets_A", "P(B|A)", "lift"])
       .sort_values("lift", ascending=False).head(15).reset_index(drop=True))
print("Top cascade corridors (A -> B within 30 min):")
display(cas.round({"P(B|A)": 3, "lift": 2}))

lab = (cas["from"].str.replace(" oblast", "") + "  →  " + cas["to"].str.replace(" oblast", ""))
plt.figure(figsize=(10, 6))
plt.barh(lab[::-1], cas["lift"][::-1], color=RED)
plt.title("Top air-raid cascade corridors by lift (next 30 min)")
plt.xlabel("lift over base rate")
plt.tight_layout(); plt.show()
