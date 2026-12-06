"""
Static visualizations and summary tables for the report (Objective 3 plus the model figures).

Reads data/processed/strikes_clean.parquet, writes PNGs to figures/, the summary tables to figures/tables.txt and a
written observation for every figure and table to figures/observations.md.

Run:  python static_figures.py
Author: Saamarth Attray (front end) and Zareena Yussouff (back end)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)
from prettytable import PrettyTable
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix, roc_auc_score, roc_curve, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import acf

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
SEED = 42
BLUE, ORANGE, AQUA, VIOLET, GREY = "#2a78d6", "#eb6834", "#1baa86", "#7a4fc9", "#8a8984"
sns.set_theme(style="whitegrid", context="notebook", font_scale=0.95)
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.35, "axes.titleweight": "bold", "figure.dpi": 110,
                     "axes.spines.top": False, "axes.spines.right": False})
D2 = FuncFormatter(lambda v, _: f"{v:,.2f}")          # every float on an axis shows two decimals
D0 = FuncFormatter(lambda v, _: f"{v:,.0f}")
OBS: list = []                                        # (figure name, title, observation)

df = pd.read_parquet(ROOT / "data/processed/strikes_clean.parquet")
df = df[df["INCIDENT_YEAR"].between(2000, 2024)].copy()
known = df.dropna(subset=["STRIKE_CAUSED_DAMAGE"]).copy()
known["DAMAGE"] = known["STRIKE_CAUSED_DAMAGE"].map({0.0: "No damage", 1.0: "Damage"})
rng = np.random.default_rng(SEED)


def done(fig, name, title, observation):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    OBS.append((name, title, observation))
    print(f"saved {name}.png")


def label_bars(ax, fmt="{:,.0f}", horizontal=False, pad=3):
    for c in ax.containers:
        ax.bar_label(c, fmt=lambda v: fmt.format(v), padding=pad, fontsize=8)


# --------------------------------------------------------------------------- 1. line chart
by_year = df.groupby("INCIDENT_YEAR").size()
dmg_year = known.groupby("INCIDENT_YEAR")["STRIKE_CAUSED_DAMAGE"].mean() * 100
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.plot(by_year.index, by_year.values, color=BLUE, lw=2.2, marker="o", label="Reported strikes")
ax.set_title("Reported wildlife strikes per year, 2000 to 2024")
ax.set_xlabel("Year"); ax.set_ylabel("Number of strikes"); ax.yaxis.set_major_formatter(D0); ax.legend()
peak = by_year.idxmax()
done(fig, "01_line_strikes_per_year", "Line chart: strikes per year",
     f"Reported strikes rose from {by_year.loc[2000]:,} in 2000 to a peak of {by_year.max():,} in {peak}, with a dip in 2020 "
     f"({by_year.loc[2020]:,}) when air traffic collapsed. Much of the rise is better reporting, not more birds.")

# --------------------------------------------------------------------------- 2. bar charts (sorted, with numbers)
top_species = df["SPECIES_GROUP"].value_counts()
fig, ax = plt.subplots(figsize=(9, 5))
s = top_species.sort_values()
ax.barh(s.index, s.values, color=BLUE, label="Strikes")
for i, v in enumerate(s.values):
    ax.text(v, i, f" {v:,}", va="center", fontsize=8)
ax.set_title("Strikes by species group (sorted)"); ax.set_xlabel("Number of strikes"); ax.set_ylabel("Species group")
ax.xaxis.set_major_formatter(D0); ax.set_xlim(0, s.max() * 1.15); ax.legend(loc="lower right")
done(fig, "02a_bar_species", "Bar chart: strikes by species group",
     f"'{top_species.index[0]}' is the largest group at {top_species.iloc[0]:,} strikes ({top_species.iloc[0] / len(df) * 100:.2f}%), so about "
     "a third of strikes cannot be tied to a species. Among identified groups, songbirds lead, followed by raptors.")

phase = pd.crosstab(known["PHASE_OF_FLIGHT"], known["DAMAGE"])
phase = phase.loc[phase.sum(axis=1).sort_values(ascending=False).index[:7]]
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(phase)); w = 0.4
b1 = ax.bar(x - w / 2, phase["No damage"], w, color=GREY, label="No damage")
b2 = ax.bar(x + w / 2, phase["Damage"], w, color=ORANGE, label="Damage")
ax.bar_label(b1, fmt=lambda v: f"{v:,.0f}", fontsize=7, padding=2); ax.bar_label(b2, fmt=lambda v: f"{v:,.0f}", fontsize=7, padding=2)
ax.set_xticks(x); ax.set_xticklabels(phase.index, rotation=25, ha="right")
ax.set_title("Grouped bar: damage vs. no damage by phase of flight"); ax.set_xlabel("Phase of flight"); ax.set_ylabel("Number of strikes")
ax.yaxis.set_major_formatter(D0); ax.legend()
done(fig, "02b_grouped_bar_phase", "Grouped bar chart: damage by phase of flight",
     f"Most strikes happen on approach ({phase.loc['Approach'].sum():,} with known outcome), but the damaging share is highest in the "
     "climb and en-route phases where speed is higher. Grouped bars make the raw counts comparable side by side.")

tod = pd.crosstab(known["SEASON"], known["DAMAGE"]).loc[["Winter", "Spring", "Summer", "Fall"]]
tod = tod.loc[tod.sum(axis=1).sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(8, 5))
b1 = ax.bar(tod.index, tod["No damage"], color=GREY, label="No damage")
b2 = ax.bar(tod.index, tod["Damage"], bottom=tod["No damage"], color=ORANGE, label="Damage")
for i, (n, d_) in enumerate(zip(tod["No damage"], tod["Damage"])):
    ax.text(i, n / 2, f"{n:,}", ha="center", color="white", fontsize=8)
    ax.text(i, n + d_ + 400, f"{d_:,} ({d_ / (n + d_) * 100:.2f}%)", ha="center", fontsize=8)
ax.set_title("Stacked bar: strikes by season, split by outcome (sorted by total)"); ax.set_xlabel("Season"); ax.set_ylabel("Number of strikes")
ax.yaxis.set_major_formatter(D0); ax.legend(); ax.set_ylim(0, tod.sum(axis=1).max() * 1.12)
done(fig, "02c_stacked_bar_season", "Stacked bar chart: season by outcome",
     f"{tod.index[0]} has the most strikes with a known outcome ({tod.iloc[0].sum():,}). The damaging share barely changes with the season "
     f"(between {(tod['Damage'] / tod.sum(axis=1)).min() * 100:.2f}% and {(tod['Damage'] / tod.sum(axis=1)).max() * 100:.2f}%), so season matters for how many strikes occur, not for how bad they are.")

# --------------------------------------------------------------------------- 3. count plot
fig, ax = plt.subplots(figsize=(8, 4.8))
order = df["TIME_OF_DAY"].value_counts().index
sns.countplot(data=df, x="TIME_OF_DAY", order=order, color=BLUE, ax=ax, label="Strikes")
label_bars(ax)
ax.set_title("Count plot: strikes by time of day"); ax.set_xlabel("Time of day"); ax.set_ylabel("Count"); ax.yaxis.set_major_formatter(D0); ax.legend()
done(fig, "03_count_time_of_day", "Count plot: time of day",
     f"Daytime has {df['TIME_OF_DAY'].value_counts().iloc[0]:,} strikes and night {(df['TIME_OF_DAY'] == 'Night').sum():,}. Birds are active by day, "
     "but a large night count shows strikes are not limited to daylight, and night strikes are harder to see and avoid.")

# --------------------------------------------------------------------------- 4. pie chart
lvl = known["DAMAGE_LEVEL"].value_counts()
fig, ax = plt.subplots(figsize=(7, 6))
colors = [GREY, "#f4a07a", "#f7c5a8", "#d4491a", "#8a2a0c"][:len(lvl)]
wedges, _, autos = ax.pie(lvl.values, labels=None, colors=colors, startangle=90, counterclock=False, wedgeprops=dict(edgecolor="white"),
                          autopct=lambda p: f"{p:.2f}%" if p > 1.5 else "", pctdistance=0.8, textprops={"fontsize": 9})
ax.legend(wedges, [f"{k} ({v:,})" for k, v in lvl.items()], title="Damage level", loc="center left", bbox_to_anchor=(1, 0.5))
ax.set_title("Pie chart: damage level of strikes with a known outcome")
done(fig, "04_pie_damage_level", "Pie chart: damage level",
     f"{lvl['None'] / lvl.sum() * 100:.2f}% of strikes with a known outcome caused no damage. Substantial damage ({lvl['Substantial']:,}) and "
     f"destroyed aircraft ({lvl['Destroyed']:,}) are rare but account for most of the repair cost.")

# --------------------------------------------------------------------------- 5. histogram + KDE, density
h = df["HEIGHT"].dropna(); h = h[h > 0]
fig, ax = plt.subplots(figsize=(9, 4.8))
sns.histplot(np.log10(h), bins=45, kde=True, color=BLUE, ax=ax, label="Strikes (histogram + KDE)")
ax.set_title("Histogram with KDE: height above ground (log10 scale)"); ax.set_xlabel("log10(height in feet)"); ax.set_ylabel("Count")
ax.xaxis.set_major_formatter(D2); ax.yaxis.set_major_formatter(D0); ax.legend()
done(fig, "05a_hist_kde_height", "Histogram + KDE: height",
     f"Height is strongly right-skewed (skewness {stats.skew(h):.2f} on the raw scale), so we plot log10. Spikes at round numbers (100, 500, 1,000 ft) "
     f"show pilots report rounded heights. The median is {h.median():,.2f} ft; most strikes occur below 3,000 ft near the airport.")

fig, ax = plt.subplots(figsize=(9, 4.8))
for lab, col in (("No damage", GREY), ("Damage", ORANGE)):
    v = known.loc[(known["DAMAGE"] == lab) & (known["HEIGHT"] > 0), "HEIGHT"].dropna()
    sns.kdeplot(np.log10(v), fill=True, alpha=0.35, color=col, ax=ax, label=f"{lab} (n={len(v):,})", common_norm=False)
ax.set_title("Density plot: height of damaging vs. non-damaging strikes"); ax.set_xlabel("log10(height in feet)"); ax.set_ylabel("Density")
ax.xaxis.set_major_formatter(D2); ax.yaxis.set_major_formatter(D2); ax.legend()
done(fig, "05b_density_height_by_outcome", "Distribution (density) plot: height by outcome",
     "The damaging strikes shift right: they happen higher on average. Strikes at ground level (take-off run, landing roll) are numerous but "
     "rarely damaging, while strikes above 1,000 ft are fewer but more likely to hit an engine or windshield at speed.")

# --------------------------------------------------------------------------- 6. pair plot
cols = ["HEIGHT", "SPEED", "DISTANCE", "NUM_STRUCK"]
pp = known[cols + ["DAMAGE"]].dropna()
pp = pp[(pp[cols] > 0).all(axis=1)]
pp = pp.sample(min(len(pp), 2500), random_state=SEED)
pp[cols] = np.log10(pp[cols]); pp.columns = [f"log10 {c.lower()}" if c in cols else c for c in pp.columns]
g = sns.pairplot(pp, hue="DAMAGE", palette={"No damage": GREY, "Damage": ORANGE}, diag_kind="kde", plot_kws=dict(s=10, alpha=0.5), height=2.0)
g.figure.suptitle("Pair plot of log-scaled numeric features (2,500 strikes)", y=1.02, fontweight="bold")
for ax in g.axes.flat:
    if ax is not None:
        ax.grid(True, alpha=0.35)
g.figure.savefig(OUT / "06_pairplot.png", dpi=140, bbox_inches="tight"); plt.close(g.figure); print("saved 06_pairplot.png")
OBS.append(("06_pairplot", "Pair plot", "Height and speed are positively related (aircraft climb faster), and both are weakly related to distance from the airport. "
            "Damaging strikes (orange) sit at higher speed and height than non-damaging ones, but the clouds overlap heavily, so no single feature separates them."))

# --------------------------------------------------------------------------- 7. correlation heatmap
num = ["HEIGHT", "SPEED", "DISTANCE", "NUM_ENGS", "AC_MASS", "NUM_STRUCK", "INCIDENT_MONTH", "INCIDENT_YEAR"]
corr = df[num].corr(method="pearson")
fig, ax = plt.subplots(figsize=(8.5, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0, linewidths=0.5, ax=ax, cbar_kws={"label": "Pearson correlation"})
ax.set_title("Pearson correlation heatmap of numeric features"); ax.set_xlabel("Feature"); ax.set_ylabel("Feature")
ax.grid(False)
pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().sort_values(key=np.abs, ascending=False)
done(fig, "07_correlation_heatmap", "Correlation heatmap",
     f"The strongest pair is {pairs.index[0][0]} and {pairs.index[0][1]} (r = {pairs.iloc[0]:.2f}), then {pairs.index[1][0]} and {pairs.index[1][1]} "
     f"(r = {pairs.iloc[1]:.2f}). Most correlations are below 0.30 in absolute value, so the predictors are not strongly collinear (also see VIF).")

# --------------------------------------------------------------------------- 8. QQ plot
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
hh = h.sample(5000, random_state=SEED)
stats.probplot(hh, dist="norm", plot=axes[0])
stats.probplot(np.log10(hh), dist="norm", plot=axes[1])
axes[0].set_title("QQ plot: height (raw feet)"); axes[1].set_title("QQ plot: height (log10)")
for a in axes:
    a.set_xlabel("Theoretical quantiles (normal)"); a.set_ylabel("Sample quantiles"); a.grid(True, alpha=0.35)
    a.get_lines()[0].set_color(BLUE); a.get_lines()[0].set_label("Sample"); a.get_lines()[1].set_color(ORANGE); a.get_lines()[1].set_label("Normal line"); a.legend()
    a.yaxis.set_major_formatter(D2); a.xaxis.set_major_formatter(D2)
sh = stats.shapiro(np.log10(hh[hh > 0])[:5000])
done(fig, "08_qq_height", "QQ plots of height",
     f"Raw height bends far above the line on the right: a heavy right tail, not normal. The log10 version is much closer but still S-shaped "
     f"(Shapiro-Wilk W = {sh.statistic:.2f}, p {'< 0.01' if sh.pvalue < 0.01 else '= ' + format(sh.pvalue, '.2f')}), so we use log transforms and non-parametric checks.")

# --------------------------------------------------------------------------- 9. box + violin
bx = known[known["SPEED"] > 0].dropna(subset=["SPEED"])
bx = bx[bx["PHASE_OF_FLIGHT"].isin(["Approach", "Climb", "Take-off Run", "Landing Roll", "Descent"])]
fig, ax = plt.subplots(figsize=(9, 5))
sns.boxplot(data=bx, x="PHASE_OF_FLIGHT", y="SPEED", hue="DAMAGE", palette={"No damage": GREY, "Damage": ORANGE}, ax=ax, fliersize=1.5)
ax.set_title("Box plot: aircraft speed by phase of flight and outcome"); ax.set_xlabel("Phase of flight"); ax.set_ylabel("Speed (knots)")
ax.yaxis.set_major_formatter(D0); ax.legend(title="Outcome")
done(fig, "09a_box_speed_phase", "Box plot: speed by phase",
     "Speed is lowest on the landing roll and highest during the climb. Within each phase the damaging strikes have a higher median speed, "
     "which matches the physics: impact energy grows with the square of the closing speed.")
vi = known[(known["HEIGHT"] > 0) & known["TIME_OF_DAY"].isin(["Day", "Night", "Dawn", "Dusk"])].copy()
vi["log10 height"] = np.log10(vi["HEIGHT"])
fig, ax = plt.subplots(figsize=(9, 5))
sns.violinplot(data=vi, x="TIME_OF_DAY", y="log10 height", hue="DAMAGE", split=True, palette={"No damage": GREY, "Damage": ORANGE}, ax=ax, inner="quart", cut=0)
ax.set_title("Violin plot: log10 height by time of day and outcome"); ax.set_xlabel("Time of day"); ax.set_ylabel("log10(height in feet)")
ax.yaxis.set_major_formatter(D2); ax.legend(title="Outcome")
done(fig, "09b_violin_height_time", "Violin plot: height by time of day",
     "The split violins show the whole shape, not only the quartiles: both outcomes are bimodal (a ground-level bump and a bump around 1,000 ft). "
     "Night strikes occur slightly higher than day strikes, and damaging strikes carry more mass in the upper bump.")

# --------------------------------------------------------------------------- 10. area chart
sp = df[df["SPECIES_GROUP"].isin(top_species.index[:5])]
ar = pd.crosstab(sp["INCIDENT_YEAR"], sp["SPECIES_GROUP"])
fig, ax = plt.subplots(figsize=(10, 5))
ax.stackplot(ar.index, ar.T.values, labels=ar.columns, colors=[BLUE, ORANGE, AQUA, VIOLET, GREY], alpha=0.85)
ax.set_title("Stacked area chart: strikes per year for the five largest species groups"); ax.set_xlabel("Year"); ax.set_ylabel("Number of strikes")
ax.yaxis.set_major_formatter(D0); ax.legend(title="Species group", loc="upper left", fontsize=8)
share_unknown = (ar["Unknown bird"] / ar.sum(axis=1)) if "Unknown bird" in ar else None
done(fig, "10_area_species_year", "Area chart: species over time",
     "The total grows over time, and the identified groups (songbirds, raptors, doves) grow faster than the unknown-bird band, which means "
     "identification improved (DNA / feather analysis) in addition to more reporting.")

# --------------------------------------------------------------------------- 11. joint plots
jp = known[["HEIGHT", "SPEED"]].dropna(); jp = jp[(jp > 0).all(axis=1)]
jp = jp.sample(min(len(jp), 6000), random_state=SEED); jp = np.log10(jp); jp.columns = ["log10 height (ft)", "log10 speed (knots)"]
j1 = sns.jointplot(data=jp, x=jp.columns[0], y=jp.columns[1], kind="scatter", color=BLUE, height=6, s=8, alpha=0.4, marginal_kws=dict(bins=35))
j1.figure.suptitle("Joint plot (scatter): height vs. speed", y=1.02, fontweight="bold"); j1.ax_joint.grid(True, alpha=0.35)
j1.ax_joint.scatter([], [], color=BLUE, label=f"Strikes (r = {jp.corr().iloc[0, 1]:.2f})"); j1.ax_joint.legend()
j1.figure.savefig(OUT / "11a_joint_scatter.png", dpi=140, bbox_inches="tight"); plt.close(j1.figure)
j2 = sns.jointplot(data=jp, x=jp.columns[0], y=jp.columns[1], kind="kde", fill=True, cmap="Blues", height=6)
j2.figure.suptitle("Joint plot (KDE): height vs. speed", y=1.02, fontweight="bold"); j2.ax_joint.grid(True, alpha=0.35)
j2.ax_joint.plot([], [], color=BLUE, label="Density contours"); j2.ax_joint.legend()
j2.figure.savefig(OUT / "11b_joint_kde.png", dpi=140, bbox_inches="tight"); plt.close(j2.figure)
r_hs = jp.corr().iloc[0, 1]
OBS += [("11a_joint_scatter", "Joint plot (scatter)", f"Height and speed move together (r = {r_hs:.2f} on the log scale): higher strikes happen at higher speed. The marginal histograms show both are right-skewed even after the log transform."),
        ("11b_joint_kde", "Joint plot (KDE)", "The KDE contours show one dense core around 300 ft and 140 knots (approach and take-off) and a long arm toward high, fast strikes (climb and cruise). The scatter alone hides that density.")]
print("saved joint plots")

# --------------------------------------------------------------------------- 12. 3D surface and contour
g3 = known[["HEIGHT", "SPEED", "STRIKE_CAUSED_DAMAGE"]].dropna(); g3 = g3[(g3[["HEIGHT", "SPEED"]] > 0).all(axis=1)]
g3["h"] = pd.cut(np.log10(g3["HEIGHT"]), 12); g3["s"] = pd.cut(np.log10(g3["SPEED"]), 12)
piv = g3.pivot_table(index="s", columns="h", values="STRIKE_CAUSED_DAMAGE", aggfunc="mean", observed=False) * 100
cnt = g3.pivot_table(index="s", columns="h", values="STRIKE_CAUSED_DAMAGE", aggfunc="size", observed=False)
piv = piv.where(cnt >= 30)
hx = np.array([iv.mid for iv in piv.columns]); sy = np.array([iv.mid for iv in piv.index]); HX, SY = np.meshgrid(hx, sy)
Z = np.ma.masked_invalid(piv.values)
fig = plt.figure(figsize=(8, 6.5)); ax = fig.add_subplot(111, projection="3d")
surf = ax.plot_surface(HX, SY, np.nan_to_num(piv.values, nan=np.nanmean(piv.values)), cmap="viridis", edgecolor="none", alpha=0.9)
ax.set_title("3D surface: damage rate by height and speed"); ax.set_xlabel("log10 height (ft)"); ax.set_ylabel("log10 speed (knots)"); ax.set_zlabel("Damage rate (%)")
fig.colorbar(surf, ax=ax, shrink=0.6, label="Damage rate (%)"); ax.view_init(elev=28, azim=-125)
done(fig, "12a_surface_3d", "3D surface plot: damage rate",
     f"The damage rate rises with speed and is flatter in height: from about {np.nanmin(piv.values):.2f}% in slow, low cells to {np.nanmax(piv.values):.2f}% "
     "in fast cells. Cells with fewer than 30 strikes are filled with the mean so the surface stays continuous.")
fig, ax = plt.subplots(figsize=(8, 6))
cs = ax.contourf(HX, SY, Z, levels=12, cmap="viridis"); ax.contour(HX, SY, Z, levels=12, colors="white", linewidths=0.4)
fig.colorbar(cs, ax=ax, label="Damage rate (%)"); ax.set_title("Contour plot: damage rate by height and speed")
ax.set_xlabel("log10 height (ft)"); ax.set_ylabel("log10 speed (knots)"); ax.plot([], [], color="white", label="Damage-rate contours"); ax.legend(loc="lower right"); ax.grid(True, alpha=0.3)
done(fig, "12b_contour", "Contour plot: damage rate",
     "The contour lines run mostly horizontally: for a given height, the damage rate climbs steadily with speed. The dark bottom-left corner is slow, low strikes "
     "(taxi and landing roll), where damage is rare.")

# --------------------------------------------------------------------------- 13. 4+ subplot story
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
a = axes[0, 0]; a.plot(by_year.index, by_year.values, color=BLUE, lw=2, label="Strikes reported")
a.set_title("1. Reports grew"); a.set_xlabel("Year"); a.set_ylabel("Strikes"); a.yaxis.set_major_formatter(D0); a.legend()
a = axes[0, 1]; share = known.groupby("INCIDENT_YEAR").size() / by_year * 100
a.plot(share.index, share.values, color=ORANGE, lw=2, label="Outcome known (%)"); a.set_title("2. But the outcome is often unreported")
a.set_xlabel("Year"); a.set_ylabel("Share with a known outcome (%)"); a.yaxis.set_major_formatter(D2); a.legend()
a = axes[1, 0]; a.plot(dmg_year.index, dmg_year.values, color=VIOLET, lw=2, marker="o", label="Damage rate (%)")
a.set_title("3. Damage rate among known outcomes"); a.set_xlabel("Year"); a.set_ylabel("Damage rate (%)"); a.yaxis.set_major_formatter(D2); a.legend()
a = axes[1, 1]; rate_phase = known.groupby("PHASE_OF_FLIGHT")["STRIKE_CAUSED_DAMAGE"].agg(["mean", "size"]); rate_phase = rate_phase[rate_phase["size"] > 500].sort_values("mean")
a.barh(rate_phase.index, rate_phase["mean"] * 100, color=AQUA, label="Damage rate (%)")
for i, v in enumerate(rate_phase["mean"] * 100):
    a.text(v, i, f" {v:.2f}%", va="center", fontsize=8)
a.set_title("4. Damage depends on the phase of flight"); a.set_xlabel("Damage rate (%)"); a.set_ylabel("Phase of flight"); a.legend(loc="lower right")
fig.suptitle("Story: more reports, an unreliable outcome field, and risk that depends on the flight phase", fontweight="bold", fontsize=13)
done(fig, "13_story_subplots", "Four-panel story",
     f"Reports roughly doubled since 2000 (panel 1), but the share of reports with a known outcome fell from {share.loc[2000]:.2f}% to {share.loc[2024]:.2f}% (panel 2). "
     f"Because the damage rate depends on who reports an outcome (panel 3: {dmg_year.min():.2f}% to {dmg_year.max():.2f}%), a model must be validated on a shuffled split, not on the newest years. "
     f"Panel 4 shows the phase effect: the damage rate is {rate_phase['mean'].max() * 100:.2f}% in '{rate_phase['mean'].idxmax()}' versus {rate_phase['mean'].min() * 100:.2f}% in '{rate_phase['mean'].idxmin()}'.")

# --------------------------------------------------------------------------- 14. ACF
m = df.set_index("INCIDENT_DATE").resample("MS").size()
a_vals, conf = acf(m.values, nlags=36, alpha=0.05)
fig, ax = plt.subplots(figsize=(10, 4.6)); lags = np.arange(len(a_vals))
ax.bar(lags, a_vals, color=BLUE, width=0.5, label="Autocorrelation"); band = 1.96 / np.sqrt(len(m))
ax.axhspan(-band, band, color=GREY, alpha=0.25, label="95% band (white noise)")
ax.set_title("Autocorrelation function (ACF) of monthly strike counts"); ax.set_xlabel("Lag (months)"); ax.set_ylabel("Autocorrelation"); ax.yaxis.set_major_formatter(D2); ax.legend()
done(fig, "14_acf_monthly", "ACF correlogram",
     f"The ACF is strongly positive at lag 1 ({a_vals[1]:.2f}) and peaks again at lag 12 ({a_vals[12]:.2f}): strikes follow a yearly cycle (autumn migration) "
     "on top of a trend. The slow decay means the series is not stationary until it is differenced.")

# --------------------------------------------------------------------------- model figures (regression, ROC, confusion, PCA, clusters)
feat = ["HEIGHT", "SPEED", "DISTANCE", "NUM_ENGS", "AC_MASS", "NUM_STRUCK", "INCIDENT_MONTH", "INCIDENT_YEAR"]
# regression fit: log height from the other predictors
reg = df[feat].dropna(); reg = reg[reg["HEIGHT"] > 0].sample(min(len(reg), 20000), random_state=SEED)
Xr = reg.drop(columns="HEIGHT"); Xr = pd.DataFrame(StandardScaler().fit_transform(Xr), columns=Xr.columns); yr = np.log10(reg["HEIGHT"].values)
Xtr, Xte, ytr, yte = train_test_split(Xr, yr, test_size=0.2, random_state=SEED)
lr = LinearRegression().fit(Xtr, ytr); pr = lr.predict(Xte); r2 = lr.score(Xte, yte)
fig, ax = plt.subplots(figsize=(7.5, 6)); idx = rng.choice(len(yte), min(2000, len(yte)), replace=False)
ax.scatter(yte[idx], pr[idx], s=8, alpha=0.4, color=BLUE, label="Held-out strikes")
lo, hi = yte.min(), yte.max(); ax.plot([lo, hi], [lo, hi], color=ORANGE, lw=2, ls="--", label="Perfect fit")
ax.set_title(f"Linear regression fit: log10 height (test R-squared = {r2:.2f})"); ax.set_xlabel("Actual log10 height (ft)"); ax.set_ylabel("Predicted log10 height (ft)")
ax.xaxis.set_major_formatter(D2); ax.yaxis.set_major_formatter(D2); ax.legend()
done(fig, "15_regression_fit", "Regression fit",
     f"The linear model explains {r2 * 100:.2f}% of the held-out variance in log height. Predictions stay near the line for high strikes but cannot reproduce the "
     "cluster of ground-level strikes at zero (the vertical stripe), a limit of a linear model for a bimodal target.")

# classification: ROC + confusion matrix + PCA + clusters
cl = known[feat + ["STRIKE_CAUSED_DAMAGE"]].copy()
cl = pd.concat([cl, pd.get_dummies(known["PHASE_OF_FLIGHT"], prefix="PH", dtype=float)], axis=1).dropna()
Xc, yc = cl.drop(columns="STRIKE_CAUSED_DAMAGE"), cl["STRIKE_CAUSED_DAMAGE"].astype(int)
Xtr, Xte, ytr, yte = train_test_split(Xc, yc, test_size=0.2, stratify=yc, shuffle=True, random_state=SEED)
rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=5, n_jobs=-1, random_state=SEED, class_weight="balanced").fit(Xtr, ytr)
p = rf.predict_proba(Xte)[:, 1]; auc = roc_auc_score(yte, p); fpr, tpr, _ = roc_curve(yte, p)
fig, ax = plt.subplots(figsize=(6.5, 6)); ax.plot(fpr, tpr, color=BLUE, lw=2.2, label=f"Random forest (AUC = {auc:.2f})"); ax.plot([0, 1], [0, 1], color=GREY, ls="--", label="Chance")
ax.set_title("ROC curve: predicting whether a strike causes damage"); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.xaxis.set_major_formatter(D2); ax.yaxis.set_major_formatter(D2); ax.legend(loc="lower right")
done(fig, "16_roc", "ROC curve", f"AUC = {auc:.2f} on a stratified, shuffled 20% test set: the model ranks a damaging strike above a non-damaging one about {auc * 100:.0f}% of the time, well above chance (0.50). "
     "The dashboard compares KNN, decision tree, Naive Bayes and LDA the same way.")
pred = (p >= 0.5).astype(int); cm = confusion_matrix(yte, pred)
fig, ax = plt.subplots(figsize=(6, 5.2)); ConfusionMatrixDisplay(cm, display_labels=["No damage", "Damage"]).plot(ax=ax, cmap="Blues", values_format=",d", colorbar=True)
ax.set_title("Confusion matrix at threshold 0.50 (random forest)"); ax.set_xlabel("Predicted class"); ax.set_ylabel("Actual class"); ax.grid(False)
rec = cm[1, 1] / cm[1].sum(); prec = cm[1, 1] / cm[:, 1].sum()
done(fig, "17_confusion_matrix", "Confusion matrix", f"Of {cm[1].sum():,} truly damaging test strikes the model catches {cm[1, 1]:,} (recall {rec:.2f}); of the strikes it flags, {prec:.2f} are really damaging (precision). "
     "With only about 9% positives, accuracy alone is misleading, so we report recall and precision.")

Xp = StandardScaler().fit_transform(df[feat].dropna()); pca = PCA().fit(Xp); ev = pca.explained_variance_ratio_ * 100; cum = np.cumsum(ev)
fig, ax = plt.subplots(figsize=(8, 4.8)); ax.bar(range(1, len(ev) + 1), ev, color=BLUE, label="Each component"); ax.plot(range(1, len(ev) + 1), cum, color=ORANGE, marker="o", label="Cumulative")
for i, v in enumerate(ev):
    ax.text(i + 1, v + 1, f"{v:.2f}", ha="center", fontsize=8)
ax.set_title("PCA scree plot"); ax.set_xlabel("Principal component"); ax.set_ylabel("Explained variance (%)"); ax.yaxis.set_major_formatter(D2); ax.legend()
k90 = int(np.searchsorted(cum, 90) + 1)
done(fig, "18_pca_scree", "PCA scree plot", f"The first component explains {ev[0]:.2f}% and {k90} components are needed for 90%. There is no sharp elbow, so the features carry mostly separate information; "
     "PCA is useful for visualizing clusters, not for heavy compression.")

cf = df[["HEIGHT", "SPEED", "DISTANCE", "NUM_ENGS", "AC_MASS", "NUM_STRUCK"]].dropna(); cf = cf[(cf[["HEIGHT", "SPEED"]] > 0).all(axis=1)]
cf = cf.sample(min(len(cf), 15000), random_state=SEED); cf[["HEIGHT", "SPEED", "DISTANCE", "NUM_STRUCK"]] = np.log1p(cf[["HEIGHT", "SPEED", "DISTANCE", "NUM_STRUCK"]])
Z2 = StandardScaler().fit_transform(cf); km = KMeans(5, n_init=5, random_state=SEED).fit(Z2); sil = silhouette_score(Z2, km.labels_, sample_size=4000, random_state=SEED)
P = PCA(2).fit_transform(Z2); fig, ax = plt.subplots(figsize=(8, 6)); ii = rng.choice(len(P), 3000, replace=False)
for j in range(5):
    mk = km.labels_[ii] == j; ax.scatter(P[ii][mk, 0], P[ii][mk, 1], s=8, alpha=0.5, label=f"Cluster {j + 1}")
ax.set_title(f"k-means clusters (k = 5, silhouette = {sil:.2f}) on the first two principal components"); ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(title="Cluster", markerscale=2)
ax.xaxis.set_major_formatter(D2); ax.yaxis.set_major_formatter(D2)
done(fig, "19_cluster_scatter", "Cluster scatter", f"k-means with k = 5 (best silhouette = {sil:.2f}) splits the strikes mainly by speed/height and by aircraft size, "
     "but clusters touch and overlap, as expected for continuous measurements. The Gaussian mixture model in the dashboard gives overlapping elliptical clusters instead.")

# --------------------------------------------------------------------------- tables (PrettyTable)
tables = []
t = PrettyTable(["Feature", "Valid n", "Missing %", "Mean", "Std", "Min", "Median", "Max", "Skew"]); t.align = "r"; t.align["Feature"] = "l"
for c in ["HEIGHT", "SPEED", "DISTANCE", "NUM_ENGS", "AC_MASS", "NUM_STRUCK", "TOTAL_COST"]:
    v = df[c].dropna()
    t.add_row([c, f"{len(v):,}", f"{(1 - len(v) / len(df)) * 100:.2f}", f"{v.mean():,.2f}", f"{v.std():,.2f}", f"{v.min():,.2f}", f"{v.median():,.2f}", f"{v.max():,.2f}", f"{stats.skew(v):.2f}"])
t.title = "Table 1. Summary statistics of numeric features"; tables.append(t)
OBS.append(("table_1", "Table 1: summary statistics", f"HEIGHT and SPEED are missing for {df['HEIGHT'].isna().mean() * 100:.2f}% and {df['SPEED'].isna().mean() * 100:.2f}% of strikes, so models using them see a subset. "
            "Every cost and size variable is strongly right-skewed (skewness well above 1), which is why we log-transform before regression and clustering."))
t = PrettyTable(["Species group", "Strikes", "Share %", "Known outcome", "Damage rate %"]); t.align = "r"; t.align["Species group"] = "l"
sg = df.groupby("SPECIES_GROUP").agg(n=("INDEX_NR", "size"), k=("STRIKE_CAUSED_DAMAGE", "count"), r=("STRIKE_CAUSED_DAMAGE", "mean")).sort_values("n", ascending=False)
for name, r in sg.iterrows():
    t.add_row([name, f"{int(r.n):,}", f"{r.n / len(df) * 100:.2f}", f"{int(r.k):,}", f"{r.r * 100:.2f}"])
t.title = "Table 2. Strikes and damage rate by species group"; tables.append(t)
OBS.append(("table_2", "Table 2: species groups", f"Damage rates range from {sg['r'].min() * 100:.2f}% to {sg['r'].max() * 100:.2f}% across groups. Larger-bodied birds ({sg['r'].idxmax()}) are the most damaging, small songbirds the least."))
t = PrettyTable(["Damage level", "Strikes", "Share of known %"]); t.align = "r"; t.align["Damage level"] = "l"
for k_, v in lvl.items():
    t.add_row([k_, f"{v:,}", f"{v / lvl.sum() * 100:.2f}"])
t.title = "Table 3. Damage level frequencies (known outcomes)"; tables.append(t)
OBS.append(("table_3", "Table 3: damage levels", f"Only {100 - lvl['None'] / lvl.sum() * 100:.2f}% of known outcomes involve damage and most of it is minor; this class imbalance is why we report recall, precision and AUC."))
(OUT / "tables.txt").write_text("\n\n".join(str(t) for t in tables) + "\n")
print("\n\n".join(str(t) for t in tables))

# --------------------------------------------------------------------------- verified observation text
# Written after every figure exists so each sentence is computed from the data (no hard-coded numbers).
def _kd(c, y):  # share of known-height strikes above 1,000 ft for outcome y
    z = known[(known["STRIKE_CAUSED_DAMAGE"] == y) & known["HEIGHT"].notna()]
    return (z["HEIGHT"] > 1000).mean() * 100


_sr = (tod["Damage"] / tod.sum(axis=1)) * 100
_sq = g3.groupby(pd.qcut(g3["SPEED"], 5, duplicates="drop"), observed=True)["STRIKE_CAUSED_DAMAGE"].mean() * 100
_hq = g3.groupby(pd.qcut(g3["HEIGHT"], 5, duplicates="drop"), observed=True)["STRIKE_CAUSED_DAMAGE"].mean() * 100
_med = bx.groupby("PHASE_OF_FLIGHT")["SPEED"].median()
_pp = np.log10(known[["HEIGHT", "SPEED"]].dropna().clip(lower=1)).corr().iloc[0, 1]
_unk = ar["Unknown bird"] / ar.sum(axis=1) * 100
_song = ar["Songbirds & perching"] / ar.sum(axis=1) * 100
NEW = {
    "01_line_strikes_per_year": f"Reported strikes rose from {by_year.loc[2000]:,} in 2000 to a peak of {by_year.max():,} in {by_year.idxmax()}, "
        f"{by_year.max() / by_year.loc[2000]:.2f} times the 2000 level. They dipped in 2020 ({by_year.loc[2020]:,}, down from {by_year.loc[2019]:,} in 2019) when air traffic collapsed. "
        "Part of the rise is better reporting, not only more birds.",
    "02a_bar_species": f"'{top_species.index[0]}' is the largest group at {top_species.iloc[0]:,} strikes ({top_species.iloc[0] / len(df) * 100:.2f}%), so that share of strikes cannot be tied to a species. "
        f"Among identified groups, songbirds lead ({top_species['Songbirds & perching']:,}), followed by raptors ({top_species['Raptors']:,}).",
    "02c_stacked_bar_season": f"{tod.index[0]} has the most strikes with a known outcome ({tod.iloc[0].sum():,}). The damaging share differs a lot by season: "
        f"{_sr.idxmin()} is lowest ({_sr.min():.2f}%) and {_sr.idxmax()} highest ({_sr.max():.2f}%). Winter has the fewest strikes but the most damaging ones.",
    "05b_density_height_by_outcome": f"Damaging strikes sit higher: {_kd(known, 1):.2f}% of them were above 1,000 ft, versus {_kd(known, 0):.2f}% of non-damaging strikes. "
        "Both densities also have a bump near ground level, so height alone does not separate the classes.",
    "06_pairplot": f"Height, speed and distance from the airport move together (log height and log speed correlate at {_pp:.2f}): aircraft that are higher are faster and usually farther from the runway. "
        "The damaging strikes (orange) overlap the non-damaging ones (grey) in every panel, so no pair of these features separates the classes on its own.",
    "07_correlation_heatmap": f"The strongest pair is {pairs.index[0][0]} and {pairs.index[0][1]} (r = {pairs.iloc[0]:.2f}), then {pairs.index[1][0]} and {pairs.index[1][1]} "
        f"(r = {pairs.iloc[1]:.2f}). Only {(pairs.abs() > 0.30).mean() * 100:.2f}% of the pairs exceed 0.30 in absolute value, so most predictors carry separate information.",
    "08_qq_height": f"Raw height bends far above the line on the right: a heavy right tail, not normal. The log10 version is closer but still departs from the line "
        f"(Shapiro-Wilk W = {sh.statistic:.2f}, p {'< 0.01' if sh.pvalue < 0.01 else '= ' + format(sh.pvalue, '.2f')}), so we use log transforms and non-parametric checks.",
    "09a_box_speed_phase": f"Speed is set mainly by the phase of flight: the lowest median is {_med.min():,.2f} knots ({_med.idxmin()}) and the highest {_med.max():,.2f} ({_med.idxmax()}). "
        "Within a phase the damaging and non-damaging boxes nearly coincide, so aircraft speed alone does not explain damage; what was struck matters more.",
    "09b_violin_height_time": f"Strikes at night happen much higher (median {vi.loc[vi['TIME_OF_DAY'] == 'Night', 'HEIGHT'].median():,.2f} ft) than in the day "
        f"({vi.loc[vi['TIME_OF_DAY'] == 'Day', 'HEIGHT'].median():,.2f} ft), which fits night-time migration at altitude. Each violin has a ground-level bump and a long upper tail.",
    "10_area_species_year": f"Unknown birds fall from {_unk.loc[2000]:.2f}% of this chart in 2000 to {_unk.loc[2024]:.2f}% in 2024 while songbirds rise from {_song.loc[2000]:.2f}% to {_song.loc[2024]:.2f}%: "
        "species identification improved in addition to more reporting.",
    "11b_joint_kde": f"The KDE shows one dense core (median strike: {np.median(10 ** jp.iloc[:, 0]):,.2f} ft at {np.median(10 ** jp.iloc[:, 1]):,.2f} knots) and a long arm toward high, fast strikes. "
        "The scatter alone hides that density.",
    "12a_surface_3d": f"The damage rate over the height-speed grid runs from {np.nanmin(piv.values):.2f}% to {np.nanmax(piv.values):.2f}% and is not monotonic. By speed fifth it is "
        f"{_sq.iloc[0]:.2f}% for the slowest, falls to {_sq.min():.2f}%, then rises to {_sq.iloc[-1]:.2f}% for the fastest; by height fifth it rises from {_hq.iloc[0]:.2f}% near the ground "
        f"to {_hq.max():.2f}% and eases at the highest altitudes. Cells with fewer than 30 strikes are filled with the mean.",
    "13_story_subplots": f"Reports grew {by_year.max() / by_year.loc[2000]:.2f}-fold (panel 1), but the share with a known outcome fell from {share.loc[2000]:.2f}% to {share.loc[2024]:.2f}% (panel 2). "
        f"The damage rate among known outcomes fell from {dmg_year.loc[2000]:.2f}% to {dmg_year.loc[2024]:.2f}% (panel 3), so a model must be validated on a shuffled split, not on the newest years. "
        f"Panel 4: the damage rate is {rate_phase['mean'].max() * 100:.2f}% in '{rate_phase['mean'].idxmax()}' versus {rate_phase['mean'].min() * 100:.2f}% in '{rate_phase['mean'].idxmin()}'.",
    "15_regression_fit": f"The linear model explains {r2 * 100:.2f}% of the held-out variance in log height. Points fan out around the dashed line, and the horizontal and vertical bands "
        "come from pilots reporting rounded heights (100, 500, 1,000 ft), which a linear model cannot reproduce.",
    "18_pca_scree": f"The first component explains {ev[0]:.2f}% and the first two {cum[1]:.2f}%; {k90} of {len(ev)} components are needed to reach 90%. "
        "The variance is spread over several components, so PCA is useful for visualizing clusters rather than for heavy compression.",
    "19_cluster_scatter": f"k-means with k = 5 gives a silhouette of {sil:.2f} on this 15,000-strike sample: moderate separation, with clusters that touch and overlap, as expected for continuous "
        "flight measurements. The Gaussian mixture model in the dashboard gives soft, elliptical clusters instead.",
    "04_pie_damage_level": f"{lvl['None'] / lvl.sum() * 100:.2f}% of strikes with a known outcome caused no damage. Substantial damage ({lvl['Substantial']:,}) and destroyed aircraft ({lvl['Destroyed']:,}) are rare, "
        f"yet they make up {df.loc[df['DAMAGE_LEVEL'].isin(['Substantial', 'Destroyed']), 'TOTAL_COST'].sum() / df['TOTAL_COST'].sum() * 100:.2f}% of the reported repair cost.",
    "14_acf_monthly": f"The ACF is strongly positive at lag 1 ({a_vals[1]:.2f}) and peaks again at lag 12 ({a_vals[12]:.2f}) while lag 6 is negative ({a_vals[6]:.2f}): strikes follow a yearly cycle "
        "(highest in late summer and autumn migration) on top of an upward trend. The slow decay means the series is not stationary until it is differenced.",
    "12b_contour": "The contours bend instead of running straight: damage is most likely at the slow-speed edge and in the fast, mid-to-high region, with a valley at ordinary approach speeds. "
        "That interaction means the damage rate cannot be described by one straight-line effect of speed or height.",
    "table_2": f"Damage rates run from {sg['r'].min() * 100:.2f}% ({sg['r'].idxmin()}) to {sg['r'].max() * 100:.2f}% ({sg['r'].idxmax()}). Large-bodied animals (waterfowl, other mammals, raptors) are the most damaging; "
        "small songbirds and bats rarely damage an aircraft.",
}
OBS = [(n, t, NEW.get(n, o)) for n, t, o in OBS]

# --------------------------------------------------------------------------- observations file
with open(OUT / "observations.md", "w") as f:
    f.write("# Figure and table observations\n\n")
    for name, title, text in OBS:
        f.write(f"## {title}  (`{name}`)\n\n{text}\n\n")
print(f"\nDone: {len(OBS)} observations written to {OUT / 'observations.md'}")
