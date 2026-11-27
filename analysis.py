# %% [markdown]
# # Income and Longevity
# ## A reproducible analysis of 142 countries, 1952–2007
#
# **Research question:** Across 142 countries between 1952 and 2007, how strongly was
# national income associated with life expectancy; did that association vary by
# continent; and did countries with faster income growth also achieve larger health
# gains?
#
# This notebook uses the openly licensed `gapminder` five-year panel. The analysis is
# descriptive and does not estimate a causal effect of income on health.

# %%
from pathlib import Path
import json
import sys
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    from IPython.display import Image, display
except ImportError:
    Image = None
    display = None

IN_NOTEBOOK = display is not None and "ipykernel" in sys.modules


def find_project_root():
    cwd = Path.cwd()
    if (cwd / "data" / "gapminder.csv").exists():
        return cwd
    if "__file__" in globals():
        script_dir = Path(__file__).resolve().parent
        if (script_dir / "data" / "gapminder.csv").exists():
            return script_dir
    return cwd


PROJECT_ROOT = find_project_root()
DATA_PATH = PROJECT_ROOT / "data" / "gapminder.csv"
IMAGE_DIR = PROJECT_ROOT / "images"
RESULT_DIR = PROJECT_ROOT / "results"
IMAGE_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

BG = "#F7F4EC"
PANEL = "#FFFEFB"
INK = "#1E2B28"
MUTED = "#5E6A66"
GRID = "#DCD7CA"
TEAL = "#21636A"
ORANGE = "#C86A3B"
GOLD = "#B18A1D"
BLUE = "#557C9F"
PURPLE = "#745B8C"

CONTINENT_COLORS = {
    "Africa": ORANGE,
    "Americas": BLUE,
    "Asia": GOLD,
    "Europe": TEAL,
    "Oceania": PURPLE,
}

CONTINENT_MARKERS = {
    "Africa": "o",
    "Americas": "s",
    "Asia": "^",
    "Europe": "D",
    "Oceania": "P",
}

SOURCE_NOTE = (
    "Data: gapminder R package by Jennifer Bryan (CC0 1.0), derived from "
    "Gapminder.org (CC BY 4.0).  |  Based on free material from GAPMINDER.ORG."
)


def configure_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.edgecolor": "#A7A296",
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.facecolor": PANEL,
            "figure.facecolor": BG,
            "savefig.facecolor": BG,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


configure_style()


def show_table(frame, digits=2):
    display_frame = frame.copy()
    numeric_cols = display_frame.select_dtypes(include="number").columns
    display_frame[numeric_cols] = display_frame[numeric_cols].round(digits)
    if IN_NOTEBOOK:
        display(display_frame)
    else:
        print(display_frame.to_string(index=False))


def show_figure(path):
    if IN_NOTEBOOK and Image is not None:
        display(Image(filename=str(path)))


def format_count(value):
    return f"{int(value):,}"


def gdp_tick(value, _position):
    if value >= 1_000:
        return f"{value / 1_000:g}k"
    return f"{value:g}"


def bubble_size(population_millions):
    return 30 + 720 * np.maximum(population_millions, 0) / 1_000


def label_point(ax, x, y, text, offset, horizontal_alignment="left"):
    ax.annotate(
        text,
        xy=(x, y),
        xytext=offset,
        textcoords="offset points",
        fontsize=8,
        color=INK,
        ha=horizontal_alignment,
        va="center",
        arrowprops={
            "arrowstyle": "-",
            "color": "#797D75",
            "linewidth": 0.65,
            "shrinkA": 2,
            "shrinkB": 3,
        },
        bbox={"boxstyle": "round,pad=0.18", "fc": PANEL, "ec": "none", "alpha": 0.82},
    )


def add_plot_headers(ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=17, fontweight="bold", pad=32)
    ax.text(
        0,
        1.015,
        subtitle,
        transform=ax.transAxes,
        fontsize=9.5,
        color=MUTED,
        ha="left",
        va="bottom",
    )


# %% [markdown]
# ## 1. Data loading and validation
#
# The bundled CSV contains 1,704 country-year observations with no missing values.
# The panel covers 142 countries in five-year intervals from 1952 through 2007.

# %%
df = pd.read_csv(DATA_PATH)
df["log10_gdp"] = np.log10(df["gdpPercap"])
df["pop_millions"] = df["pop"] / 1_000_000

expected_years = list(range(1952, 2008, 5))
assert len(df) == 1_704
assert df["country"].nunique() == 142
assert sorted(df["year"].unique()) == expected_years
assert not df.duplicated(["country", "year"]).any()
assert df.isna().sum().sum() == 0

overview = pd.DataFrame(
    {
        "check": [
            "Rows",
            "Countries",
            "Years",
            "Observations per country",
            "Missing cells",
            "Duplicate country-year records",
        ],
        "result": [
            format_count(len(df)),
            format_count(df["country"].nunique()),
            f"{df['year'].min()}–{df['year'].max()} (5-year intervals)",
            format_count(df.groupby("country").size().iloc[0]),
            format_count(df.isna().sum().sum()),
            format_count(df.duplicated(["country", "year"]).sum()),
        ],
    }
)

print("Data validation passed.")
show_table(overview)

sample = (
    df[["country", "continent", "year", "lifeExp", "pop", "gdpPercap"]]
    .head(8)
    .assign(pop=lambda x: x["pop"].map(format_count))
)
show_table(sample)


# %% [markdown]
# ## 2. Income and life expectancy in 2007
#
# I use the latest cross-section in the dataset (2007). Because GDP per capita spans
# several orders of magnitude, I model life expectancy against `log10(GDP per capita)`.
# A one-unit change in this predictor is a ten-fold change in income.

# %%
latest = df.loc[df["year"] == 2007].copy()
earliest = df.loc[df["year"] == 1952].copy()

pearson_r, pearson_p = stats.pearsonr(latest["log10_gdp"], latest["lifeExp"])
simple_model = smf.ols("lifeExp ~ log10_gdp", data=latest).fit()
continent_model = smf.ols(
    "lifeExp ~ log10_gdp + C(continent)", data=latest
).fit()

simple_slope = simple_model.params["log10_gdp"]
simple_ci = simple_model.conf_int().loc["log10_gdp"]
controlled_slope = continent_model.params["log10_gdp"]
controlled_ci = continent_model.conf_int().loc["log10_gdp"]

cross_section = pd.DataFrame(
    {
        "metric": [
            "Countries in 2007 cross-section",
            "Pearson r: log10 GDP vs life expectancy",
            "R-squared: income-only OLS",
            "Slope: years per 10× GDP",
            "95% CI for income-only slope",
            "R-squared: income + continent indicators",
            "Controlled slope: years per 10× GDP",
            "95% CI for controlled slope",
        ],
        "value": [
            format_count(len(latest)),
            f"{pearson_r:.3f} (p < 0.001)",
            f"{simple_model.rsquared:.3f}",
            f"{simple_slope:.2f}",
            f"{simple_ci.iloc[0]:.2f} to {simple_ci.iloc[1]:.2f}",
            f"{continent_model.rsquared:.3f}",
            f"{controlled_slope:.2f}",
            f"{controlled_ci.iloc[0]:.2f} to {controlled_ci.iloc[1]:.2f}",
        ],
    }
)

print("2007 cross-sectional results")
show_table(cross_section)
print(
    f"Exact Pearson p-value: {pearson_p:.3e}; "
    f"simple OLS n = {int(simple_model.nobs)}."
)


# %% [markdown]
# ### Income profiles differ by continent

# %%
continent_2007 = (
    latest.groupby("continent", as_index=False)
    .agg(
        countries=("country", "nunique"),
        median_life_expectancy=("lifeExp", "median"),
        median_gdp_per_capita=("gdpPercap", "median"),
        population_millions=("pop_millions", "sum"),
    )
    .sort_values("median_life_expectancy")
)

continent_2007["population_millions"] = continent_2007[
    "population_millions"
].round(1)

print("2007 summary by continent")
show_table(continent_2007)
continent_2007.to_csv(
    RESULT_DIR / "continent_summary_2007.csv", index=False
)


# %% [markdown]
# The income gradient is strong in the pooled cross-section. Continent indicators
# improve the fit, but the income slope remains positive after they are included.
# Figure 1 makes both patterns visible without asserting causality.

# %%
fig, ax = plt.subplots(figsize=(14, 9))
fig.subplots_adjust(left=0.075, right=0.975, top=0.86, bottom=0.13)

for continent in ["Africa", "Americas", "Asia", "Europe", "Oceania"]:
    subset = latest.loc[latest["continent"] == continent]
    ax.scatter(
        subset["gdpPercap"],
        subset["lifeExp"],
        s=bubble_size(subset["pop_millions"]),
        color=CONTINENT_COLORS[continent],
        marker=CONTINENT_MARKERS[continent],
        edgecolor=PANEL,
        linewidth=0.85,
        alpha=0.8,
        zorder=3,
    )

x_min = latest["gdpPercap"].min() * 0.8
x_max = latest["gdpPercap"].max() * 1.12
grid_log = np.linspace(np.log10(x_min), np.log10(x_max), 200)
ax.plot(
    10**grid_log,
    simple_model.params["Intercept"] + simple_slope * grid_log,
    color=INK,
    linewidth=2.1,
    linestyle=(0, (5, 2)),
    zorder=4,
    label="Pooled OLS fit",
)

ax.set_xscale("log")
ax.set_xlim(x_min, x_max)
ax.set_ylim(35, 88)
ax.set_xticks([400, 1000, 2000, 5000, 10000, 20000, 50000])
ax.xaxis.set_major_formatter(FuncFormatter(gdp_tick))
ax.minorticks_off()
ax.set_xlabel("GDP per capita, 2007 (international dollars, log scale)")
ax.set_ylabel("Life expectancy (years)")
ax.grid(axis="both", color=GRID, linewidth=0.7, alpha=0.75, zorder=0)
ax.axhline(
    latest["lifeExp"].median(),
    color=MUTED,
    linewidth=0.8,
    linestyle=":",
    alpha=0.7,
    zorder=1,
)

add_plot_headers(
    ax,
    "National income and life expectancy in 2007",
    (
        f"Each 10× increase in GDP per capita is associated with "
        f"{simple_slope:.1f} more years of life expectancy "
        f"(r = {pearson_r:.2f}; R² = {simple_model.rsquared:.2f})."
    ),
)

annotations = {
    "Zimbabwe": (8, 12, "left"),
    "India": (-9, -16, "right"),
    "China": (9, -12, "left"),
    "South Africa": (-9, -14, "right"),
    "Equatorial Guinea": (-12, 13, "right"),
    "Japan": (-7, 13, "right"),
    "United States": (-8, -15, "right"),
}
for country, (dx, dy, ha) in annotations.items():
    row = latest.loc[latest["country"] == country].iloc[0]
    label_point(
        ax,
        row["gdpPercap"],
        row["lifeExp"],
        country,
        (dx, dy),
        horizontal_alignment=ha,
    )

counts = latest["continent"].value_counts()
continent_handles = [
    Line2D(
        [0],
        [0],
        marker=CONTINENT_MARKERS[continent],
        color="none",
        markerfacecolor=CONTINENT_COLORS[continent],
        markeredgecolor=PANEL,
        markersize=8,
        label=f"{continent} ({counts[continent]})",
    )
    for continent in ["Africa", "Americas", "Asia", "Europe", "Oceania"]
]
continent_handles.append(
    Line2D(
        [0],
        [0],
        color=INK,
        linewidth=2,
        linestyle=(0, (5, 2)),
        label="Pooled OLS fit",
    )
)
continent_legend = ax.legend(
    handles=continent_handles,
    title="Continent (countries)",
    loc="upper left",
    frameon=True,
    facecolor=PANEL,
    edgecolor=GRID,
    framealpha=0.94,
    fontsize=8.5,
    title_fontsize=8.5,
)
ax.add_artist(continent_legend)

size_handles = [
    Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor="none",
        markeredgecolor=MUTED,
        markersize=np.sqrt(bubble_size(size)),
        label=label,
    )
    for size, label in [(10, "10 million"), (100, "100 million"), (1_000, "1 billion")]
]
ax.legend(
    handles=size_handles,
    title="2007 population",
    loc="lower right",
    frameon=False,
    fontsize=8.2,
    title_fontsize=8.2,
    labelspacing=1.25,
)

ax.text(
    0.995,
    0.955,
    "Bubble area scales with population",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=8.2,
    color=MUTED,
)
fig.text(0.075, 0.035, SOURCE_NOTE, fontsize=7.4, color=MUTED, ha="left")
fig.text(
    0.975,
    0.035,
    "Descriptive association; not a causal estimate.",
    fontsize=7.4,
    color=MUTED,
    ha="right",
)

figure_1 = IMAGE_DIR / "01_income_vs_life_expectancy_2007.png"
fig.savefig(figure_1, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved {figure_1.relative_to(PROJECT_ROOT)}")
show_figure(figure_1)


# %% [markdown]
# ## 3. Did faster income growth translate into larger health gains?
#
# For each country I calculate the compound annual growth rate (CAGR) of GDP per
# capita from 1952 to 2007 and the absolute change in life expectancy over the same
# period. This within-country comparison addresses a different question from the
# cross-sectional income gradient.

# %%
wide = df.pivot(
    index=["country", "continent"],
    columns="year",
    values=["lifeExp", "gdpPercap", "pop"],
)
wide.columns = [f"{measure}_{year}" for measure, year in wide.columns]
country_change = wide.reset_index()
country_change["life_gain_years"] = (
    country_change["lifeExp_2007"] - country_change["lifeExp_1952"]
)
country_change["gdp_cagr_pct"] = (
    (country_change["gdpPercap_2007"] / country_change["gdpPercap_1952"])
    ** (1 / 55)
    - 1
) * 100
country_change["start_log10_gdp"] = np.log10(
    country_change["gdpPercap_1952"]
)

growth_r, growth_p = stats.pearsonr(
    country_change["gdp_cagr_pct"], country_change["life_gain_years"]
)
growth_model = smf.ols(
    "life_gain_years ~ gdp_cagr_pct", data=country_change
).fit()

life_gain_mean = country_change["life_gain_years"].mean()
life_gain_median = country_change["life_gain_years"].median()
mean_life_1952 = earliest["lifeExp"].mean()
mean_life_2007 = latest["lifeExp"].mean()

growth_by_continent = (
    country_change.groupby("continent", as_index=False)
    .agg(
        countries=("country", "nunique"),
        mean_life_gain=("life_gain_years", "mean"),
        median_life_gain=("life_gain_years", "median"),
        median_gdp_cagr=("gdp_cagr_pct", "median"),
    )
    .sort_values("mean_life_gain", ascending=False)
)

correlations = {}
for continent, subset in country_change.groupby("continent"):
    if len(subset) >= 3:
        correlations[continent] = stats.pearsonr(
            subset["gdp_cagr_pct"], subset["life_gain_years"]
        )[0]
    else:
        correlations[continent] = np.nan
growth_by_continent["correlation_growth_gain"] = growth_by_continent[
    "continent"
].map(correlations)

top_gain = country_change.loc[
    country_change["life_gain_years"].idxmax()
]
bottom_gain = country_change.loc[
    country_change["life_gain_years"].idxmin()
]

growth_table = pd.DataFrame(
    {
        "metric": [
            "Countries with complete endpoint data",
            "Mean life-expectancy gain",
            "Median life-expectancy gain",
            "Mean life expectancy, 1952",
            "Mean life expectancy, 2007",
            "Pearson r: GDP CAGR vs life gain",
            "R-squared: GDP CAGR vs life gain",
            "OLS slope: years per +1 pp GDP CAGR",
            "Largest gain",
            "Smallest gain",
        ],
        "value": [
            format_count(len(country_change)),
            f"{life_gain_mean:.2f} years",
            f"{life_gain_median:.2f} years",
            f"{mean_life_1952:.2f} years",
            f"{mean_life_2007:.2f} years",
            f"{growth_r:.3f} (p = {growth_p:.3f})",
            f"{growth_model.rsquared:.3f}",
            f"{growth_model.params['gdp_cagr_pct']:.2f}",
            (
                f"{top_gain['country']} (+{top_gain['life_gain_years']:.2f} years; "
                f"GDP CAGR {top_gain['gdp_cagr_pct']:.2f}%)"
            ),
            (
                f"{bottom_gain['country']} ({bottom_gain['life_gain_years']:.2f} years; "
                f"GDP CAGR {bottom_gain['gdp_cagr_pct']:.2f}%)"
            ),
        ],
    }
)

print("1952–2007 growth results")
show_table(growth_table)
print("\nGrowth and health gains by continent")
show_table(growth_by_continent)

country_change.to_csv(
    RESULT_DIR / "country_change_1952_2007.csv", index=False
)
growth_by_continent.to_csv(
    RESULT_DIR / "growth_by_continent.csv", index=False
)


# %% [markdown]
# Figure 2 shows that the cross-sectional pattern does not carry over to long-run
# change. The fitted line is nearly flat and the relationship is not statistically
# distinguishable from zero at the conventional 5% level.

# %%
fig, ax = plt.subplots(figsize=(14, 9))
fig.subplots_adjust(left=0.075, right=0.975, top=0.86, bottom=0.13)

for continent in ["Africa", "Americas", "Asia", "Europe", "Oceania"]:
    subset = country_change.loc[country_change["continent"] == continent]
    ax.scatter(
        subset["gdp_cagr_pct"],
        subset["life_gain_years"],
        s=bubble_size(subset["pop_2007"] / 1_000_000),
        color=CONTINENT_COLORS[continent],
        marker=CONTINENT_MARKERS[continent],
        edgecolor=PANEL,
        linewidth=0.85,
        alpha=0.8,
        zorder=3,
    )

ax.axhline(0, color=MUTED, linewidth=0.85, linestyle="--", alpha=0.8)
ax.axvline(0, color=MUTED, linewidth=0.85, linestyle="--", alpha=0.8)

x_grid = np.linspace(
    country_change["gdp_cagr_pct"].min() - 0.3,
    country_change["gdp_cagr_pct"].max() + 0.3,
    150,
)
prediction_frame = pd.DataFrame({"gdp_cagr_pct": x_grid})
prediction = growth_model.get_prediction(prediction_frame).summary_frame(
    alpha=0.05
)
ax.fill_between(
    x_grid,
    prediction["mean_ci_lower"],
    prediction["mean_ci_upper"],
    color=INK,
    alpha=0.09,
    linewidth=0,
    zorder=2,
)
ax.plot(
    x_grid,
    prediction["mean"],
    color=INK,
    linewidth=2,
    linestyle=(0, (5, 2)),
    zorder=4,
)

ax.set_xlim(-2.4, 7.1)
ax.set_ylim(-8, 42)
ax.set_xlabel("GDP per capita growth, 1952–2007 (% per year)")
ax.set_ylabel("Change in life expectancy, 1952–2007 (years)")
ax.grid(axis="both", color=GRID, linewidth=0.7, alpha=0.75, zorder=0)

add_plot_headers(
    ax,
    "Faster income growth did not reliably mean faster health gains",
    (
        f"Across 142 countries, GDP growth explains {growth_model.rsquared * 100:.1f}% "
        f"of the variation in life-expectancy change (r = {growth_r:.2f}; "
        f"p = {growth_p:.2f}). Bubble area scales with 2007 population."
    ),
)

annotations_growth = {
    "Oman": (-10, 12, "right"),
    "China": (10, -2, "left"),
    "Korea, Rep.": (10, -6, "left"),
    "Equatorial Guinea": (-10, 10, "right"),
    "Botswana": (10, -10, "left"),
    "Zimbabwe": (12, 11, "left"),
    "Rwanda": (10, -9, "left"),
}
for country, (dx, dy, ha) in annotations_growth.items():
    row = country_change.loc[country_change["country"] == country].iloc[0]
    display_name = "South Korea" if country == "Korea, Rep." else country
    label_point(
        ax,
        row["gdp_cagr_pct"],
        row["life_gain_years"],
        display_name,
        (dx, dy),
        horizontal_alignment=ha,
    )

growth_handles = [
    Line2D(
        [0],
        [0],
        marker=CONTINENT_MARKERS[continent],
        color="none",
        markerfacecolor=CONTINENT_COLORS[continent],
        markeredgecolor=PANEL,
        markersize=8,
        label=continent,
    )
    for continent in ["Africa", "Americas", "Asia", "Europe", "Oceania"]
]
growth_handles.append(
    Line2D(
        [0],
        [0],
        color=INK,
        linewidth=2,
        linestyle=(0, (5, 2)),
        label="OLS fit with 95% CI",
    )
)
ax.legend(
    handles=growth_handles,
    loc="upper right",
    frameon=True,
    facecolor=PANEL,
    edgecolor=GRID,
    framealpha=0.94,
    fontsize=8.4,
)

ax.text(
    0.018,
    0.965,
    (
        f"Fit: {growth_model.params['Intercept']:.1f} "
        f"{growth_model.params['gdp_cagr_pct']:+.1f} years per "
        "percentage point of annual GDP growth"
    ),
    transform=ax.transAxes,
    fontsize=8.4,
    color=INK,
    ha="left",
    va="top",
    bbox={"boxstyle": "round,pad=0.45", "fc": PANEL, "ec": GRID, "alpha": 0.94},
)

fig.text(0.075, 0.035, SOURCE_NOTE, fontsize=7.4, color=MUTED, ha="left")
fig.text(
    0.975,
    0.035,
    "Endpoint growth is descriptive; other policies and shocks are not controlled.",
    fontsize=7.4,
    color=MUTED,
    ha="right",
)

figure_2 = IMAGE_DIR / "02_income_growth_vs_life_expectancy_gain.png"
fig.savefig(figure_2, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved {figure_2.relative_to(PROJECT_ROOT)}")
show_figure(figure_2)


# %% [markdown]
# ## 4. Regional distribution and change
#
# Figure 3 keeps all country observations visible. The boxes summarize the
# interquartile range; each dot is a country. Oceania has only two countries in this
# panel, so its distribution should be treated descriptively.

# %%
continent_order = (
    latest.groupby("continent")["lifeExp"].median().sort_values().index.tolist()
)
tick_labels = [
    f"{continent}\n(n={int((latest['continent'] == continent).sum())})"
    for continent in continent_order
]

fig, axes = plt.subplots(1, 2, figsize=(14, 9.2), sharey=False)
fig.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.14, wspace=0.2)

for ax, values, column, title, ylabel in [
    (
        axes[0],
        latest,
        "lifeExp",
        "Life expectancy in 2007",
        "Life expectancy (years)",
    ),
    (
        axes[1],
        country_change,
        "life_gain_years",
        "Change from 1952 to 2007",
        "Change in life expectancy (years)",
    ),
]:
    sns.boxplot(
        data=values,
        x="continent",
        y=column,
        order=continent_order,
        palette=[CONTINENT_COLORS[c] for c in continent_order],
        width=0.5,
        showfliers=False,
        linewidth=1,
        boxprops={"alpha": 0.2},
        medianprops={"color": INK, "linewidth": 1.8},
        whiskerprops={"color": "#8E8A80", "linewidth": 0.9},
        capprops={"color": "#8E8A80", "linewidth": 0.9},
        ax=ax,
    )
    sns.stripplot(
        data=values,
        x="continent",
        y=column,
        order=continent_order,
        hue="continent",
        palette=CONTINENT_COLORS,
        size=3.3,
        alpha=0.6,
        jitter=0.17,
        dodge=False,
        legend=False,
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(continent_order)))
    ax.set_xticklabels(tick_labels, fontsize=8.6)
    ax.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.75, zorder=0)
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=14)

axes[1].axhline(0, color=MUTED, linewidth=0.9, linestyle="--", alpha=0.85)

for continent, position in zip(continent_order, range(len(continent_order))):
    median_2007 = latest.loc[
        latest["continent"] == continent, "lifeExp"
    ].median()
    median_change = country_change.loc[
        country_change["continent"] == continent, "life_gain_years"
    ].median()
    axes[0].text(
        position,
        median_2007 + 1.0,
        f"{median_2007:.1f}",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color=INK,
        fontweight="bold",
    )
    axes[1].text(
        position,
        median_change + 1.0,
        f"{median_change:+.1f}",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color=INK,
        fontweight="bold",
    )

axes[0].set_ylim(35, 87)
axes[1].set_ylim(-8, 42)

fig.text(
    0.07,
    0.945,
    "A wide regional divide persisted through 2007",
    fontsize=19,
    fontweight="bold",
    color=INK,
    ha="left",
    va="top",
)
fig.text(
    0.07,
    0.902,
    (
        "Median life expectancy in Africa was "
        f"{continent_2007.loc[continent_2007['continent'] == 'Africa', 'median_life_expectancy'].iloc[0]:.1f} "
        "years in 2007, versus "
        f"{continent_2007.loc[continent_2007['continent'] == 'Europe', 'median_life_expectancy'].iloc[0]:.1f} "
        "years in Europe. Country-level gains were also highly uneven."
    ),
    fontsize=9.4,
    color=MUTED,
    ha="left",
    va="top",
)

reading_handles = [
    Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor="#797D75",
        markeredgecolor="none",
        markersize=5,
        label="One country",
    ),
    Line2D(
        [0],
        [0],
        marker="_",
        color=INK,
        markersize=11,
        markeredgewidth=1.8,
        label="Median",
    ),
    Patch(facecolor="#C9C4B8", edgecolor="#8E8A80", alpha=0.35, label="Interquartile range"),
]
axes[0].legend(
    handles=reading_handles,
    title="How to read",
    loc="upper left",
    frameon=False,
    fontsize=8.1,
    title_fontsize=8.1,
)

fig.text(0.07, 0.045, SOURCE_NOTE, fontsize=7.4, color=MUTED, ha="left")
fig.text(
    0.98,
    0.045,
    "Boxes show IQR; labels mark continental medians.",
    fontsize=7.4,
    color=MUTED,
    ha="right",
)

figure_3 = IMAGE_DIR / "03_life_expectancy_by_continent.png"
fig.savefig(figure_3, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved {figure_3.relative_to(PROJECT_ROOT)}")
show_figure(figure_3)


# %% [markdown]
# ## 5. Save a machine-readable summary

# %%
def round_or_none(value, digits=4):
    if pd.isna(value):
        return None
    return round(float(value), digits)


summary = {
    "dataset": {
        "rows": int(len(df)),
        "countries": int(df["country"].nunique()),
        "years": [int(df["year"].min()), int(df["year"].max())],
        "missing_cells": int(df.isna().sum().sum()),
    },
    "cross_section_2007": {
        "n_countries": int(len(latest)),
        "pearson_r_log10_gdp_vs_life_exp": round_or_none(pearson_r),
        "pearson_p_value": float(f"{pearson_p:.6g}"),
        "simple_r_squared": round_or_none(simple_model.rsquared),
        "simple_slope_years_per_10x_gdp": round_or_none(simple_slope),
        "simple_slope_ci_95": [
            round_or_none(simple_ci.iloc[0]),
            round_or_none(simple_ci.iloc[1]),
        ],
        "continent_model_r_squared": round_or_none(continent_model.rsquared),
        "continent_model_slope_years_per_10x_gdp": round_or_none(
            controlled_slope
        ),
        "continent_model_slope_ci_95": [
            round_or_none(controlled_ci.iloc[0]),
            round_or_none(controlled_ci.iloc[1]),
        ],
        "median_life_expectancy_by_continent": {
            row.continent: round_or_none(row.median_life_expectancy)
            for row in continent_2007.itertuples()
        },
    },
    "change_1952_2007": {
        "n_countries": int(len(country_change)),
        "mean_life_expectancy_1952": round_or_none(mean_life_1952),
        "mean_life_expectancy_2007": round_or_none(mean_life_2007),
        "mean_life_gain_years": round_or_none(life_gain_mean),
        "median_life_gain_years": round_or_none(life_gain_median),
        "pearson_r_gdp_cagr_vs_life_gain": round_or_none(growth_r),
        "pearson_p_value": round_or_none(growth_p),
        "r_squared": round_or_none(growth_model.rsquared),
        "ols_slope_years_per_1pp_gdp_cagr": round_or_none(
            growth_model.params["gdp_cagr_pct"]
        ),
        "top_gain": {
            "country": top_gain["country"],
            "life_gain_years": round_or_none(top_gain["life_gain_years"]),
            "gdp_cagr_pct": round_or_none(top_gain["gdp_cagr_pct"]),
        },
        "bottom_gain": {
            "country": bottom_gain["country"],
            "life_gain_years": round_or_none(bottom_gain["life_gain_years"]),
            "gdp_cagr_pct": round_or_none(bottom_gain["gdp_cagr_pct"]),
        },
        "mean_life_gain_by_continent": {
            row.continent: round_or_none(row.mean_life_gain)
            for row in growth_by_continent.itertuples()
        },
    },
}

with (RESULT_DIR / "summary.json").open("w", encoding="utf-8") as handle:
    json.dump(summary, handle, indent=2)
    handle.write("\n")

with (RESULT_DIR / "models.txt").open("w", encoding="utf-8") as handle:
    handle.write("2007 CROSS-SECTION: INCOME ONLY\n")
    handle.write("=" * 80 + "\n")
    handle.write(simple_model.summary().as_text())
    handle.write("\n\n2007 CROSS-SECTION: INCOME + CONTINENT\n")
    handle.write("=" * 80 + "\n")
    handle.write(continent_model.summary().as_text())
    handle.write("\n\nCOUNTRY CHANGE: GDP GROWTH AND LIFE EXPECTANCY GAIN\n")
    handle.write("=" * 80 + "\n")
    handle.write(growth_model.summary().as_text())
    handle.write("\n")

print("Saved results/summary.json, results/models.txt and three result tables.")

# %% [markdown]
# ## Interpretation
#
# The 2007 cross-section shows a strong income–health association, but the change
# analysis is much weaker: countries with rapid GDP growth did not systematically
# record larger life-expectancy gains. The contrast is a warning against reading the
# cross-sectional correlation as a causal effect.

