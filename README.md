# Income and Longevity

### A reproducible analysis of 142 countries, 1952–2007

**Author:** Mo Zengye  
**Course:** CISC7204 Data Science and Data Visualization  
**Status:** Completed  

In 2007, national income and life expectancy were strongly related across countries:
a ten-fold difference in GDP per capita was associated with 16.6 more years of life
expectancy. Yet the story changes when countries are followed over time. Between 1952
and 2007, faster income growth explained only 1.3% of the variation in
life-expectancy gains and was not a statistically reliable predictor of health
improvement. The contrast is the central finding of this project.

## 1. Research Question

Across 142 countries between 1952 and 2007:

1. How strongly was national income associated with life expectancy at a point in
   time, and did the association persist after accounting for continent?
2. Did countries with faster growth in GDP per capita also achieve larger gains in
   life expectancy?

The analysis describes associations in the supplied panel. It does not estimate a
causal effect of income on health.

## 2. Dataset Source and Usage Permissions

The project uses the **`gapminder` five-year panel**: 1,704 country-year observations
covering 142 countries in 1952, 1957, …, 2007. The dataset contains no missing values
or duplicate country-year records. The bundled `data/gapminder.csv` is an uncompressed
copy of the dataset returned by `plotly.express.data.gapminder()` in Plotly 7.1.0,
which mirrors Jennifer Bryan's `gapminder` R data package.

| Item | Detail |
|---|---|
| Data package | [jennybc/gapminder](https://github.com/jennybc/gapminder) |
| CRAN distribution | [gapminder on CRAN](https://CRAN.R-project.org/package=gapminder) |
| Original source portal | [Gapminder data](https://www.gapminder.org/data/) |
| Convenience mirror | [Plotly Express datasets](https://plotly.com/python-api-reference/generated/plotly.express.data.html) |
| Package licence | **CC0 1.0 Universal public-domain dedication**, declared as `License: CC0` in the [CRAN metadata](https://cran.r-project.org/web/packages/gapminder/DESCRIPTION) |

The underlying Gapminder material is attributed as requested:
**“Based on free material from GAPMINDER.ORG, CC-BY LICENSE.”**

CC0 permits copying, modification, and redistribution for this educational project.
No personal or confidential data are included. Column definitions and further
provenance notes are in [`data/README.md`](data/README.md).

## 3. Methods and Tools

- **Tools:** Python 3.13, pandas, NumPy, SciPy, statsmodels, Matplotlib, Seaborn,
  Jupyter Notebook.
- **Data validation:** checked row and country counts, year coverage, country-year
  uniqueness, and missingness before analysis.
- **Cross-sectional analysis:** used the 2007 observation for each country. Because
  GDP per capita spans several orders of magnitude, I modelled life expectancy against
  `log10(GDP per capita)`. A one-unit increase in this predictor is a ten-fold income
  difference.
- **Models:** reported Pearson correlation, a simple ordinary least squares (OLS)
  regression, and an OLS model adding continent indicator variables. I compared
  explanatory power using R² and retained the income slope after adjustment.
- **Change analysis:** calculated each country's compound annual growth rate (CAGR)
  of GDP per capita from 1952 to 2007 and the absolute change in life expectancy over
  the same 55 years. I then estimated the correlation and OLS association between
  those two country-level measures.
- **Visualization:** bubble charts retain country population size; a two-panel
  distribution chart shows both 2007 levels and 1952–2007 changes.

The analysis is reproducible from one shared code path: `analysis.py` and
`analysis.ipynb` contain the same workflow and calculations.

## 4. Key Findings

1. **Income and longevity were strongly associated in 2007.** Across 142 countries,
   `log10(GDP per capita)` and life expectancy had a Pearson correlation of
   **r = 0.809** (p < 0.001). The simple OLS fit had **R² = 0.654** and a slope of
   **16.59 years per ten-fold GDP difference** (95% CI: 14.57 to 18.60).
2. **The gradient remained after adding continent indicators.** R² increased to
   **0.767**, while the adjusted income slope was **10.66 years per ten-fold GDP
   difference** (95% CI: 8.26 to 13.06). Geography added material explanatory context.
3. **A large regional gap persisted in 2007.** Median life expectancy was
   **52.93 years in Africa** and **78.61 years in Europe**, a difference of
   **25.68 years**.
4. **Average health improved substantially from 1952 to 2007, but unevenly.** Mean
   life expectancy across the 142 countries rose from **49.06 to 67.01 years**, an
   average gain of **17.95 years** (median gain: 18.39). Average country-level gains
   were **24.41 years in Asia**, **15.67 years in Africa**, and **13.24 years in
   Europe**. Oman recorded the largest gain (**+38.06 years**), while Zimbabwe
   recorded the largest decline (**−4.96 years**).
5. **Faster income growth did not reliably predict larger health gains.** The
   correlation between GDP-per-capita CAGR and life-expectancy change was
   **r = 0.114** (p = 0.175), with **R² = 0.013**. The OLS slope was
   **0.64 years per one percentage point of annual GDP growth**, with a 95% interval
   crossing zero. Income growth therefore explains almost none of the cross-country
   variation in 55-year health improvement.

### Visualization 1 — the 2007 income gradient

![Bubble chart of national income and life expectancy in 2007](images/01_income_vs_life_expectancy_2007.png)

Bubble area scales with population. The dashed line is the pooled OLS fit. The chart
shows the strong positive cross-sectional association and highlights selected
countries, including low-income and high-income cases that sit away from the pooled
trend. A descriptive association should not be read as a causal effect.

### Visualization 2 — growth and health gains, 1952–2007

![Scatter plot of GDP growth and life-expectancy change](images/02_income_growth_vs_life_expectancy_gain.png)

Each point is a country; bubble area scales with 2007 population. The near-flat OLS
line and wide confidence band show that faster long-run GDP growth was not reliably
associated with faster health improvement. Oman and Zimbabwe mark the upper and lower
extremes of life-expectancy change.

### Visualization 3 — regional levels and changes

![Distribution of life expectancy and 55-year change by continent](images/03_life_expectancy_by_continent.png)

Boxes show the interquartile range and lines mark medians; each dot is a country. The
2007 divide and the uneven distribution of gains remain visible without reducing the
data to a single continental average. Oceania contains only two countries in this
panel, so its distribution is descriptive only.

## 5. Limitations

- **Association is not causation.** Countries differ in health systems, education,
  conflict exposure, inequality, and public policy. The analysis does not isolate the
  causal effect of income, and reverse causality is possible.
- **Country averages conceal inequality.** Life expectancy at birth is a national
  period measure and can hide large differences by sex, income, ethnicity, and place.
- **The panel is historical and incomplete.** It ends in 2007 and covers 142
  countries in the package's fixed composition. The results cannot be assumed to
  describe all countries or current conditions. The 1952 and 2007 endpoints also make
  the growth comparison sensitive to those two years.
- **Measurement and model uncertainty remain.** GDP estimates and life tables are
  themselves estimates, and the OLS models use conventional rather than
  country-clustered standard errors. The reported intervals are descriptive.

## 6. Reproduction Instructions

### Requirements

The analysis was run with **Python 3.13.18** on macOS. The versions tested in this
repository are pinned in [`requirements.txt`](requirements.txt).

### Run the script

```bash
git clone https://github.com/MoZengYe/CISC7204-mc659583-data-science-project.git
cd CISC7204-mc659583-data-science-project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python analysis.py
```

The script validates the bundled data, prints the main statistics, and rewrites:

- `images/01_income_vs_life_expectancy_2007.png`
- `images/02_income_growth_vs_life_expectancy_gain.png`
- `images/03_life_expectancy_by_continent.png`
- `results/summary.json`
- `results/models.txt`
- `results/continent_summary_2007.csv`
- `results/growth_by_continent.csv`
- `results/country_change_1952_2007.csv`

No internet connection is required because the data file is included in `data/`.

### Run the notebook

The submitted notebook already contains executed outputs and embedded figures. To
execute it again:

```bash
jupyter lab analysis.ipynb
```

Run all cells from top to bottom. The final `results/summary.json` should report
`r = 0.809` for the 2007 cross-section and `r = 0.1145` for the 55-year growth
comparison. All three PNG files are saved at 300 DPI.

### Repository structure

```text
CISC7204-mc659583-data-science-project/
├── README.md
├── analysis.py
├── analysis.ipynb
├── requirements.txt
├── .gitignore
├── data/
│   ├── README.md
│   └── gapminder.csv
├── images/
│   ├── 01_income_vs_life_expectancy_2007.png
│   ├── 02_income_growth_vs_life_expectancy_gain.png
│   └── 03_life_expectancy_by_continent.png
└── results/
    ├── summary.json
    ├── models.txt
    ├── continent_summary_2007.csv
    ├── growth_by_continent.csv
    └── country_change_1952_2007.csv
```
