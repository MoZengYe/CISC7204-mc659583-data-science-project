# Data Source and Permissions

## File

`gapminder.csv` contains 1,704 rows and 142 countries observed every five years from
1952 to 2007. It is an uncompressed copy of the dataset returned by
`plotly.express.data.gapminder()` in Plotly 7.1.0, which in turn mirrors the
`gapminder` data package created by Jennifer Bryan.

## Source and attribution

- Data package: [jennybc/gapminder](https://github.com/jennybc/gapminder)
- CRAN distribution: [gapminder](https://CRAN.R-project.org/package=gapminder)
- Original data portal: [Gapminder](https://www.gapminder.org/data/)
- Plotly mirror: [Plotly Express datasets](https://plotly.com/python-api-reference/generated/plotly.express.data.html)

The data package declares `License: CC0` in its
[CRAN metadata](https://cran.r-project.org/web/packages/gapminder/DESCRIPTION),
equivalent to the
[CC0 1.0 Universal public-domain dedication](https://creativecommons.org/publicdomain/zero/1.0/).
The underlying Gapminder material is attributed as requested:

> Based on free material from GAPMINDER.ORG, CC-BY LICENSE.

The dataset is used for non-commercial educational analysis. No personally
identifiable information is present.

## Columns used in the analysis

| Column | Description | Unit |
|---|---|---|
| `country` | Country or territory label | — |
| `continent` | Continent grouping | — |
| `year` | Observation year | calendar year |
| `lifeExp` | Life expectancy at birth | years |
| `pop` | Population | persons |
| `gdpPercap` | GDP per capita, inflation-adjusted | international dollars |
| `iso_alpha` | Three-letter ISO country code | — |
| `iso_num` | Numeric ISO country code | — |
| `centroid_lon` | Country centroid longitude | decimal degrees |
| `centroid_lat` | Country centroid latitude | decimal degrees |

The analysis uses `country`, `continent`, `year`, `lifeExp`, `pop`, and
`gdpPercap`. Descriptive statistics in the original file are preserved.
