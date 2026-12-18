# Input data

Four files are read by `run_data.py`. The analysis covers 1 July 2019 18:00
to 31 December 2025 23:00 UTC.

| File | Source | Rows | Period |
|---|---|---|---|
| `EXRX_WQ_BTM.csv` | LISICOS, Execution Rocks buoy, bottom sensor | 215,436 | 2019-07-01 18:02 to 2026-01-02 23:33 |
| `EXRX_WQ_SFC.csv` | LISICOS, Execution Rocks buoy, surface sensor | 211,398 | 2019-07-01 18:02 to 2026-01-02 23:33 |
| `tide_wind_hourly.csv` | NOAA station 8516945, Kings Point, New York | 57,006 | 2019-07-01 18:00 to 2025-12-31 23:00 |
| `river_discharge_hourly.csv` | USGS station 01184000, Connecticut River at Thompsonville, Connecticut | 61,368 | 2019-01-01 00:00 to 2025-12-31 23:00 |

## Buoy records

Source: Long Island Sound Integrated Coastal Observing System (LISICOS),
https://lisicos.uconn.edu, station EXRX (40.883 N, 73.728 W).

The two files hold the 15-min records as obtained from LISICOS. Quality
control, hourly averaging and gap filling are done by `run_data.py`.

| Column | Content | Unit |
|---|---|---|
| `station`, `mooring_site_desc` | station name | |
| `depth` | nominal sensor depth | m |
| `pressure` | pressure | dbar |
| `time` | time of the measurement | UTC |
| `lat`, `lon` | position | degrees |
| `T` | temperature | degrees C |
| `S` | practical salinity | |
| `DO` | dissolved oxygen | mg/L |

## Tide and wind

Source: NOAA Center for Operational Oceanographic Products and Services,
station 8516945, https://tidesandcurrents.noaa.gov/stationhome.html?id=8516945

Hourly tide predictions, hourly water level and hourly wind were downloaded
in metric units and in UTC (GMT) and joined on the hour. Tide and water level
refer to mean lower low water (MLLW). Gaps in wind speed and wind direction
were filled by linear interpolation. The file has no missing values.

| Column | Content | Unit |
|---|---|---|
| `time` | start of the hour | UTC |
| `tide` | predicted astronomical tide | m above MLLW |
| `WL` | observed water level | m above MLLW |
| `wind_speed` | wind speed | m/s |
| `wind_dir` | direction the wind blows from | degrees |
| `u_wind` | eastward wind, `-wind_speed * sin(wind_dir)` | m/s |
| `v_wind` | northward wind, `-wind_speed * cos(wind_dir)` | m/s |

The models use `tide`, `u_wind` and `v_wind`.

## River discharge

Source: USGS National Water Information System, station 01184000,
https://waterdata.usgs.gov/monitoring-location/01184000/

The 15-min discharge record was averaged to hourly means. Hours without
observations were filled with the mean of the same month, day and hour in
the other years (1,829 hours, with an empty `station` field). The record
starts in January 2019 because each hour receives the discharge observed
3,118 h (about 130 days) earlier.

| Column | Content | Unit |
|---|---|---|
| `time` | start of the hour | |
| `station` | USGS station number | |
| `discharge` | discharge | cubic feet per second |
