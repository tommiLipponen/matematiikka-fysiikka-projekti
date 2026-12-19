"""Streamlit-analyysi Phyphoxin GPS- ja kiihtyvyysmittauksesta."""

from math import atan2, cos, radians, sin, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import signal


ACCELERATION_URL = (
    "https://raw.githubusercontent.com/tommiLipponen/"
    "matematiikka-fysiikka-projekti/main/data/linear_acceleration.csv"
)
LOCATION_URL = (
    "https://raw.githubusercontent.com/tommiLipponen/"
    "matematiikka-fysiikka-projekti/main/data/location.csv"
)

ANALYSIS_START_S = 3.0
ANALYSIS_END_S = 360.0
GAIT_LOW_HZ = 0.8
GAIT_HIGH_HZ = 3.5
PEAK_MIN_DISTANCE_S = 0.25
PEAK_PROMINENCE = 1.5
FOURIER_WINDOW_S = 30.0
EARTH_RADIUS_M = 6_371_000.0


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lataa data ensin kloonatusta reposta ja muuten GitHubin raw-osoitteesta."""
    data_dir = Path(__file__).resolve().parent / "data"
    acceleration_file = data_dir / "linear_acceleration.csv"
    location_file = data_dir / "location.csv"

    acceleration_source = (
        acceleration_file if acceleration_file.exists() else ACCELERATION_URL
    )
    location_source = location_file if location_file.exists() else LOCATION_URL
    return pd.read_csv(acceleration_source), pd.read_csv(location_source)


def prefix_column(data: pd.DataFrame, prefix: str) -> str:
    """Palauttaa sarakkeen nimen ottamatta kantaa merkkijonon astesymboliin."""
    return next(column for column in data if column.startswith(prefix))


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Laskee kahden GPS-pisteen isoympyräetäisyyden metreinä."""
    delta_lat = radians(lat2 - lat1)
    delta_lon = radians(lon2 - lon1)
    start = sin(delta_lat / 2) ** 2
    curved = cos(radians(lat1)) * cos(radians(lat2)) * sin(delta_lon / 2) ** 2
    arc = 2 * atan2(sqrt(start + curved), sqrt(1 - start - curved))
    return EARTH_RADIUS_M * arc


def trim_interval(data: pd.DataFrame) -> pd.DataFrame:
    """Rajaa kiihtyvyys- ja GPS-data samalle yhteiselle aikajaksolle."""
    mask = (data["Time (s)"] >= ANALYSIS_START_S) & (
        data["Time (s)"] <= ANALYSIS_END_S
    )
    return data.loc[mask].reset_index(drop=True)


def sample_rate_hz(time_s: pd.Series) -> float:
    """Laskee mediaaniseen näytevaiheeseen perustuvan näytteenottotaajuuden."""
    return float(1 / np.median(np.diff(time_s.to_numpy())))


def calculate_acceleration_metrics(
    acceleration: pd.DataFrame, column: str
) -> tuple[np.ndarray, np.ndarray, float]:
    """Suodattaa kiihtyvyysdatan ja laskee huiput sekä askelmäärän."""
    sampling_rate = sample_rate_hz(acceleration["Time (s)"])
    signal_values = signal.detrend(acceleration[column].to_numpy())
    sos = signal.butter(
        4,
        [GAIT_LOW_HZ, GAIT_HIGH_HZ],
        btype="bandpass",
        fs=sampling_rate,
        output="sos",
    )
    filtered = signal.sosfiltfilt(sos, signal_values)
    peaks, _ = signal.find_peaks(
        filtered,
        distance=PEAK_MIN_DISTANCE_S * sampling_rate,
        prominence=PEAK_PROMINENCE,
    )
    return filtered, peaks, sampling_rate


def calculate_power_spectrum(
    acceleration: pd.DataFrame, column: str, sampling_rate: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Laskee koko analyysijakson tehospektritiheyden Welch-menetelmällä."""
    frequencies, density = signal.welch(
        signal.detrend(acceleration[column].to_numpy()),
        fs=sampling_rate,
        nperseg=min(8192, len(acceleration)),
    )
    gait_range = (frequencies >= GAIT_LOW_HZ) & (
        frequencies <= GAIT_HIGH_HZ
    )
    dominant_frequency = float(
        frequencies[gait_range][np.argmax(density[gait_range])]
    )
    return frequencies, density, dominant_frequency


def calculate_fourier_steps(
    acceleration: pd.DataFrame,
    column: str,
    sampling_rate: float,
) -> tuple[float, pd.DataFrame]:
    """Yhteensä askelia jakamalla data lyhyeen 30 s Fourier-ikkunoihin."""
    start = float(acceleration["Time (s)"].iloc[0])
    stop = float(acceleration["Time (s)"].iloc[-1])
    boundaries = list(np.arange(start, stop, FOURIER_WINDOW_S)) + [stop]
    results: list[dict[str, float]] = []

    for window_start, window_end in zip(boundaries[:-1], boundaries[1:]):
        selected = acceleration[
            (acceleration["Time (s)"] >= window_start)
            & (
                acceleration["Time (s)"]
                < (window_end if window_end != stop else window_end + 0.001)
            )
        ]
        if len(selected) < 16:
            continue

        frequencies, density = signal.welch(
            signal.detrend(selected[column].to_numpy()),
            fs=sampling_rate,
            nperseg=min(8192, len(selected)),
        )
        gait_range = (frequencies >= GAIT_LOW_HZ) & (
            frequencies <= GAIT_HIGH_HZ
        )
        cadence = float(frequencies[gait_range][np.argmax(density[gait_range])])
        duration = float(
            selected["Time (s)"].iloc[-1] - selected["Time (s)"].iloc[0]
        )
        results.append(
            {
                "Alku (s)": window_start,
                "Loppu (s)": window_end,
                "Hallitsva taajuus (Hz)": cadence,
                "Askeleita": cadence * duration,
            }
        )

    summary = pd.DataFrame(results)
    return float(summary["Askeleita"].sum()), summary


def calculate_gps_metrics(
    location: pd.DataFrame, latitude_column: str, longitude_column: str
) -> tuple[pd.DataFrame, float, float]:
    """Laskee GPS-etäisyydet Haversinen kaavalla ja kumulatiivisen matkan."""
    result = location.copy()
    coordinates = list(zip(result[latitude_column], result[longitude_column]))
    distances = [0.0]
    distances.extend(
        haversine_m(start[0], start[1], end[0], end[1])
        for start, end in zip(coordinates[:-1], coordinates[1:])
    )
    result["Matka edelliseen (m)"] = distances
    result["Kumulatiivinen matka (m)"] = np.cumsum(distances)

    duration = float(result["Time (s)"].iloc[-1] - result["Time (s)"].iloc[0])
    total_distance = float(result["Kumulatiivinen matka (m)"].iloc[-1])
    return result, total_distance, duration


st.set_page_config(
    page_title="Liikkeen analysointi",
    layout="wide",
)

st.title("Liikkeen analysointi GPS- ja kiihtyvyysdatasta")
st.caption(
    "Phyphox-mittaus: kiihtyvyyden huippulaskenta, Fourier-analyysi ja GPS-reitti."
)

acceleration_raw, location_raw = load_data()
axis = "Linear Acceleration y (m/s^2)"
latitude_column = prefix_column(location_raw, "Latitude")
longitude_column = prefix_column(location_raw, "Longitude")

acceleration = trim_interval(acceleration_raw)
location = trim_interval(location_raw).dropna(
    subset=[latitude_column, longitude_column]
)

filtered_acceleration, step_peaks, sampling_rate = calculate_acceleration_metrics(
    acceleration, axis
)
filtered_steps = len(step_peaks)
frequencies, density, dominant_frequency = calculate_power_spectrum(
    acceleration, axis, sampling_rate
)
fourier_steps, fourier_windows = calculate_fourier_steps(
    acceleration, axis, sampling_rate
)
location, distance_m, gps_duration_s = calculate_gps_metrics(
    location, latitude_column, longitude_column
)
average_speed_ms = distance_m / gps_duration_s
step_length_m = distance_m / filtered_steps

metrics = st.columns(5)
metrics[0].metric("Askelmäärä", f"{filtered_steps}", "suodatettu data")
metrics[1].metric("Askelmäärä", f"{fourier_steps:.0f}", "Fourier-analyysi")
metrics[2].metric("Keskinopeus", f"{average_speed_ms * 3.6:.2f} km/h")
metrics[3].metric("Kuljettu matka", f"{distance_m:.1f} m")
metrics[4].metric("Askelpituus", f"{step_length_m:.2f} m")

with st.expander("Analyysin rajaus ja tulosten tulkinta"):
    st.write(
        f"Yhteinen analyysijakso on {ANALYSIS_START_S:.0f}–"
        f"{ANALYSIS_END_S:.0f} s. Raja poistaa alkuvaiheen epätarkan GPS-havainnon "
        "sekä mittauksen alku- ja loppuhetket, joiden aikana liike ei edusta "
        "varsinaista suoritusosuutta."
    )
    st.write(
        "Kiihtyvyyden y-komponentti valittiin, koska kävelyrytmi näkyy siinä "
        f"selkeimmin. Ylipäästösuodatin poistaa alle {GAIT_LOW_HZ:.1f} Hz:n "
        f"taajuudet ja alipäästösuodatin yli {GAIT_HIGH_HZ:.1f} Hz:n taajuudet. "
        "Fourier-askelmäärä lasketaan 30 sekunnin "
        "ikkunoissa, jotta kävely- ja juoksuvaiheiden muuttuva rytmi huomioidaan."
    )
    st.write(
        f"Menetelmien askelmäärien ero on "
        f"{abs(fourier_steps - filtered_steps) / filtered_steps:.1%}. Ero on "
        "odotettu, koska suodatettu menetelmä laskee yksittäiset havaittavat "
        "kiihtyvyyshuiput, kun taas Fourier-menetelmä arvioi kokonaismäärän "
        "hallitsvan askeltaajuuden perusteella. Muuttuva kävely- ja juoksurytmi "
        "sekä taajuusanalyysin rajallinen resoluutio selittävät tämän eron."
    )

st.subheader("Suodatettu kiihtyvyys ja havaitut askeleet")
plot_stride = 4
fig_acc, ax_acc = plt.subplots(figsize=(12, 3.5))
ax_acc.plot(
    acceleration["Time (s)"].to_numpy()[::plot_stride],
    filtered_acceleration[::plot_stride],
    label="Suodatettu kiihtyvyys y",
)
ax_acc.scatter(
    acceleration["Time (s)"].iloc[step_peaks],
    filtered_acceleration[step_peaks],
    color="crimson",
    s=12,
    label="Havaittu askel",
)
ax_acc.set_xlabel("Aika (s)")
ax_acc.set_ylabel("Kiihtyvyys (m/s²)")
ax_acc.grid(alpha=0.3)
ax_acc.legend(loc="upper right")
fig_acc.tight_layout()
st.pyplot(fig_acc, width="stretch")

st.subheader("Suodatuksen tarkempi näkymä")
zoom_start_s = 110.0
zoom_end_s = 130.0
zoom_mask = (acceleration["Time (s)"] >= zoom_start_s) & (
    acceleration["Time (s)"] <= zoom_end_s
)
zoom_peak_mask = (
    (acceleration["Time (s)"].iloc[step_peaks] >= zoom_start_s)
    & (acceleration["Time (s)"].iloc[step_peaks] <= zoom_end_s)
)
fig_zoom, ax_zoom = plt.subplots(figsize=(12, 3.5))
ax_zoom.plot(
    acceleration.loc[zoom_mask, "Time (s)"],
    acceleration.loc[zoom_mask, axis],
    color="0.7",
    linewidth=0.7,
    label="Mitattu y-kiihtyvyys",
)
ax_zoom.plot(
    acceleration.loc[zoom_mask, "Time (s)"],
    filtered_acceleration[zoom_mask.to_numpy()],
    linewidth=1.2,
    label="Suodatettu y-kiihtyvyys",
)
ax_zoom.scatter(
    acceleration["Time (s)"].iloc[step_peaks][zoom_peak_mask],
    filtered_acceleration[step_peaks][zoom_peak_mask.to_numpy()],
    color="crimson",
    s=14,
    label="Havaittu askel",
)
ax_zoom.set_xlabel("Aika (s)")
ax_zoom.set_ylabel("Kiihtyvyys (m/s²)")
ax_zoom.set_xlim(zoom_start_s, zoom_end_s)
ax_zoom.grid(alpha=0.3)
ax_zoom.legend(ncols=3, loc="upper right")
fig_zoom.tight_layout()
st.pyplot(fig_zoom, width="stretch")
st.caption(
    "Lähikuva 110–130 s välillä näyttää kävelystä nopeampaan liikkeeseen "
    "siirtymisen, suodatuksen vaikutuksen ja yksittäiset havaittujen askelten "
    "huiput."
)

st.subheader("Valitun kiihtyvyyskomponentin tehospektritiheys")
fig_psd, ax_psd = plt.subplots(figsize=(12, 3.5))
spectrum_range = frequencies <= 5.0
ax_psd.plot(frequencies[spectrum_range], density[spectrum_range])
ax_psd.axvline(
    dominant_frequency,
    color="crimson",
    linestyle="--",
    label=f"Koko jakson huippu: {dominant_frequency:.2f} Hz",
)
gait_range = (frequencies >= GAIT_LOW_HZ) & (frequencies <= GAIT_HIGH_HZ)
peak_indices, _ = signal.find_peaks(
    density[gait_range],
    prominence=np.max(density[gait_range]) * 0.03,
    distance=10,
)
gait_frequencies = frequencies[gait_range]
gait_densities = density[gait_range]
main_peaks = sorted(
    zip(gait_frequencies[peak_indices], gait_densities[peak_indices]),
    key=lambda peak: peak[1],
    reverse=True,
)[:2]
labels = ("Nopea liike", "Kävely/hitaampi kävely")
for (frequency, peak_density), label in zip(
    sorted(main_peaks, key=lambda peak: peak[0], reverse=True), labels
):
    ax_psd.annotate(
        f"{label}\n{frequency:.2f} Hz",
        xy=(frequency, peak_density),
        xytext=(0, 14),
        textcoords="offset points",
        ha="center",
        fontsize=9,
        arrowprops={"arrowstyle": "-", "color": "black", "lw": 0.8},
    )
ax_psd.set_xlabel("Taajuus (Hz)")
ax_psd.set_ylabel("Tehospektritiheys")
ax_psd.grid(alpha=0.3)
ax_psd.legend()
fig_psd.tight_layout()
st.pyplot(fig_psd, width="stretch")

st.subheader("GPS-reitti")
map_points = location[[latitude_column, longitude_column]].rename(
    columns={latitude_column: "lat", longitude_column: "lon"}
)
st.map(map_points, size=1, color="#2563eb")

with st.expander("Fourier-analyysin laskentaikkunat"):
    st.dataframe(fourier_windows, width="stretch", hide_index=True)

with st.expander("GPS-datan yhteenveto"):
    st.write(
        f"GPS-aikaväli: {location['Time (s)'].iloc[0]:.2f}–"
        f"{location['Time (s)'].iloc[-1]:.2f} s. "
        f"Vaakatarkkuuden mediaani: "
        f"{location['Horizontal Accuracy (m)'].median():.2f} m."
    )
    st.dataframe(
        location[
            [
                "Time (s)",
                latitude_column,
                longitude_column,
                "Horizontal Accuracy (m)",
                "Matka edelliseen (m)",
                "Kumulatiivinen matka (m)",
            ]
        ],
        width="stretch",
        hide_index=True,
    )
