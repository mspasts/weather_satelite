from __future__ import annotations

import io
import math
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Konfigurācija un konstantes
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Laikapstākļu un Satelītu Portāls",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SEASONAL_URL = "https://seasonal-api.open-meteo.com/v1/seasonal"
MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"
EUMETSAT_WMS_URL = "https://view.eumetsat.int/geoserver/wms"
RAINVIEWER_API_URL = "https://api.rainviewer.com/public/weather-maps.json"

HTTP_TIMEOUT = 15

WEEKDAYS_LV = {
    0: "Pirmdiena",
    1: "Otrdiena",
    2: "Trešdiena",
    3: "Ceturtdiena",
    4: "Piektdiena",
    5: "Sestdiena",
    6: "Svētdiena",
}

WEEKDAYS_SHORT_LV = {
    0: "Pr",
    1: "Ot",
    2: "Tr",
    3: "Ce",
    4: "Pk",
    5: "Se",
    6: "Sv",
}

WMO_CODES_LV: dict[int, tuple[str, str]] = {
    0: ("Skaidrs laiks", "☀️"),
    1: ("Pārsvarā skaidrs", "🌤️"),
    2: ("Mainīgs mākoņu daudzums", "⛅"),
    3: ("Apmācies", "☁️"),
    45: ("Migla", "🌫️"),
    48: ("Sarma / sasalstoša migla", "🌫️"),
    51: ("Viegla smidzināšana", "🌦️"),
    53: ("Mērena smidzināšana", "🌦️"),
    55: ("Bieza smidzināšana", "🌧️"),
    56: ("Viegla sasalstoša smidzināšana", "🌧️"),
    57: ("Stipra sasalstoša smidzināšana", "🌧️"),
    61: ("Neliels lietus", "🌦️"),
    63: ("Mērens lietus", "🌧️"),
    65: ("Stiprs lietus", "🌧️"),
    66: ("Neliels sasalstošs lietus", "🌧️"),
    67: ("Stiprs sasalstošs lietus", "🌧️"),
    71: ("Neliels sniegs", "🌨️"),
    73: ("Mērens sniegs", "❄️"),
    75: ("Stiprs sniegs", "❄️"),
    77: ("Sniega graudi", "❄️"),
    80: ("Nelielas lietusgāzes", "🌦️"),
    81: ("Mērenas lietusgāzes", "🌧️"),
    82: ("Stipras lietusgāzes", "⛈️"),
    85: ("Neliels sniegputenis", "🌨️"),
    86: ("Stiprs sniegputenis", "❄️"),
    95: ("Pērkona negaiss", "⛈️"),
    96: ("Pērkona negaiss ar nelielu krusu", "⛈️"),
    99: ("Pērkona negaiss ar stipru krusu", "⛈️"),
}

LATVIAN_COAST_STATIONS = [
    {"name": "Jūrmala (Rīgas līcis)", "lat": 57.03, "lon": 23.85},
    {"name": "Saulkrasti", "lat": 57.27, "lon": 24.38},
    {"name": "Kolka", "lat": 57.76, "lon": 22.61},
    {"name": "Ventspils", "lat": 57.40, "lon": 21.52},
    {"name": "Liepāja", "lat": 56.51, "lon": 20.97},
]

SATELLITE_LAYERS: dict[str, dict[str, Any]] = {
    "geocolour": {
        "label": "GeoColour (Dabiskās krāsas / IR nakts skats)",
        "layer": "mtg_fd:rgb_geocolour",
        "description": (
            "Meteosat trešās paaudzes (MTG) apvienotais attēls: dienā attēlo dabiskās "
            "Zemes un mākoņu krāsas, bet naktī parāda infrasarkano mākoņu segu un pilsētu gaismas."
        ),
        "meteosat_only": True,
    },
    "ir108": {
        "label": "Infrasarkanais mākoņu slānis (IR 10.8 µm)",
        "layer": "msg_fes:ir108",
        "description": (
            "Nepārtraukts 24/7 mākoņu augstuma un temperatūras attēls. Spilgti balti laukumi "
            "norāda uz aukstām, augstām mākoņu virsotnēm (nokrišņu vai negaisa zonām)."
        ),
        "meteosat_only": True,
    },
    "airmass": {
        "label": "Gaisa masu karte (RGB Airmass)",
        "layer": "msg_fes:rgb_airmass",
        "description": (
            "Izceļ atmosfēras frontes, ciklonus un gaisa masu atšķirības: zaļgani/zili toņi "
            "parāda siltu un mitru gaisu, bet sarkanīgi/brūni — sausu aukstāku stratosfēras gaisu."
        ),
        "meteosat_only": True,
    },
    "wv062": {
        "label": "Ūdens tvaika kanāls (WV 6.2 µm)",
        "layer": "msg_fes:wv062",
        "description": (
            "Parāda ūdens tvaika koncentrāciju troposfēras vidējā un augšējā slānī — palīdz "
            "saskatīt atmosfēras virpuļus un strūklas straumes arī bez bieziem mākoņiem."
        ),
        "meteosat_only": True,
    },
    "world_ir": {
        "label": "Globālā mākoņu karte (IR 10.8 µm)",
        "layer": "mumi:worldcloudmap_ir108",
        "description": (
            "EUMETSAT apvienotā globālā infrasarkanā mākoņu karte, kas pieejama jebkurai "
            "pilsētai visā pasaulē."
        ),
        "meteosat_only": False,
    },
}

SATELLITE_ZOOMS: dict[str, int] = {
    "Pilsētas apkaime (~700 km)": 450_000,
    "Reģions / Baltija (~1800 km)": 1_200_000,
    "Eiropa / Plašs skats (~4500 km)": 2_800_000,
}

POPULAR_CITIES = [
    "Rīga",
    "Jūrmala",
    "Liepāja",
    "Ventspils",
    "Daugavpils",
    "Valmiera",
    "Tallina",
    "Londona",
]


# ---------------------------------------------------------------------------
# Palīgfunkcijas
# ---------------------------------------------------------------------------
def decode_wmo(code: Any) -> tuple[str, str]:
    """Atgriež WMO laikapstākļu koda aprakstu latviešu valodā un ikonu."""
    if code is None or (isinstance(code, float) and math.isnan(code)):
        return ("Nav datu", "🌡️")
    return WMO_CODES_LV.get(int(code), (f"Kods {int(code)}", "🌡️"))


def wind_direction_lv(degrees: float | None) -> str:
    """Pārvērš vēja azimutu grādos par kompass virzienu latviski."""
    if degrees is None or (isinstance(degrees, float) and math.isnan(degrees)):
        return "—"
    dirs = ["Z", "ZA", "A", "DA", "D", "DR", "R", "ZR"]
    idx = round((degrees % 360) / 45) % 8
    return f"{dirs[idx]} ({round(degrees)}°)"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Aprēķina attālumu kilometros starp divām koordinātām."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def lonlat_to_mercator(lat: float, lon: float) -> tuple[float, float]:
    """Pārvērš WGS84 koordinātas uz EPSG:3857 Web Mercator metriem."""
    r = 6378137.0
    lat_clamped = max(min(lat, 85.0), -85.0)
    x = r * math.radians(lon)
    y = r * math.log(math.tan(math.pi / 4.0 + math.radians(lat_clamped) / 2.0))
    return x, y


def in_meteosat_0deg_coverage(lat: float, lon: float) -> bool:
    """Pārbauda, vai koordinātas atrodas Meteosat 0° diska pārklājumā."""
    return -62.0 <= lat <= 74.0 and -60.0 <= lon <= 60.0


def format_date_lv(date_str: str) -> str:
    """Formatē datumu ar latviešu nedēļas dienas saīsinājumu."""
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    return f"{dt.strftime('%d.%m.')} ({WEEKDAYS_SHORT_LV[dt.weekday()]})"


# ---------------------------------------------------------------------------
# Datu ielāde ar kešatmiņu
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def search_cities(query: str) -> list[dict[str, Any]]:
    """Meklē pilsētas koordinātas Open-Meteo Geocoding API."""
    cleaned = query.strip()
    if not cleaned:
        return []
    resp = requests.get(
        GEOCODING_URL,
        params={"name": cleaned, "count": 10, "language": "lv", "format": "json"},
        timeout=HTTP_TIMEOUT,
    )
    resp.raise_for_status()
    results = resp.json().get("results") or []
    if not results:
        resp_en = requests.get(
            GEOCODING_URL,
            params={"name": cleaned, "count": 10, "language": "en", "format": "json"},
            timeout=HTTP_TIMEOUT,
        )
        resp_en.raise_for_status()
        results = resp_en.json().get("results") or []
    return results


@st.cache_data(ttl=900, show_spinner=False)
def fetch_short_medium_forecast(lat: float, lon: float, forecast_days: int) -> dict[str, Any]:
    """Ielādē pašreizējos laikapstākļus, stundas un 1–16 dienu prognozi."""
    days = max(1, min(int(forecast_days), 16))
    resp = requests.get(
        FORECAST_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "current": (
                "temperature_2m,relative_humidity_2m,apparent_temperature,"
                "pressure_msl,wind_speed_10m,wind_direction_10m,weather_code"
            ),
            "hourly": (
                "temperature_2m,apparent_temperature,precipitation_probability,"
                "precipitation,weather_code"
            ),
            "daily": (
                "weather_code,temperature_2m_max,temperature_2m_min,temperature_2m_mean,"
                "apparent_temperature_max,apparent_temperature_min,"
                "precipitation_sum,precipitation_probability_max,"
                "wind_speed_10m_max,sunrise,sunset"
            ),
            "wind_speed_unit": "ms",
            "forecast_days": days,
            "timezone": "auto",
        },
        timeout=HTTP_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_seasonal_forecast(lat: float, lon: float, total_days: int) -> dict[str, Any]:
    """Ielādē ECMWF SEAS5 sezonālo ansambļa prognozi līdz 30 dienām."""
    days = max(17, min(int(total_days), 30))
    resp = requests.get(
        SEASONAL_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "daily": "temperature_2m_max,temperature_2m_min,temperature_2m_mean,precipitation_sum",
            "forecast_days": days,
            "timezone": "auto",
        },
        timeout=HTTP_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


def build_combined_daily_df(lat: float, lon: float, days: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apvieno 1–16 dienu precīzo prognozi ar 17–30 dienu sezonālo ansambļa prognozi."""
    forecast_data = fetch_short_medium_forecast(lat, lon, min(days, 16))
    daily = forecast_data.get("daily", {})

    rows: list[dict[str, Any]] = []
    times = daily.get("time", [])
    for i, date_str in enumerate(times):
        code = (daily.get("weather_code") or [None] * len(times))[i]
        desc, icon = decode_wmo(code)
        rows.append(
            {
                "date": date_str,
                "label": format_date_lv(date_str),
                "temp_max": daily["temperature_2m_max"][i],
                "temp_min": daily["temperature_2m_min"][i],
                "temp_mean": daily["temperature_2m_mean"][i],
                "precip_sum": daily["precipitation_sum"][i],
                "wind_max": (daily.get("wind_speed_10m_max") or [None] * len(times))[i],
                "weather_code": code,
                "weather_desc": f"{icon} {desc}",
                "ens_p10_min": None,
                "ens_p90_max": None,
                "source": "Augstas izšķirtspējas prognoze (1.–16. d.)",
                "is_seasonal": False,
            }
        )

    if days > 16:
        seasonal_data = fetch_seasonal_forecast(lat, lon, days)
        sdaily = seasonal_data.get("daily", {})
        stimes = sdaily.get("time", [])
        existing_dates = {r["date"] for r in rows}

        max_member_keys = [k for k in sdaily if k.startswith("temperature_2m_max_member")]
        min_member_keys = [k for k in sdaily if k.startswith("temperature_2m_min_member")]

        for i, date_str in enumerate(stimes):
            if date_str in existing_dates or len(rows) >= days:
                continue

            max_vals = [sdaily[k][i] for k in max_member_keys if sdaily[k][i] is not None]
            min_vals = [sdaily[k][i] for k in min_member_keys if sdaily[k][i] is not None]

            p90_max = float(np.percentile(max_vals, 90)) if max_vals else sdaily["temperature_2m_max"][i]
            p10_min = float(np.percentile(min_vals, 10)) if min_vals else sdaily["temperature_2m_min"][i]

            precip_val = sdaily["precipitation_sum"][i]
            if precip_val is not None and precip_val >= 3.0:
                desc_str = "🌧️ Iespējami nokrišņi (sezon.)"
            elif precip_val is not None and precip_val >= 0.5:
                desc_str = "🌦️ Nelieli nokrišņi (sezon.)"
            else:
                desc_str = "⛅ Sezonālā tendence"

            rows.append(
                {
                    "date": date_str,
                    "label": format_date_lv(date_str),
                    "temp_max": sdaily["temperature_2m_max"][i],
                    "temp_min": sdaily["temperature_2m_min"][i],
                    "temp_mean": sdaily["temperature_2m_mean"][i],
                    "precip_sum": precip_val,
                    "wind_max": None,
                    "weather_code": None,
                    "weather_desc": desc_str,
                    "ens_p10_min": round(p10_min, 1) if p10_min is not None else None,
                    "ens_p90_max": round(p90_max, 1) if p90_max is not None else None,
                    "source": "Ilgtermiņa sezonālā prognoze (ECMWF SEAS5)",
                    "is_seasonal": True,
                }
            )

    return pd.DataFrame(rows), forecast_data


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_marine_point(lat: float, lon: float, forecast_days: int) -> dict[str, Any]:
    """Ielādē jūras/ūdens virsmas temperatūru un viļņu prognozi konkrētām koordinātām."""
    days = max(1, min(int(forecast_days), 16))
    resp = requests.get(
        MARINE_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "sea_surface_temperature,wave_height,wave_direction",
            "hourly": "sea_surface_temperature,wave_height",
            "daily": "wave_height_max",
            "forecast_days": days,
            "timezone": "auto",
        },
        timeout=HTTP_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=1800, show_spinner=False)
def find_water_temperature_data(
    lat: float, lon: float, forecast_days: int
) -> dict[str, Any] | None:
    """
    Atrod ūdens virsmas temperatūru pilsētas koordinātās vai, ja pilsēta ir iekšzemē,
    automātiski atrod tuvāko pieejamo jūras/ūdens punktu vienā pakešvaicājumā.
    """
    direct = fetch_marine_point(lat, lon, forecast_days)
    direct_sst = (direct.get("current") or {}).get("sea_surface_temperature")
    if direct_sst is not None:
        return {
            "is_direct": True,
            "distance_km": 0.0,
            "target_lat": lat,
            "target_lon": lon,
            "data": direct,
        }

    # Ģenerējam kandidātpunktus koncentriskos riņķos ap iekšzemes pilsētu
    candidates: list[tuple[float, float, float]] = []
    cos_lat = max(math.cos(math.radians(lat)), 0.2)
    radii_km = [35, 75, 140, 240, 380]
    angles_deg = [0, 45, 90, 135, 180, 225, 270, 315]

    for radius in radii_km:
        dlat_base = radius / 111.0
        dlon_base = radius / (111.0 * cos_lat)
        for deg in angles_deg:
            rad = math.radians(deg)
            clat = max(min(lat + dlat_base * math.cos(rad), 84.0), -84.0)
            clon = ((lon + dlon_base * math.sin(rad) + 180.0) % 360.0) - 180.0
            candidates.append((round(clat, 3), round(clon, 3), float(radius)))

    lats_str = ",".join(str(c[0]) for c in candidates)
    lons_str = ",".join(str(c[1]) for c in candidates)
    resp = requests.get(
        MARINE_URL,
        params={
            "latitude": lats_str,
            "longitude": lons_str,
            "current": "sea_surface_temperature,wave_height",
        },
        timeout=HTTP_TIMEOUT,
    )
    resp.raise_for_status()
    payload = resp.json()
    results = payload if isinstance(payload, list) else [payload]

    valid_hits: list[tuple[float, float, float]] = []
    for cand, res in zip(candidates, results):
        cur = res.get("current") or {}
        if cur.get("sea_surface_temperature") is not None:
            dist = haversine_km(lat, lon, cand[0], cand[1])
            valid_hits.append((dist, cand[0], cand[1]))

    if not valid_hits:
        return None

    valid_hits.sort(key=lambda x: x[0])
    best_dist, best_lat, best_lon = valid_hits[0]
    nearest_data = fetch_marine_point(best_lat, best_lon, forecast_days)
    return {
        "is_direct": False,
        "distance_km": round(best_dist, 1),
        "target_lat": best_lat,
        "target_lon": best_lon,
        "data": nearest_data,
    }


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_latvian_coast_temperatures() -> pd.DataFrame:
    """Ielādē aktuālās ūdens temperatūras Latvijas piekrastes punktos vienā vaicājumā."""
    lats = ",".join(str(s["lat"]) for s in LATVIAN_COAST_STATIONS)
    lons = ",".join(str(s["lon"]) for s in LATVIAN_COAST_STATIONS)
    resp = requests.get(
        MARINE_URL,
        params={
            "latitude": lats,
            "longitude": lons,
            "current": "sea_surface_temperature,wave_height",
            "timezone": "Europe/Riga",
        },
        timeout=HTTP_TIMEOUT,
    )
    resp.raise_for_status()
    payload = resp.json()
    items = payload if isinstance(payload, list) else [payload]

    rows = []
    for station, item in zip(LATVIAN_COAST_STATIONS, items):
        cur = item.get("current") or {}
        rows.append(
            {
                "Vieta": station["name"],
                "Ūdens temp. (°C)": cur.get("sea_surface_temperature"),
                "Viļņu augstums (m)": cur.get("wave_height"),
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(ttl=600, show_spinner=False)
def fetch_satellite_image(
    lat: float,
    lon: float,
    city_name: str,
    layer_id: str,
    half_span_m: int,
    draw_marker: bool = True,
    width: int = 1000,
    height: int = 680,
) -> tuple[bytes, str]:
    """Ielādē EUMETSAT WMS satelīta attēlu un iezīmē izvēlēto pilsētu."""
    layer_cfg = SATELLITE_LAYERS[layer_id]
    wms_layer = layer_cfg["layer"]
    used_fallback = False

    if layer_cfg["meteosat_only"] and not in_meteosat_0deg_coverage(lat, lon):
        wms_layer = SATELLITE_LAYERS["world_ir"]["layer"]
        used_fallback = True

    cx, cy = lonlat_to_mercator(lat, lon)
    half_w = float(half_span_m)
    half_h = half_w * (height / width)

    max_merc = 20037508.34
    minx = max(-max_merc, cx - half_w)
    maxx = min(max_merc, cx + half_w)
    miny = max(-max_merc, cy - half_h)
    maxy = min(max_merc, cy + half_h)

    if maxx - minx < 10_000:
        minx, maxx = cx - 50_000, cx + 50_000
    if maxy - miny < 10_000:
        miny, maxy = cy - 50_000, cy + 50_000

    layers_param = f"{wms_layer},backgrounds:ne_10m_coastline,backgrounds:ne_boundary_lines_land"
    resp = requests.get(
        EUMETSAT_WMS_URL,
        params={
            "service": "WMS",
            "version": "1.3.0",
            "request": "GetMap",
            "layers": layers_param,
            "bbox": f"{minx:.2f},{miny:.2f},{maxx:.2f},{maxy:.2f}",
            "width": width,
            "height": height,
            "crs": "EPSG:3857",
            "styles": "",
            "format": "image/png",
        },
        timeout=25,
    )
    resp.raise_for_status()

    img_bytes = resp.content
    if draw_marker:
        img = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
        draw = ImageDraw.Draw(img)
        px = (cx - minx) / (maxx - minx) * width
        py = (maxy - cy) / (maxy - miny) * height

        if 0 <= px <= width and 0 <= py <= height:
            r_outer = 14
            r_inner = 5
            draw.ellipse(
                [px - r_outer, py - r_outer, px + r_outer, py + r_outer],
                outline=(255, 70, 70, 255),
                width=3,
            )
            draw.ellipse(
                [px - r_inner, py - r_inner, px + r_inner, py + r_inner],
                fill=(255, 230, 0, 255),
                outline=(0, 0, 0, 255),
                width=1,
            )
            draw.line([px - 22, py, px - 8, py], fill=(255, 70, 70, 255), width=2)
            draw.line([px + 8, py, px + 22, py], fill=(255, 70, 70, 255), width=2)
            draw.line([px, py - 22, px, py - 8], fill=(255, 70, 70, 255), width=2)
            draw.line([px, py + 8, px, py + 22], fill=(255, 70, 70, 255), width=2)

            font = ImageFont.load_default()
            label = f" {city_name} "
            bbox_txt = draw.textbbox((0, 0), label, font=font)
            tw = bbox_txt[2] - bbox_txt[0]
            th = bbox_txt[3] - bbox_txt[1]
            tx = min(max(px + 18, 8), width - tw - 14)
            ty = min(max(py - th // 2 - 4, 8), height - th - 14)
            draw.rectangle(
                [tx - 4, ty - 3, tx + tw + 4, ty + th + 5],
                fill=(15, 23, 42, 210),
                outline=(255, 230, 0, 230),
                width=1,
            )
            draw.text((tx, ty), label, fill=(255, 255, 255, 255), font=font)

        out = io.BytesIO()
        img.save(out, format="PNG")
        img_bytes = out.getvalue()

    note = (
        "Pilsēta atrodas ārpus Meteosat 0° pārklājuma zonas — automātiski izmantota globālā IR karte."
        if used_fallback
        else layer_cfg["description"]
    )
    return img_bytes, note


@st.cache_data(ttl=600, show_spinner=False)
def fetch_rainviewer_metadata() -> dict[str, Any] | None:
    """Ielādē jaunākos RainViewer nokrišņu radara laika zīmogus."""
    try:
        resp = requests.get(RAINVIEWER_API_URL, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Grafiku veidošanas funkcijas
# ---------------------------------------------------------------------------
def create_daily_temperature_chart(df: pd.DataFrame, city_name: str, days: int) -> go.Figure:
    """Izveido interaktīvu dienas temperatūras prognozes grafiku (1–30 dienas)."""
    fig = go.Figure()

    # Sezonālās prognozes ansambļa nenoteiktības josla (17.–30. diena)
    seasonal_df = df[df["is_seasonal"]]
    if not seasonal_df.empty and seasonal_df["ens_p90_max"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=seasonal_df["label"],
                y=seasonal_df["ens_p90_max"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=seasonal_df["label"],
                y=seasonal_df["ens_p10_min"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(168, 85, 247, 0.14)",
                name="Sezonālā ansambļa diapazons (10.–90. proc.)",
                hovertemplate="Ansambļa P10 min: %{y:.1f} °C<extra></extra>",
            )
        )

    # Galvenais min–max diapazons
    fig.add_trace(
        go.Scatter(
            x=df["label"],
            y=df["temp_max"],
            mode="lines+markers",
            name="Maksimālā temp. (°C)",
            line=dict(color="#ef4444", width=3),
            marker=dict(size=6),
            hovertemplate="%{x}<br>Maks.: %{y:.1f} °C<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["label"],
            y=df["temp_min"],
            mode="lines+markers",
            name="Minimālā temp. (°C)",
            line=dict(color="#3b82f6", width=3),
            marker=dict(size=6),
            fill="tonexty",
            fillcolor="rgba(59, 130, 246, 0.12)",
            hovertemplate="%{x}<br>Min.: %{y:.1f} °C<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["label"],
            y=df["temp_mean"],
            mode="lines",
            name="Vidējā temp. (°C)",
            line=dict(color="#f59e0b", width=2, dash="dot"),
            hovertemplate="%{x}<br>Vidējā: %{y:.1f} °C<extra></extra>",
        )
    )

    # 0 °C atskaites līnija
    fig.add_hline(y=0, line_dash="dash", line_color="rgba(148, 163, 184, 0.6)", line_width=1)

    # Robežlīnija starp 16. un 17. dienu, ja izvēlētas >16 dienas
    if days > 16 and len(df) > 16:
        boundary_label = df.iloc[15]["label"]
        fig.add_vline(
            x=boundary_label,
            line_dash="dash",
            line_color="#a855f7",
            line_width=2,
        )
        fig.add_annotation(
            x=boundary_label,
            y=1.06,
            yref="paper",
            text="16. d. robeža → Sezonālā prognoze (ECMWF SEAS5)",
            showarrow=False,
            font=dict(color="#a855f7", size=12),
            xanchor="left",
        )

    fig.update_layout(
        title=f"Dienas gaisa temperatūras prognoze — {city_name} ({days} d.)",
        xaxis_title="Datums",
        yaxis_title="Temperatūra (°C)",
        hovermode="x unified",
        height=440,
        margin=dict(l=20, r=20, t=65, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5),
    )
    return fig


def create_hourly_temperature_chart(forecast_data: dict[str, Any], days: int) -> go.Figure:
    """Izveido stundas gaisa temperatūras un sajūtu temperatūras grafiku (līdz 16 dienām)."""
    hourly = forecast_data.get("hourly", {})
    hdf = pd.DataFrame(
        {
            "time": pd.to_datetime(hourly.get("time", [])),
            "temp": hourly.get("temperature_2m", []),
            "apparent": hourly.get("apparent_temperature", []),
            "precip": hourly.get("precipitation", []),
        }
    )

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=hdf["time"],
            y=hdf["precip"],
            name="Nokrišņi (mm/h)",
            marker_color="rgba(56, 189, 248, 0.35)",
            hovertemplate="%{x|%d.%m %H:%M}<br>Nokrišņi: %{y:.1f} mm<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=hdf["time"],
            y=hdf["temp"],
            mode="lines",
            name="Gaisa temperatūra (°C)",
            line=dict(color="#ef4444", width=2.5),
            hovertemplate="%{x|%d.%m %H:%M}<br>Temp.: %{y:.1f} °C<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=hdf["time"],
            y=hdf["apparent"],
            mode="lines",
            name="Sajūtu temperatūra (°C)",
            line=dict(color="#f97316", width=2, dash="dash"),
            hovertemplate="%{x|%d.%m %H:%M}<br>Sajūtas: %{y:.1f} °C<extra></extra>",
        ),
        secondary_y=False,
    )

    fig.add_hline(y=0, line_dash="dot", line_color="rgba(148, 163, 184, 0.5)", secondary_y=False)

    shown_days = min(days, 16)
    fig.update_layout(
        title=f"Stundas temperatūras, sajūtu temperatūras un nokrišņu gaita (pirmās {shown_days} d.)",
        xaxis_title="Laiks",
        hovermode="x unified",
        height=390,
        margin=dict(l=20, r=20, t=55, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5),
    )
    fig.update_yaxes(title_text="Temperatūra (°C)", secondary_y=False)
    fig.update_yaxes(title_text="Nokrišņi (mm/h)", secondary_y=True, showgrid=False)
    return fig


def create_precip_wind_chart(df: pd.DataFrame) -> go.Figure:
    """Izveido dienas nokrišņu un maksimālā vēja ātruma grafiku."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=df["label"],
            y=df["precip_sum"],
            name="Nokrišņu summa (mm)",
            marker_color="rgba(14, 165, 233, 0.7)",
            hovertemplate="%{x}<br>Nokrišņi: %{y:.1f} mm<extra></extra>",
        ),
        secondary_y=False,
    )

    if df["wind_max"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["label"],
                y=df["wind_max"],
                mode="lines+markers",
                name="Maks. vējš (m/s, 1.–16. d.)",
                line=dict(color="#10b981", width=2.5),
                marker=dict(size=5),
                hovertemplate="%{x}<br>Maks. vējš: %{y:.1f} m/s<extra></extra>",
            ),
            secondary_y=True,
        )

    fig.update_layout(
        title="Dienas nokrišņu daudzums un vēja ātrums",
        xaxis_title="Datums",
        hovermode="x unified",
        height=350,
        margin=dict(l=20, r=20, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
    )
    fig.update_yaxes(title_text="Nokrišņi (mm)", secondary_y=False)
    fig.update_yaxes(title_text="Vējš (m/s)", secondary_y=True, showgrid=False)
    return fig


def create_water_temperature_chart(marine_data: dict[str, Any], title_suffix: str) -> go.Figure:
    """Izveido jūras virsmas temperatūras un viļņu augstuma grafiku."""
    hourly = marine_data.get("hourly", {})
    times = pd.to_datetime(hourly.get("time", []))
    sst = hourly.get("sea_surface_temperature", [])
    waves = hourly.get("wave_height", [])

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=times,
            y=sst,
            mode="lines",
            name="Ūdens temperatūra (°C)",
            line=dict(color="#06b6d4", width=3),
            fill="tozeroy",
            fillcolor="rgba(6, 182, 212, 0.14)",
            hovertemplate="%{x|%d.%m %H:%M}<br>Ūdens temp.: %{y:.1f} °C<extra></extra>",
        ),
        secondary_y=False,
    )

    if any(w is not None for w in waves):
        fig.add_trace(
            go.Scatter(
                x=times,
                y=waves,
                mode="lines",
                name="Viļņu augstums (m)",
                line=dict(color="#6366f1", width=2, dash="dot"),
                hovertemplate="%{x|%d.%m %H:%M}<br>Viļņi: %{y:.2f} m<extra></extra>",
            ),
            secondary_y=True,
        )

    fig.update_layout(
        title=f"Ūdens virsmas temperatūras un viļņu prognoze ({title_suffix})",
        xaxis_title="Laiks",
        hovermode="x unified",
        height=400,
        margin=dict(l=20, r=20, t=55, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
    )
    fig.update_yaxes(title_text="Ūdens temperatūra (°C)", secondary_y=False)
    fig.update_yaxes(title_text="Viļņu augstums (m)", secondary_y=True, showgrid=False)
    return fig


# ---------------------------------------------------------------------------
# Galvenā aplikācija
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("🌦️ Laikapstākļu, Ūdens Temperatūras un Satelītu Portāls")
    st.caption(
        "Dati: Open-Meteo (1–16 dienu prognoze, ECMWF SEAS5 līdz 30 dienām, Marine SST) "
        "un EUMETSAT EUMETView satelītattēli."
    )

    # Sānjosla
    with st.sidebar:
        st.header("⚙️ Meklēšana un iestatījumi")

        if "city_query" not in st.session_state:
            st.session_state["city_query"] = "Rīga"

        city_input = st.text_input(
            "Ievadiet pilsētu",
            value=st.session_state["city_query"],
            placeholder="Piemēram: Rīga, Liepāja, Tallina, Londona...",
        )
        st.session_state["city_query"] = city_input

        st.write("Ātrā izvēle:")
        cols_quick = st.columns(4)
        for idx, pop_city in enumerate(POPULAR_CITIES):
            if cols_quick[idx % 4].button(pop_city, width="stretch", key=f"quick_{pop_city}"):
                st.session_state["city_query"] = pop_city
                st.rerun()

        st.divider()

        forecast_days = st.slider(
            "Prognozes ilgums (dienas)",
            min_value=1,
            max_value=30,
            value=14,
            step=1,
            help="1–16 dienas: augstas izšķirtspējas laika prognoze. 17–30 dienas: papildināta ar ECMWF SEAS5 sezonālo ansambļa prognozi.",
        )

        if forecast_days <= 16:
            st.info(f"Izvēlēta **{forecast_days} dienu** īstermiņa/vidēja termiņa prognoze.")
        else:
            st.info(
                f"Izvēlēta **{forecast_days} dienu** prognoze: 1.–16. diena no Open-Meteo NWP, "
                "17.–30. diena no ECMWF SEAS5 sezonālā ansambļa."
            )

        st.divider()
        if st.button("🔄 Atjaunināt visus datus", width="stretch"):
            st.cache_data.clear()
            st.rerun()

    # Pilsētas meklēšana
    if not st.session_state["city_query"].strip():
        st.warning("Lūdzu, ievadiet pilsētas nosaukumu kreisajā sānjoslā.")
        return

    try:
        geo_results = search_cities(st.session_state["city_query"])
    except requests.RequestException as exc:
        st.error(f"Neizdevās savienoties ar ģeokodēšanas servisu: {exc}")
        return

    if not geo_results:
        st.error(
            f"Pilsēta **'{st.session_state['city_query']}'** netika atrasta. "
            "Mēģiniet ievadīt citu nosaukumu vai pārbaudiet pareizrakstību."
        )
        return

    with st.sidebar:
        options = list(range(len(geo_results)))

        def _format_loc(idx: int) -> str:
            g = geo_results[idx]
            parts = [g.get("name", "")]
            if g.get("admin1") and g.get("admin1") != g.get("name"):
                parts.append(g["admin1"])
            if g.get("country"):
                parts.append(g["country"])
            return f"{', '.join(parts)} ({g['latitude']:.2f}, {g['longitude']:.2f})"

        selected_idx = st.selectbox(
            "Precizējiet atrašanās vietu",
            options=options,
            format_func=_format_loc,
        )

    loc = geo_results[selected_idx]
    city_name = loc.get("name", st.session_state["city_query"])
    country = loc.get("country", "")
    admin1 = loc.get("admin1", "")
    lat = float(loc["latitude"])
    lon = float(loc["longitude"])

    location_subtitle = ", ".join(p for p in [city_name, admin1 if admin1 != city_name else "", country] if p)

    # Ielādējam prognozi un ūdens temperatūru
    with st.spinner(f"Ielādēju laikapstākļu un ūdens datus vietai {city_name}..."):
        try:
            daily_df, forecast_data = build_combined_daily_df(lat, lon, forecast_days)
        except requests.RequestException as exc:
            st.error(f"Kļūda, ielādējot laikapstākļu prognozi: {exc}")
            return

        try:
            water_info = find_water_temperature_data(lat, lon, forecast_days)
        except requests.RequestException:
            water_info = None

    current = forecast_data.get("current", {})
    cur_desc, cur_icon = decode_wmo(current.get("weather_code"))
    cur_temp = current.get("temperature_2m")
    cur_app = current.get("apparent_temperature")
    cur_hum = current.get("relative_humidity_2m")
    cur_press = current.get("pressure_msl")
    cur_wind = current.get("wind_speed_10m")
    cur_wind_dir = wind_direction_lv(current.get("wind_direction_10m"))

    st.subheader(f"{cur_icon} {location_subtitle}")
    st.caption(
        f"Koordinātas: `{lat:.4f}° N, {lon:.4f}° E` | Laika josla: `{forecast_data.get('timezone', 'auto')}` "
        f"| Atjaunots: `{current.get('time', '—')}` | Pašreiz: **{cur_desc}**"
    )

    # Galvenie rādītāji (KPI)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(
        "Gaisa temperatūra",
        f"{cur_temp:.1f} °C" if cur_temp is not None else "—",
        f"Sajūtas: {cur_app:.1f} °C" if cur_app is not None else None,
    )

    if water_info and (water_info["data"].get("current") or {}).get("sea_surface_temperature") is not None:
        w_cur = water_info["data"]["current"]
        w_sst = w_cur["sea_surface_temperature"]
        w_delta = (
            "Tieši pie pilsētas"
            if water_info["is_direct"]
            else f"Tuvākā jūra (~{water_info['distance_km']} km)"
        )
        m2.metric("Ūdens temperatūra", f"{w_sst:.1f} °C", w_delta)
    else:
        m2.metric("Ūdens temperatūra", "Nav pieejama", "Iekšzeme / tālu no jūras")

    m3.metric(
        "Vējš",
        f"{cur_wind:.1f} m/s" if cur_wind is not None else "—",
        f"Virziens: {cur_wind_dir}",
    )
    m4.metric(
        "Mitrums un spiediens",
        f"{cur_hum} %" if cur_hum is not None else "—",
        f"{cur_press:.0f} hPa" if cur_press is not None else None,
    )

    period_min = daily_df["temp_min"].min()
    period_max = daily_df["temp_max"].max()
    m5.metric(
        f"Diapazons ({forecast_days} d.)",
        f"{period_min:.1f} .. {period_max:.1f} °C",
        f"Vid.: {daily_df['temp_mean'].mean():.1f} °C",
    )

    # Galvenās sadaļas (cilnes)
    tab_forecast, tab_water, tab_sat = st.tabs(
        [
            "📈 Temperatūras prognoze (1–30 d.)",
            "🌊 Ūdens temperatūra",
            "🛰️ Satelīta meteo attēli",
        ]
    )

    # -----------------------------------------------------------------------
    # 1. CILNE: Temperatūras prognoze
    # -----------------------------------------------------------------------
    with tab_forecast:
        st.plotly_chart(
            create_daily_temperature_chart(daily_df, city_name, forecast_days),
            width="stretch",
        )

        col_h, col_pw = st.columns(2)
        with col_h:
            st.plotly_chart(
                create_hourly_temperature_chart(forecast_data, forecast_days),
                width="stretch",
            )
            if forecast_days > 16:
                st.caption(
                    "Piezīme: stundas izšķirtspējas grafiks ir pieejams pirmajām 16 dienām; "
                    "17.–30. diena ir attēlota dienas prognozes grafikā augstāk."
                )

        with col_pw:
            st.plotly_chart(
                create_precip_wind_chart(daily_df),
                width="stretch",
            )

        with st.expander("📋 Detalizēta dienu prognozes tabula", expanded=False):
            table_df = daily_df[
                [
                    "date",
                    "weather_desc",
                    "temp_min",
                    "temp_mean",
                    "temp_max",
                    "precip_sum",
                    "wind_max",
                    "source",
                ]
            ].rename(
                columns={
                    "date": "Datums",
                    "weather_desc": "Laikapstākļi",
                    "temp_min": "Min. (°C)",
                    "temp_mean": "Vid. (°C)",
                    "temp_max": "Maks. (°C)",
                    "precip_sum": "Nokrišņi (mm)",
                    "wind_max": "Maks. vējš (m/s)",
                    "source": "Datu avots",
                }
            )
            st.dataframe(table_df, width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # 2. CILNE: Ūdens temperatūra
    # -----------------------------------------------------------------------
    with tab_water:
        if water_info is None:
            st.warning(
                "Šai atrašanās vietai tuvumā netika atrasts jūras vai okeāna ūdens temperatūras režģa punkts."
            )
        else:
            mdata = water_info["data"]
            mcur = mdata.get("current") or {}
            sst_now = mcur.get("sea_surface_temperature")
            wave_now = mcur.get("wave_height")
            wave_dir = wind_direction_lv(mcur.get("wave_direction"))

            if water_info["is_direct"]:
                st.success(
                    f"Parādīta jūras virsmas temperatūra tieši pilsētas **{city_name}** piekrastē "
                    f"(`{water_info['target_lat']:.2f}° N, {water_info['target_lon']:.2f}° E`)."
                )
            else:
                st.info(
                    f"Pilsēta **{city_name}** atrodas iekšzemē. Automātiski atrasts tuvākais jūras "
                    f"punkts **~{water_info['distance_km']} km** attālumā "
                    f"(`{water_info['target_lat']:.2f}° N, {water_info['target_lon']:.2f}° E`)."
                )

            wc1, wc2, wc3, wc4 = st.columns(4)
            wc1.metric("Pašreizējā ūdens temp.", f"{sst_now:.1f} °C" if sst_now is not None else "—")
            wc2.metric("Viļņu augstums", f"{wave_now:.2f} m" if wave_now is not None else "Nav datu")
            wc3.metric("Viļņu virziens", wave_dir if wave_now is not None else "—")

            hourly_sst = [x for x in (mdata.get("hourly") or {}).get("sea_surface_temperature", []) if x is not None]
            if hourly_sst:
                wc4.metric(
                    f"Ūdens temp. diapazons ({min(forecast_days, 16)} d.)",
                    f"{min(hourly_sst):.1f} .. {max(hourly_sst):.1f} °C",
                )
            else:
                wc4.metric("Prognoze", "—")

            title_sfx = city_name if water_info["is_direct"] else f"tuvākā jūra pie {city_name}"
            st.plotly_chart(
                create_water_temperature_chart(mdata, title_sfx),
                width="stretch",
            )
            if forecast_days > 16:
                st.caption("Piezīme: jūras ūdens temperatūras modelis sniedz prognozi līdz 16 dienām.")

        st.divider()
        st.subheader("🇱🇻 Latvijas piekrastes ūdens temperatūras šobrīd")
        try:
            lv_coast_df = fetch_latvian_coast_temperatures()
            c_tbl, c_bar = st.columns([1, 1.3])
            with c_tbl:
                st.dataframe(lv_coast_df, width="stretch", hide_index=True)
            with c_bar:
                bar_fig = go.Figure(
                    go.Bar(
                        x=lv_coast_df["Vieta"],
                        y=lv_coast_df["Ūdens temp. (°C)"],
                        text=lv_coast_df["Ūdens temp. (°C)"].map(
                            lambda v: f"{v:.1f} °C" if pd.notna(v) else "—"
                        ),
                        textposition="outside",
                        marker_color="#06b6d4",
                    )
                )
                bar_fig.update_layout(
                    title="Ūdens temperatūra Baltijas jūrā un Rīgas līcī (°C)",
                    yaxis_title="°C",
                    height=300,
                    margin=dict(l=20, r=20, t=45, b=20),
                )
                st.plotly_chart(bar_fig, width="stretch")
        except requests.RequestException as exc:
            st.warning(f"Neizdevās ielādēt Latvijas piekrastes datus: {exc}")

    # -----------------------------------------------------------------------
    # 3. CILNE: Satelīta meteo attēli
    # -----------------------------------------------------------------------
    with tab_sat:
        st.markdown(
            "Reāllaika meteoroloģiskie satelīta attēli no **EUMETSAT** (Meteosat / MTG) ar valstu robežām un krasta līnijām."
        )

        sc1, sc2, sc3 = st.columns([1.6, 1.2, 0.8])
        with sc1:
            selected_layer = st.selectbox(
                "Satelīta kanāls / attēla veids",
                options=list(SATELLITE_LAYERS.keys()),
                format_func=lambda k: SATELLITE_LAYERS[k]["label"],
            )
        with sc2:
            selected_zoom_label = st.selectbox(
                "Skata mērogs",
                options=list(SATELLITE_ZOOMS.keys()),
                index=1,
            )
        with sc3:
            show_marker = st.checkbox("Atzīmēt pilsētu", value=True)

        half_span = SATELLITE_ZOOMS[selected_zoom_label]

        with st.spinner("Lejupielādēju jaunāko satelīta meteo attēlu..."):
            try:
                img_bytes, layer_note = fetch_satellite_image(
                    lat=lat,
                    lon=lon,
                    city_name=city_name,
                    layer_id=selected_layer,
                    half_span_m=half_span,
                    draw_marker=show_marker,
                )
                st.image(
                    img_bytes,
                    caption=f"{SATELLITE_LAYERS[selected_layer]['label']} — {city_name} ({selected_zoom_label})",
                    width="stretch",
                )
                st.info(layer_note)
            except requests.RequestException as exc:
                st.error(f"Neizdevās ielādēt EUMETSAT satelīta attēlu: {exc}")

        st.subheader("Vairāku satelīta kanālu salīdzinājums")
        compare_keys = (
            ["geocolour", "ir108", "airmass"]
            if in_meteosat_0deg_coverage(lat, lon)
            else ["world_ir"]
        )
        comp_cols = st.columns(len(compare_keys))
        for col, ckey in zip(comp_cols, compare_keys):
            with col:
                try:
                    c_bytes, _ = fetch_satellite_image(
                        lat=lat,
                        lon=lon,
                        city_name=city_name,
                        layer_id=ckey,
                        half_span_m=half_span,
                        draw_marker=show_marker,
                        width=700,
                        height=500,
                    )
                    st.image(
                        c_bytes,
                        caption=SATELLITE_LAYERS[ckey]["label"],
                        width="stretch",
                    )
                except requests.RequestException:
                    st.warning(f"Neizdevās ielādēt slāni: {SATELLITE_LAYERS[ckey]['label']}")

        rv_meta = fetch_rainviewer_metadata()
        if rv_meta and (rv_meta.get("radar") or {}).get("past"):
            latest_ts = rv_meta["radar"]["past"][-1]["time"]
            dt_utc = datetime.fromtimestamp(latest_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            st.caption(
                f"Papildu operatīvā radara atjauninājums (RainViewer): jaunākais kadrs `{dt_utc}`."
            )


if __name__ == "__main__":
    main()
