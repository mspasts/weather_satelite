# 🌦️ Laikapstākļu, Ūdens Temperatūras un Satelītu Portāls

Streamlit tīmekļa aplikācija latviešu valodā, kas ļauj ievadīt jebkuru pilsētu, izvēlēties laika prognozes ilgumu no **1 līdz 30 dienām**, apskatīt interaktīvus temperatūras grafikus, jūras/ūdens temperatūru un reāllaika satelīta meteoroloģiskos attēlus.

## Iespējas

- **Pilsētu meklēšana**: meklēšana latviešu vai angļu valodā, izmantojot Open-Meteo Geocoding API, kā arī ātrās izvēles pogas populārām pilsētām.
- **1–30 dienu prognoze**:
  - **1.–16. diena**: augstas izšķirtspējas laika prognoze (`Open-Meteo Forecast API`).
  - **17.–30. diena**: ilgtermiņa sezonālā ansambļa prognoze (`Open-Meteo Seasonal API`, ECMWF SEAS5) ar 10.–90. procentiles nenoteiktības joslu.
- **Interaktīvi grafiki (Plotly)**:
  - Dienas maksimālā, vidējā un minimālā temperatūra (`°C`).
  - Stundas gaisa un sajūtu temperatūra kopā ar nokrišņiem.
  - Dienas nokrišņu daudzums un maksimālais vēja ātrums.
- **Ūdens temperatūra**:
  - Jūras virsmas temperatūra (`sea_surface_temperature`) un viļņu augstums (`Open-Meteo Marine API`).
  - Iekšzemes pilsētām automātiski tiek atrasts tuvākais pieejamais jūras punkts ar norādītu attālumu.
  - Atsevišķs Latvijas piekrastes ūdens temperatūru pārskats (`Jūrmala`, `Saulkrasti`, `Kolka`, `Ventspils`, `Liepāja`).
- **Satelīta meteo attēli**:
  - Tiešsaistes EUMETSAT EUMETView WMS attēli ar krasta līnijām, valstu robežām un pilsētas atzīmi kartē (`GeoColour`, `IR 10.8 µm`, `Gaisa masas RGB`, `Ūdens tvaiks WV 6.2 µm`, `Globālā mākoņu karte IR`).

## Uzstādīšana un palaišana

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run weather_streamlit.py
```

## Datu avoti

- [Open-Meteo](https://open-meteo.com/) (Geocoding, Weather Forecast, Seasonal Forecast ECMWF SEAS5, Marine Weather)
- [EUMETSAT EUMETView WMS](https://view.eumetsat.int/) (Meteosat / MTG satelītu attēli)
- [RainViewer](https://www.rainviewer.com/) (radara kadru metadati)
