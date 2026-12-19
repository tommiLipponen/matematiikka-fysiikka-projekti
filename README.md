# Liikkeen analysointi GPS- ja kiihtyvyysdatasta

Streamlit-prototyyppi analysoi samanaikaisesti Phyphoxilla mitattua
lineaarista kiihtyvyyttä ja GPS-sijaintia.

## Paikallinen käynnistys

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## Lähtödata

- `data/linear_acceleration.csv`
- `data/location.csv`

Sovellus tukee sekä paikallista käynnistystä että Streamlitin suoraa
käynnistystä GitHubin raw-osoitteesta.

## Suora käynnistys GitHubista

```powershell
streamlit run https://raw.githubusercontent.com/tommiLipponen/matematiikka-fysiikka-projekti/main/app.py
```
