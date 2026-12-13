# Movie Recommender System

A Streamlit movie recommendation app built with the TMDB 5000 dataset.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python movies-recommender-system/build_model.py
streamlit run movies-recommender-system/app.py
```

Set `TMDB_API_KEY` to a TMDB API key to load movie posters:

```bash
export TMDB_API_KEY="your_api_key"
```
