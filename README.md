# Seeing the Air

A website that predicts the Air Quality Index of Indian cities from a date or from an outdoor
photo, and explains the result with an AI model. It also has a Presentation tab that shows
how the project was built. A student project, for non-commercial use.

## Files

- `app.py`: the website (Gradio).
- `aqi_app_bundle.joblib`: the trained models and the numbers shown on the site.
- `requirements.txt`: the Python libraries to install.
- `hero_photos.jpg`, `photo_grid.jpg`: example photos shown on the site.

## Running it

Install the libraries with `pip install -r requirements.txt` and start the site with
`python app.py`. The AI advice needs an API key in the environment variable `GEMINI_API_KEY`
or `GROQ_API_KEY`. Without a key the site shows standard CPCB guidance instead.

## Data and credits

Daily AQI: the CPCB daily bulletin, Government of India. Photos and photo model: the Air
Pollution Image Dataset from India and Nepal (Rouniyar et al.), used for non-commercial
purposes.
