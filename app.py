"""AQI predictor for Indian cities.

A Gradio web app: pick a city, predict the AQI from a date or an outdoor photo, then get
plain-language advice from an AI model. The trained models are loaded from
aqi_app_bundle.joblib, which is created by the export step of the project notebook.
"""
import base64, difflib, html, inspect, io, os, re, time

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import requests
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = joblib.load(os.path.join(HERE, 'aqi_app_bundle.joblib'))

cities = BUNDLE['cities']                # one row per city: city_key, city, state
ALIASES = BUNDLE['aliases']              # older city names, e.g. bangalore -> Bengaluru
DATE_MODEL = BUNDLE['date_model']        # trained date model and its city averages
MAE_BY_MONTH = BUNDLE['mae_by_month']    # typical error of the date model in each month
AQI_LOOKUP = BUNDLE['aqi_lookup']        # recorded AQI by (city, date)
POLLUTANTS = BUNDLE['pollutant_facts']   # main pollutants by city and month, as text
IMAGE_MODEL = BUNDLE['image_model']      # trained photo model
USE_CITY_PRIOR = BUNDLE['use_city_prior']
N_EMB = BUNDLE['n_emb']                  # number of CNN features the photo model expects
PRIOR = BUNDLE['prior']                  # usual AQI per city and month, for the photo model
PHOTO_CITIES = set(BUNDLE['photo_cities'])
IMG_SIZE = BUNDLE['img_size']
CITY_ID = {key: i for i, key in enumerate(cities.city_key)}


# ---------------------------------------------------------------- prediction
CPCB_BANDS = [(50, 'Good'), (100, 'Satisfactory'), (200, 'Moderate'),
              (300, 'Poor'), (400, 'Very Poor'), (np.inf, 'Severe')]


IMAGE_BANDS = [(50, 'Good'), (100, 'Moderate'), (150, 'Unhealthy for Sensitive Groups'),
               (200, 'Unhealthy'), (300, 'Very Unhealthy'), (np.inf, 'Severe')]


def cpcb_status(a):
  """Status scale of the aqi sheet (upper bound inclusive: 50 is Good)."""
  return next(name for hi, name in CPCB_BANDS if a <= hi)


def image_class(a):
  """Class scale of the image sheet (upper bound exclusive: 150 is Unhealthy)."""
  return next(name for hi, name in IMAGE_BANDS if a < hi)


def _norm(s):
  return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9 ]', ' ', str(s).lower())).strip()


_N_CITY = cities.city.map(_norm)


_N_STATE = cities.state.map(_norm)


def city_options(text, k=6, cutoff=0.75):
  """Ranked [(city_key, how)] for free text. A state name returns all its cities."""
  q = _norm(text)
  if not q:
    return []
  parts = [q] + [p for p in (_norm(p) for p in re.split(r'[,/]', str(text))) if p and p != q]
  out = {}

  def add(keys, how):
    for key in keys:
      out.setdefault(key, how)

  for p in parts:
    if p in ALIASES:
      add(cities.city_key[cities.city == ALIASES[p]], 'alias')
  for p in parts:
    add(cities.city_key[_N_CITY == p], 'exact')
  inside = cities.city_key[[bool(re.search(rf'\b{re.escape(c)}\b', q)) for c in _N_CITY]]
  add(sorted(inside, key=len, reverse=True), 'contains')
  add(cities.city_key[[c.startswith(q) for c in _N_CITY]], 'prefix')
  for p in parts:
    add(cities.city_key[_N_STATE == p], 'state')
  ratio = lambda a, b: difflib.SequenceMatcher(None, a, b).ratio()
  scored = [(max(ratio(p, c) for p in parts), key) for c, key in zip(_N_CITY, cities.city_key)]
  scored += [(max(ratio(p, a) for p in parts), key)
             for a, target in ALIASES.items() for key in cities.city_key[cities.city == target]]
  add([key for s, key in sorted(scored, reverse=True) if s >= cutoff][:k], 'fuzzy')
  opts = list(out.items())
  return opts if any(how == 'state' for _, how in opts) else opts[:k]


DATE_FEATS = ['city_id', 'doy_sin', 'doy_cos', 'month', 'dow', 'year',
              'clim_city_month', 'clim_city', 'clim_state_month']


def date_features(df, clim):
  """Features that exist for any date, including dates after the data ends."""
  df = df.copy()
  doy = df['date'].dt.dayofyear
  df['doy_sin'], df['doy_cos'] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
  df['month'], df['dow'] = df['date'].dt.month, df['date'].dt.dayofweek
  df['year'] = df['date'].dt.year + (doy - 1) / 365.25
  df['city_id'] = df['city_key'].map(CITY_ID).fillna(-1)
  df = (df.join(clim['city_month'], on=['city_key', 'month']).join(clim['city'], on='city_key')
        .join(clim['state_month'], on=['state', 'month']))
  df['clim_city'] = df['clim_city'].fillna(clim['overall'])
  df['clim_state_month'] = df['clim_state_month'].fillna(df['clim_city'])
  df['clim_city_month'] = df['clim_city_month'].fillna(df['clim_state_month'])
  return df


def predict_for_date(city_key, date):
  """AQI + status for a city on a date. Uses the recorded value when the sheet has one."""
  date = pd.Timestamp(date).normalize()
  state = cities.state[cities.city_key == city_key].iloc[0]
  x = date_features(pd.DataFrame({'city_key': [city_key], 'state': [state], 'date': [date]}),
                    DATE_MODEL['clim'])
  pred = float(np.clip(DATE_MODEL['model'].predict(x[DATE_FEATS])[0], 0, 500))
  out = {'city': city_key, 'date': str(date.date()), 'source': 'model',
         'aqi': round(pred), 'air_quality': cpcb_status(round(pred)),
         'typical_error': f'+/- {MAE_BY_MONTH.get(date.month, MAE_BY_MONTH.mean()):.0f} AQI',
         'model_aqi': round(pred)}
  if (city_key, date) in AQI_LOOKUP.index:
    rec = float(AQI_LOOKUP[(city_key, date)])
    out.update(source='recorded', aqi=round(rec), air_quality=cpcb_status(round(rec)),
               typical_error='n/a (measured)')
  return out


def decode(image_bytes):
  im = Image.open(io.BytesIO(image_bytes)).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
  return np.asarray(im, dtype=np.uint8)


def haze_features(rgb):
  """Hand-made haze cues: haze lifts the dark channel and flattens contrast, colour, edges."""
  x = rgb.astype(np.float32) / 255.0
  r, g, b = x[..., 0], x[..., 1], x[..., 2]
  mx, mn = x.max(-1), x.min(-1)
  gray = 0.299 * r + 0.587 * g + 0.114 * b
  sat = (mx - mn) / np.maximum(mx, 1e-6)
  dark = ndimage.minimum_filter(mn, size=15)
  gy, gx = np.gradient(gray)
  edge = np.hypot(gx, gy)
  hist = np.histogram(gray, bins=64, range=(0, 1))[0] / gray.size
  hist = hist[hist > 0]
  rg, yb = r - g, 0.5 * (r + g) - b
  top = slice(0, x.shape[0] // 3)  # upper third: mostly sky in these photos
  return np.array([
      dark.mean(), np.percentile(dark, 90), gray.mean(), gray.std(), sat.mean(), sat.std(),
      edge.mean(), np.percentile(edge, 90), -(hist * np.log2(hist)).sum(),
      np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()),
      gray[top].mean(), sat[top].mean(), (b[top] - r[top]).mean(), edge[top].mean(),
  ], dtype=np.float32)


def build_embedder():
  """ImageNet-pretrained EfficientNetB0 as a frozen feature extractor (1280 numbers per image)."""
  try:
    import tensorflow as tf
    net = tf.keras.applications.EfficientNetB0(include_top=False, weights='imagenet',
                                               pooling='avg', input_shape=(IMG_SIZE, IMG_SIZE, 3))
    return lambda batch: np.asarray(net.predict(batch.astype('float32'), verbose=0))
  except Exception as e:  # no TensorFlow, or no internet to download the weights
    print(f'CNN embeddings disabled ({type(e).__name__}: {e}); using haze features only')
    return None


def city_prior(kind, name, month):
  """Typical AQI for this city (or state) in this month: how 'city' enters the image model."""
  table = PRIOR['city_month'] if kind == 'city' else PRIOR['state_month']
  if (name, month) in table.index:
    return float(table[(name, month)])
  if kind == 'city' and name in PRIOR['city'].index:
    return float(PRIOR['city'][name])
  return float(PRIOR['overall'])


def predict_from_image(city_key, image_bytes, date=None):
  """AQI + air quality for a photo taken in a city. `date` defaults to today (sets the season)."""
  month = pd.Timestamp(date if date is not None else pd.Timestamp.today()).month
  rgb = decode(image_bytes)
  feats = [EMBED(rgb[None])[0]] if N_EMB else []
  feats.append(haze_features(rgb))
  if USE_CITY_PRIOR:
    feats.append([city_prior('city', city_key, month)])
  aqi_hat = float(np.clip(IMAGE_MODEL.predict(np.concatenate(feats)[None])[0], 0, 500))
  return {'city': city_key, 'aqi': round(aqi_hat), 'air_quality': cpcb_status(round(aqi_hat)),
          'image_dataset_class': image_class(round(aqi_hat)),
          'city_has_training_photos': city_key in PHOTO_CITIES}


# ---------------------------------------------------------------- AI adviser prompts
SYSTEM = (
    'You are an air-quality adviser for people living in India. Use the CPCB AQI scale: '
    'Good 0-50, Satisfactory 51-100, Moderate 101-200, Poor 201-300, Very Poor 301-400, '
    'Severe 401-500. Rules: write plain text without Markdown, with short lines starting '
    'with "-", and stay under 200 words. Base statements about pollutants on the data you '
    'are given, and say clearly when a cause is a general, likely one rather than a measured '
    'one. Do not invent numbers. Do not name product brands or prices; give specifications '
    'instead. This is general information, not medical advice: tell people with symptoms to '
    'see a doctor.')


MENU = {  # number: (text shown to the user, question sent to Gemini)
    '1': ('Which air purifier do I need?',
          'Which air purifier is needed at this AQI? Give the filter type, the clean air '
          'delivery rate to look for in a small, medium and large room, and where to place it.'),
    '2': ('Which mask should I wear, and when?',
          'Which mask should I wear at this AQI, when should I wear it, and how do I fit and '
          'replace it?'),
    '3': ('Advice for children, older people and people with asthma or heart disease',
          'Give specific precautions at this AQI for children, older people, pregnant women '
          'and people with asthma or heart disease.'),
    '4': ('Is it safe to exercise or go outdoors today?',
          'Is outdoor exercise or outdoor work safe at this AQI? Say what to avoid, which '
          'times of day are usually better, and what to do indoors instead.'),
    '5': ('How can we reduce pollution at home and in our area?',
          'What practical steps can a household and a neighbourhood in this city take to '
          'reduce these pollutants? Separate what helps today from what helps long term.'),
}


def model_candidates(client):
  """Asks the API which models this key can use for text, and orders them best first."""
  offered = [m.name.split('/')[-1] for m in client.models.list()
             if 'generateContent' in (m.supported_actions or [])]
  skip = ('image', 'tts', 'live', 'audio', 'embed', 'robotics', 'computer', 'native',
          'banana', 'transcribe', 'omni', 'customtools')
  text = [n for n in offered if n.startswith('gemini') and not any(s in n for s in skip)]

  def rank(n):  # "latest" flash names first, then other flash models, stable ones, newest
    version = re.search(r'gemini-(\d+(?:\.\d+)?)', n)
    return (n.endswith('-latest') and 'flash' in n, 'flash' in n,
            'preview' not in n and 'exp' not in n, float(version.group(1)) if version else 0.0)

  ranked = sorted(text, key=rank, reverse=True)
  full = [n for n in ranked if 'lite' not in n][:3]
  lite = [n for n in ranked if 'lite' in n][:2]  # smaller models, tried when the others are busy
  return full + lite, offered


def send_with_retry(chat_session, prompt, waits=(5, 15)):
  """Sends a message. If Gemini is busy (503) or rate-limited (429), waits and tries again."""
  for wait in list(waits) + [None]:
    try:
      return chat_session.send_message(prompt).text
    except Exception as e:
      busy = any(code in str(e) for code in ('503', '429', 'UNAVAILABLE', 'RESOURCE_EXHAUSTED'))
      if not busy or wait is None:
        raise
      print(f'  Gemini is busy, trying again in {wait} seconds...')
      time.sleep(wait)

# ---------------------------------------------------------------- AI adviser (Gemini, Groq)
# Keys are read from the environment variables GEMINI_API_KEY and GROQ_API_KEY, which are set
# in the web host's settings and never written in this file. One is enough.
# When both are set, Gemini is tried first and Groq is the backup.
GEMINI_KEY, GROQ_KEY = os.getenv('GEMINI_API_KEY'), os.getenv('GROQ_API_KEY')
GROQ_URL = 'https://api.groq.com/openai/v1'
GEMINI, GEMINI_MODELS, GROQ_MODELS = None, [], []

if GEMINI_KEY:
  try:
    from google import genai
    from google.genai import types
    GEMINI = genai.Client(api_key=GEMINI_KEY)
    GEMINI_MODELS = model_candidates(GEMINI)[0]
    print('Gemini models to try:', ', '.join(GEMINI_MODELS))
  except Exception as e:
    GEMINI, GEMINI_MODELS = None, []
    print(f'Gemini is not available ({type(e).__name__}): {str(e)[:200]}')

if GROQ_KEY:
  try:
    r = requests.get(GROQ_URL + '/models', headers={'Authorization': f'Bearer {GROQ_KEY}'},
                     timeout=20)
    r.raise_for_status()
    ids = [m['id'] for m in r.json()['data']]
    skip = ('guard', 'whisper', 'tts', 'vision')
    chat_ids = [i for i in ids if 'llama' in i and not any(s in i for s in skip)]
    GROQ_MODELS = sorted(chat_ids, key=lambda i: ('versatile' in i, '70b' in i), reverse=True)[:3]
    if os.getenv('GROQ_MODEL'):  # optional: name a model yourself
      GROQ_MODELS.insert(0, os.getenv('GROQ_MODEL'))
    print('Groq models to try:', ', '.join(GROQ_MODELS))
  except Exception as e:
    print(f'Groq is not available ({type(e).__name__}): {str(e)[:200]}')


def ask_llm(prompt):
  """Returns (answer, who answered), or (None, reason) when nobody answered."""
  errors = []
  for name in list(GEMINI_MODELS):
    chat = GEMINI.chats.create(
        model=name, config=types.GenerateContentConfig(system_instruction=SYSTEM))
    try:
      answer = send_with_retry(chat, prompt, waits=(2,))
    except Exception as e:
      errors.append(f'{name}: {str(e)[:100]}')
      continue
    GEMINI_MODELS.remove(name)
    GEMINI_MODELS.insert(0, name)  # use the model that answered first next time
    return (answer or '').strip(), f'Gemini ({name})'
  for name in list(GROQ_MODELS):
    try:
      r = requests.post(
          GROQ_URL + '/chat/completions', headers={'Authorization': f'Bearer {GROQ_KEY}'},
          json={'model': name, 'temperature': 0.3,
                'messages': [{'role': 'system', 'content': SYSTEM},
                             {'role': 'user', 'content': prompt}]},
          timeout=60)
      r.raise_for_status()
      answer = r.json()['choices'][0]['message']['content']
    except Exception as e:
      errors.append(f'{name}: {type(e).__name__} {str(e)[:100]}')
      continue
    GROQ_MODELS.remove(name)
    GROQ_MODELS.insert(0, name)
    return (answer or '').strip(), f'Groq ({name})'
  return None, '; '.join(errors) or 'no AI key is set for this app'


def advice_reply(prompt):
  answer, info = ask_llm(prompt)
  if answer is None:
    print('AI adviser failed:', info)  # details go to the app log, not to the visitor
    return 'The AI adviser could not answer just now. Please try again in a minute.'
  return (f'{answer}\n\n*Answered by {info}. General information from an AI model, '
          'not medical advice.*')


def pollutant_facts(city_key, month):
  """Main pollutants recorded for this city, for the month when there is enough data."""
  return POLLUTANTS.get((city_key, int(month))) or POLLUTANTS.get(city_key) or 'not available'


# ---------------------------------------------------------------- look and feel
STATS = BUNDLE.get('stats')
assert STATS, ('aqi_app_bundle.joblib was made by an older export step. Run step 14 of the '
               'notebook again and upload the new file.')

BANDS = [  # name, lowest AQI, colour, colour for text, health impact (CPCB), what to do (ours)
    ('Good', 0, '#16A34A', '#15803D', 'Minimal impact.',
     'Enjoy outdoor activity as usual.'),
    ('Satisfactory', 51, '#84CC16', '#4D7C0F', 'Minor breathing discomfort to sensitive people.',
     'Sensitive people should watch for breathing discomfort.'),
    ('Moderate', 101, '#EAB308', '#A16207',
     'Breathing discomfort to people with lung or heart disease, children and older adults.',
     'People with asthma or heart disease, children and older adults should limit hard '
     'exercise outdoors.'),
    ('Poor', 201, '#F97316', '#C2410C', 'Breathing discomfort to most people on prolonged exposure.',
     'Cut down long or hard outdoor activity and consider wearing a mask.'),
    ('Very Poor', 301, '#DC2626', '#B91C1C', 'Respiratory illness on prolonged exposure.',
     'Stay indoors when possible and wear an N95 mask outside.'),
    ('Severe', 401, '#9F1239', '#9F1239',
     'Affects healthy people and seriously affects those with existing diseases.',
     'Avoid outdoor activity and keep windows shut.'),
]
BAND = {b[0]: b for b in BANDS}
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

CSS = """
body, gradio-app, .gradio-container {background: #F6F4EC !important;}
.gradio-container {max-width: 1080px !important; width: 100% !important; margin: 0 auto !important;}
.aq, .aq * {box-sizing: border-box;}
.aq {color: #10231C; line-height: 1.5; font-size: 15px; min-width: 0; max-width: 100%;}

.aq-hero {position: relative; overflow: hidden; border-radius: 28px; padding: 40px 40px 34px;
  color: #FFFFFF; display: flex; gap: 32px; align-items: center; justify-content: space-between;
  flex-wrap: wrap; box-shadow: 0 24px 60px -30px rgba(6,78,59,.6);
  background: radial-gradient(520px 280px at 88% -8%, rgba(190,242,100,.40), transparent 62%),
              radial-gradient(460px 260px at -4% 112%, rgba(245,208,111,.28), transparent 60%),
              linear-gradient(135deg, #053B2E 0%, #0A6349 46%, #169C77 100%);}
.aq-hero-text {flex: 1 1 380px;}
.aq-eyebrow {font-size: 12px; letter-spacing: .18em; text-transform: uppercase; font-weight: 700;
  color: rgba(255,255,255,.82);}
.aq-title {font-size: 48px; font-weight: 800; line-height: 1.04; letter-spacing: -.02em;
  margin-top: 10px; color: #FFFFFF;}
.aq-sub {font-size: 17px; color: rgba(255,255,255,.9); margin-top: 12px; max-width: 520px;}
.aq-chips {display: flex; gap: 10px; flex-wrap: wrap; margin-top: 22px;}
.aq-chip {background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.24);
  border-radius: 999px; padding: 7px 14px; font-size: 13px; color: #FFFFFF;}
.aq-chip, .aq-chip * {color: #FFFFFF !important;}
.aq-chip b {font-weight: 800;}
.aq-hero-photo {height: 252px; width: auto; border-radius: 18px; display: block;
  border: 3px solid rgba(255,255,255,.4); box-shadow: 0 18px 40px -18px rgba(0,0,0,.65);}

.aq-section {display: flex; align-items: center; gap: 12px; margin: 10px 2px 0;}
.aq-num {width: 30px; height: 30px; border-radius: 999px; color: #FFFFFF; font-weight: 800;
  font-size: 14px; display: flex; align-items: center; justify-content: center; flex: none;
  background: linear-gradient(135deg, #047857, #10B981);}
.aq-section-title {font-size: 19px; font-weight: 800; letter-spacing: -.01em; color: #10231C;}
.aq-section-sub {font-size: 14px; color: #5C6F66;}

.aq-card {background: #FFFFFF; border: 1px solid #E7E4D8; border-radius: 22px;
  padding: 24px 26px; box-shadow: 0 14px 40px -28px rgba(16,35,28,.4);}
.aq-empty {color: #5C6F66; text-align: center; padding: 34px 20px;
  background: linear-gradient(160deg, #F1F8EE 0%, #FBFAF4 100%); border: 1px dashed #CFE0C8;}
.aq-result-top {display: flex; gap: 26px; align-items: center; flex-wrap: wrap;}
.aq-aqi {font-size: 88px; font-weight: 800; line-height: .95; letter-spacing: -.03em;}
.aq-aqi-label {font-size: 11px; letter-spacing: .14em; text-transform: uppercase; font-weight: 700;
  color: #5C6F66; margin-top: 6px;}
.aq-pill {display: inline-block; padding: 5px 16px; border-radius: 999px; font-weight: 800;
  font-size: 15px;}
.aq-place {font-size: 20px; font-weight: 700; margin-top: 10px; color: #10231C;}
.aq-note {font-size: 13.5px; color: #5C6F66; margin-top: 4px;}
.aq-scale {position: relative; margin-top: 24px; padding-top: 12px;}
.aq-scale-bar {display: flex; height: 12px; border-radius: 999px; overflow: hidden;}
.aq-scale-bar div {flex: 1;}
.aq-scale-marker {position: absolute; top: 3px; width: 4px; height: 30px; margin-left: -2px;
  background: #10231C; border-radius: 3px; box-shadow: 0 0 0 3px #FFFFFF;}
.aq-scale-labels {display: flex; margin-top: 7px; font-size: 11px; color: #5C6F66;}
.aq-scale-labels div {flex: 1; text-align: center;}
.aq-grid2 {display: grid; grid-template-columns: repeat(auto-fit, minmax(min(240px, 100%), 1fr)); gap: 12px;
  margin-top: 20px;}
.aq-mini {background: #F3F7EF; border-radius: 14px; padding: 12px 16px; font-size: 14.5px;
  color: #10231C;}
.aq-mini-h {font-size: 11px; letter-spacing: .1em; text-transform: uppercase; font-weight: 800;
  color: #047857; margin-bottom: 4px;}
.aq-year-bars {display: grid; grid-auto-flow: column; grid-auto-columns: minmax(0, 1fr); gap: 6px;
  height: 120px; margin-top: 10px;}
.aq-year-col {flex: 1; display: flex; flex-direction: column; align-items: center;
  justify-content: flex-end; height: 100%; min-width: 0;}
.aq-year-bar {width: 100%; border-radius: 6px 6px 2px 2px; min-height: 3px;}
.aq-year-val {font-size: 10.5px; color: #5C6F66; margin-bottom: 3px; white-space: nowrap;}
.aq-year-lab {font-size: 11px; color: #5C6F66; margin-top: 6px;}
.aq-now .aq-year-lab, .aq-now .aq-year-val {color: #10231C; font-weight: 800;}
.aq-now .aq-year-bar {outline: 2px solid #10231C; outline-offset: 2px;}

#advice, #answer {background: #FFFFFF; border: 1px solid #E7E4D8; border-radius: 18px;
  padding: 8px 24px; min-height: 56px;}

.aq-slide {background: #FFFFFF; border: 1px solid #E7E4D8; border-radius: 24px;
  padding: 34px 38px 30px; box-shadow: 0 14px 40px -28px rgba(16,35,28,.4);}
.aq-kicker {font-size: 12px; letter-spacing: .16em; text-transform: uppercase; font-weight: 800;
  color: #047857;}
.aq-h {font-size: 31px; font-weight: 800; letter-spacing: -.02em; line-height: 1.15;
  margin: 8px 0 8px; color: #10231C;}
.aq-lead {font-size: 16px; color: #45584F; max-width: 780px;}
.aq-h3 {font-size: 15px; font-weight: 800; margin: 26px 0 4px; color: #10231C;}
.aq-tiles {display: grid; grid-template-columns: repeat(auto-fit, minmax(min(180px, 100%), 1fr)); gap: 14px;
  margin-top: 22px;}
.aq-tile {background: linear-gradient(160deg, #F1F8EE 0%, #FBFAF4 100%); border: 1px solid #E1EAD9;
  border-radius: 18px; padding: 18px 20px;}
.aq-big {font-size: 38px; font-weight: 800; letter-spacing: -.02em; line-height: 1.05;
  color: #065F46; background: linear-gradient(110deg, #065F46, #0D9488);
  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;}
.aq-tile-text {font-size: 14px; color: #45584F; margin-top: 8px;}
.aq-flow {display: flex; flex-wrap: wrap; align-items: stretch; gap: 8px; margin-top: 12px;}
.aq-step {background: #FFFFFF; border: 1px solid #D6E4CF; border-radius: 14px; padding: 10px 14px;
  font-size: 14px; font-weight: 700; display: flex; align-items: center; color: #10231C;}
.aq-step small {display: block; font-weight: 500; color: #5C6F66; font-size: 12.5px;}
.aq-key {background: linear-gradient(135deg, #047857, #10B981); color: #FFFFFF;
  border-color: transparent;}
.aq-key, .aq-key * {color: #FFFFFF !important;}
.aq-key small {color: rgba(255,255,255,.86) !important;}
.aq-arrow {align-self: center; color: #7C8F85; font-size: 18px;}
.aq-bars {display: grid; gap: 9px; margin-top: 10px;}
.aq-bar-row {display: grid; grid-template-columns: minmax(96px, 168px) 1fr 52px; gap: 10px;
  align-items: center; font-size: 14px; color: #10231C;}
.aq-bar-track {background: #EFEDE3; border-radius: 999px; height: 14px; overflow: hidden;}
.aq-bar-fill {height: 100%; border-radius: 999px;}
.aq-bar-val {font-weight: 800; text-align: right;}
.aq-cols {display: grid; grid-template-columns: repeat(auto-fit, minmax(min(300px, 100%), 1fr)); gap: 20px;
  margin-top: 18px;}
.aq-panel {background: #FBFAF4; border: 1px solid #E7E4D8; border-radius: 18px;
  padding: 18px 22px;}
.aq-panel-h {font-size: 15px; font-weight: 800; color: #10231C; margin-bottom: 2px;}
.aq-panel-big {font-size: 28px; font-weight: 800; letter-spacing: -.02em; color: #065F46;
  margin: 2px 0 8px;}
.aq-list {display: grid; gap: 8px; font-size: 14.5px; margin-top: 8px; color: #10231C;}
.aq-list b {color: #065F46;}
.aq-item {display: flex; gap: 10px; align-items: flex-start;}
.aq-dot {width: 22px; height: 22px; border-radius: 999px; background: #D1FAE5; color: #065F46;
  font-size: 12px; font-weight: 800; display: flex; align-items: center; justify-content: center;
  flex: none; margin-top: 1px;}
.aq-small {font-size: 13px; color: #5C6F66; margin-top: 12px;}
.aq-photo {width: 100%; max-width: 460px; border-radius: 14px; display: block; margin-top: 10px;}
.aq-footer {color: #6B7C73; font-size: 12.5px; line-height: 1.65; margin: 6px 4px 0;}
#advice em, #answer em {color: #5C6F66;}
.aq-cols > div, .aq-grid2 > div, .aq-tiles > div {min-width: 0;}
.aq svg {max-width: 100%; height: auto;}

@media (max-width: 640px) {
  .gradio-container .main {padding: 14px !important;}
  .aq-hero {padding: 26px 22px 24px; border-radius: 22px; gap: 20px;}
  .aq-title {font-size: 36px;}
  .aq-sub {font-size: 15.5px;}
  .aq-hero-photo {height: 190px;}
  .aq-card {padding: 18px 16px;}
  .aq-aqi {font-size: 68px;}
  .aq-result-top {gap: 14px;}
  .aq-slide {padding: 22px 18px 20px; border-radius: 20px;}
  .aq-h {font-size: 24px;}
  .aq-big {font-size: 32px;}
  .aq-year-bars {gap: 3px;}
  .aq-year-val {font-size: 9px;}
  .aq-year-lab {font-size: 9.5px;}
  .aq-scale-labels {font-size: 9.5px;}
  .aq-mini {padding: 12px 12px;}
  .aq-bar-row {grid-template-columns: minmax(84px, 120px) 1fr 44px; font-size: 13px;}
  #advice, #answer {padding: 6px 16px;}
}
"""

FORCE_LIGHT_JS = """
() => {
  const use_light = () => document.body.classList.remove('dark');
  use_light();
  new MutationObserver(use_light).observe(document.body, {attributes: true, attributeFilter: ['class']});
}
"""


def make_theme():
  """Off-white and green. Each colour is set one by one, so an unknown name is skipped."""
  try:
    theme = gr.themes.Soft(
        primary_hue='emerald', neutral_hue='stone', radius_size='lg',
        font=[gr.themes.GoogleFont('Plus Jakarta Sans'), 'ui-sans-serif', 'system-ui', 'sans-serif'])
  except Exception:
    theme = gr.themes.Soft()
  colours = {
      'body_background_fill': '#F6F4EC', 'background_fill_primary': '#FFFFFF',
      'background_fill_secondary': '#F3F7EF', 'block_background_fill': '#FFFFFF',
      'block_border_color': '#E7E4D8', 'border_color_primary': '#E7E4D8',
      'block_label_background_fill': '#F3F7EF', 'block_label_text_color': '#45584F',
      'block_title_text_color': '#10231C', 'body_text_color': '#10231C',
      'body_text_color_subdued': '#5C6F66', 'input_background_fill': '#FBFAF4',
      'input_border_color': '#DCD9CB', 'input_border_color_focus': '#10B981',
      'button_primary_background_fill': 'linear-gradient(135deg, #047857 0%, #10B981 100%)',
      'button_primary_background_fill_hover': 'linear-gradient(135deg, #065F46 0%, #059669 100%)',
      'button_primary_text_color': '#FFFFFF', 'button_primary_border_color': 'transparent',
      'button_secondary_background_fill': '#FFFFFF', 'button_secondary_border_color': '#CFE3D4',
      'button_secondary_text_color': '#065F46',
      'checkbox_label_background_fill': '#FBFAF4', 'checkbox_label_border_color': '#DCD9CB',
      'checkbox_label_background_fill_selected': '#D1FAE5',
      'checkbox_label_text_color_selected': '#065F46',
  }
  sizes = {'block_radius': '18px', 'block_border_width': '1px', 'button_large_radius': '14px',
           'block_shadow': '0 10px 30px -26px rgba(16,35,28,.4)'}
  settings = dict(sizes)
  for name, value in colours.items():  # the same colours in dark mode keeps the page light
    settings[name] = value
    settings[name + '_dark'] = value
  for name, value in settings.items():
    try:
      theme.set(**{name: value})
    except Exception:
      pass
  return theme


# ---------------------------------------------------------------- small HTML pieces
def _date_long(text):
  d = pd.Timestamp(text)
  return f'{d.day} {d.month_name()} {d.year}'


def _month_year(text):
  d = pd.Timestamp(text)
  return f'{d.month_name()[:3]} {d.year}'


def band_of(aqi):
  return BAND[cpcb_status(aqi)]


def place_name(city_key):
  """'Delhi, Delhi' is shown as 'Delhi'. Other cities keep their state."""
  city, _, state = city_key.partition(', ')
  return city if city == state else city_key


def _tile(big, text):
  return (f'<div class="aq-tile"><div class="aq-big">{big}</div>'
          f'<div class="aq-tile-text">{text}</div></div>')


def _tiles(items):
  return '<div class="aq-tiles">' + ''.join(_tile(big, text) for big, text in items) + '</div>'


def _flow(steps, key=()):
  """A row of boxes joined by arrows. steps: text or (text, small text); key: boxes in green."""
  parts = []
  for i, step in enumerate(steps):
    text, small = step if isinstance(step, tuple) else (step, '')
    small = f'<small>{small}</small>' if small else ''
    cls = 'aq-step aq-key' if i in key else 'aq-step'
    parts.append(f'<div class="{cls}"><div>{text}{small}</div></div>')
  return '<div class="aq-flow">' + '<div class="aq-arrow">&rarr;</div>'.join(parts) + '</div>'


def _ramp(t):
  """A colour from green (low) through amber to red (high), for t from 0 to 1."""
  stops = ['#84CC16', '#EAB308', '#F97316', '#DC2626']
  t = min(max(t, 0), 1) * (len(stops) - 1)
  i = min(int(t), len(stops) - 2)
  a, b = stops[i], stops[i + 1]
  mix = [round(int(a[k:k + 2], 16) + (int(b[k:k + 2], 16) - int(a[k:k + 2], 16)) * (t - i))
         for k in (1, 3, 5)]
  return '#{:02X}{:02X}{:02X}'.format(*mix)


def _bars(rows, top=None, digits=0, unit=''):
  """Horizontal bars. rows: (label, value, colour)."""
  top = top or max(v for _, v, _ in rows)
  out = []
  for label, value, colour in rows:
    out.append(
        f'<div class="aq-bar-row"><div>{label}</div><div class="aq-bar-track">'
        f'<div class="aq-bar-fill" style="width:{max(value / top * 100, 1.5):.1f}%;'
        f'background:{colour}"></div></div><div class="aq-bar-val">{value:.{digits}f}{unit}</div>'
        '</div>')
  return '<div class="aq-bars">' + ''.join(out) + '</div>'


def _columns(values, labels, colours, texts, now=None):
  """Upright bars, one per label."""
  top = max(max(values), 1e-9)
  cols = []
  for i, (value, label, colour, text) in enumerate(zip(values, labels, colours, texts)):
    cls = 'aq-year-col aq-now' if i == now else 'aq-year-col'
    cols.append(
        f'<div class="{cls}"><div class="aq-year-val">{text}</div>'
        f'<div class="aq-year-bar" style="height:{value / top * 78:.1f}%;background:{colour}"></div>'
        f'<div class="aq-year-lab">{label}</div></div>')
  return '<div class="aq-year-bars">' + ''.join(cols) + '</div>'


def _numbered(items):
  rows = ''.join(f'<div class="aq-item"><div class="aq-dot">{i}</div><div>{text}</div></div>'
                 for i, text in enumerate(items, 1))
  return f'<div class="aq-list">{rows}</div>'


def _listed(items):
  return '<div class="aq-list">' + ''.join(f'<div>{text}</div>' for text in items) + '</div>'


def _panel(title, body, big=''):
  big = f'<div class="aq-panel-big">{big}</div>' if big else ''
  return f'<div class="aq-panel"><div class="aq-panel-h">{title}</div>{big}{body}</div>'


def _slide(kicker, title, lead, body):
  return (f'<div class="aq"><div class="aq-slide"><div class="aq-kicker">{kicker}</div>'
          f'<div class="aq-h">{title}</div><div class="aq-lead">{lead}</div>{body}</div></div>')


def section_title(number, title, sub=''):
  sub = f'<div class="aq-section-sub">{sub}</div>' if sub else ''
  return (f'<div class="aq"><div class="aq-section"><div class="aq-num">{number}</div>'
          f'<div><div class="aq-section-title">{title}</div>{sub}</div></div></div>')


# ---------------------------------------------------------------- result card
def message_card(text):
  return f'<div class="aq"><div class="aq-card aq-empty">{html.escape(text)}</div></div>'


def scale_position(aqi):
  """Where an AQI sits on the six-band scale, from 0 to 100. Every band has the same width."""
  edges = [0, 50, 100, 200, 300, 400, 500]
  a = min(max(float(aqi), 0), 500)
  for i in range(6):
    if a <= edges[i + 1]:
      return (i + (a - edges[i]) / (edges[i + 1] - edges[i])) / 6 * 100
  return 100.0


def year_chart(city_key, month):
  """The usual AQI of this city in each month, with the chosen month marked."""
  usual = PRIOR['city_month']
  values = [float(usual[(city_key, m)]) if (city_key, m) in usual.index else None
            for m in range(1, 13)]
  if sum(v is not None for v in values) < 6:
    return ''
  bars = _columns([v or 0 for v in values], MONTHS,
                  [band_of(v)[2] if v is not None else '#E7E4D8' for v in values],
                  [f'{v:.0f}' if v is not None else '' for v in values], now=month - 1)
  return ('<div class="aq-mini" style="margin-top:12px"><div class="aq-mini-h">'
          f'Usual AQI in {html.escape(city_key.split(",")[0])} through the year</div>{bars}</div>')


def result_card(res, note):
  name, _, colour, text_colour, health, action = BAND[res['air_quality']]
  when = pd.Timestamp(res['date'])
  pill_text = '#FFFFFF' if name in ('Very Poor', 'Severe') else '#10231C'
  segments = ''.join(f'<div style="background:{b[2]}"></div>' for b in BANDS)
  labels = ''.join(f'<div>{b[0]}</div>' for b in BANDS)
  pollutants = pollutant_facts(res['city'], when.month)
  return (
      '<div class="aq"><div class="aq-card">'
      '<div class="aq-result-top">'
      f'<div><div class="aq-aqi" style="color:{text_colour}">{res["aqi"]}</div>'
      '<div class="aq-aqi-label">Air Quality Index</div></div>'
      f'<div><span class="aq-pill" style="background:{colour};color:{pill_text}">{name}</span>'
      f'<div class="aq-place">{html.escape(place_name(res["city"]))}, '
      f'{_date_long(res["date"])}</div>'
      f'<div class="aq-note">{html.escape(note)}</div></div></div>'
      f'<div class="aq-scale"><div class="aq-scale-bar">{segments}</div>'
      f'<div class="aq-scale-marker" style="left:{scale_position(res["aqi"]):.1f}%"></div>'
      f'<div class="aq-scale-labels">{labels}</div></div>'
      '<div class="aq-grid2">'
      f'<div class="aq-mini"><div class="aq-mini-h">Health impact</div>{health}</div>'
      f'<div class="aq-mini"><div class="aq-mini-h">What to do</div>{action}</div></div>'
      '<div class="aq-mini" style="margin-top:12px"><div class="aq-mini-h">'
      f'Main pollutants recorded here</div>{html.escape(pollutants)}</div>'
      f'{year_chart(res["city"], when.month)}'
      '</div></div>')


def read_date(text, default_today=False):
  text = str(text or '').strip()[:10]
  if not text and default_today:
    return pd.Timestamp.today().normalize()
  return pd.to_datetime(text, format='%Y-%m-%d', errors='coerce')


FIRST_QUESTION = (
    'Answer under four headings: 1. What this AQI means for health. 2. Likely causes of '
    'these pollutants in this city and season. 3. How to stay safe today. 4. Steps we can '
    'take to reduce the pollution.')


def advise(res):
  """The AI explanation of one result. When no AI model answers, the standard guidance."""
  if not res:
    return ''
  answer, info = ask_llm(advice_context(res) + FIRST_QUESTION)
  if answer is None:
    print('AI adviser failed:', info)  # details go to the app log, not to the visitor
    name, _, _, _, health, action = BAND[res['air_quality']]
    return ('The AI adviser is busy right now, so here is the standard guidance for this '
            f'category.\n\n**{name}.** {health} {action}\n\n*Health impact as stated by the '
            'CPCB. Please try again in a minute for a fuller answer.*')
  return (f'{answer}\n\n*Answered by {info}. General information from an AI model, '
          'not medical advice.*')



# ---------------------------------------------------------------- buttons
def find_cities(text):
  """Fills the list of matching cities while the user types."""
  choices = [key for key, _ in city_options(text)]
  return gr.Dropdown(choices=choices, value=choices[0] if choices else None)


def by_date(city, date_text):
  """Returns (result card, prediction to remember, first text for the advice box)."""
  if not city:
    return message_card('Type a city and pick it from the list first.'), None, ''
  date = read_date(date_text)
  if pd.isna(date):
    return message_card('Please write the date as YYYY-MM-DD, for example 2026-12-15.'), None, ''
  res = predict_for_date(city, date)
  if res['source'] == 'recorded':
    note = 'Recorded value from the CPCB data for this day.'
  else:
    note = f"Estimate from the date model. Typical error for this month: {res['typical_error']}."
  return result_card(res, note), res, 'Getting advice...'


def by_photo(city, image, date_text):
  if not city:
    return message_card('Type a city and pick it from the list first.'), None, ''
  if image is None:
    return message_card('Upload an outdoor photo first.'), None, ''
  date = read_date(date_text, default_today=True)
  if pd.isna(date):
    return message_card('Please write the date as YYYY-MM-DD, or leave it empty.'), None, ''
  buffer = io.BytesIO()
  image.convert('RGB').save(buffer, 'PNG')
  res = predict_from_image(city, buffer.getvalue(), date)
  res['date'] = str(date.date())
  note = 'Estimate from the photo model.'
  if not res['city_has_training_photos']:
    note += ' We have no training photos for this city, so this is less reliable.'
  return result_card(res, note), res, 'Getting advice...'


def advice_context(res):
  """The facts about one prediction that every Gemini question starts with."""
  when = pd.Timestamp(res['date'])
  how = {'recorded': 'measured value', 'model': 'date model estimate'}.get(
      res.get('source'), 'photo model estimate')
  return (f"City: {res['city']}. AQI: {res['aqi']} ({res['air_quality']} on the CPCB scale), "
          f"{how}, for {when.month_name()} {when.year}.\n"
          'Main pollutants recorded for this city in CPCB daily bulletins: '
          f"{pollutant_facts(res['city'], when.month)}.\n")


QUESTIONS = {label: question for label, question in MENU.values()}


def follow_up(res, label):
  if not res:
    return 'Get a prediction first.'
  if not label:
    return 'Choose a question first.'
  return advice_reply(advice_context(res) + 'Question: ' + QUESTIONS[label])


# ---------------------------------------------------------------- photos and header
def _image_uri(name):
  """A picture from the app folder as text the page can show, or '' when it is missing."""
  path = os.path.join(HERE, name)
  if not os.path.exists(path):
    return ''
  with open(path, 'rb') as f:
    return 'data:image/jpeg;base64,' + base64.b64encode(f.read()).decode()


HERO_PHOTO, GRID_PHOTO = _image_uri('hero_photos.jpg'), _image_uri('photo_grid.jpg')
S = STATS
_hero_photo = (f'<img class="aq-hero-photo" src="{HERO_PHOTO}" alt="The same city on a clean '
               'day and on a polluted day">' if HERO_PHOTO else '')
HERO = (
    '<div class="aq"><div class="aq-hero"><div class="aq-hero-text">'
    '<div class="aq-eyebrow">Air quality in Indian cities</div>'
    '<div class="aq-title">Seeing the Air</div>'
    '<div class="aq-sub">Predict the Air Quality Index of a city from a date or from an '
    'outdoor photo, then find out what it means and what to do.</div>'
    '<div class="aq-chips">'
    f'<div class="aq-chip"><b>{S["n_cities"]}</b> cities</div>'
    f'<div class="aq-chip"><b>{S["aqi_rows"]:,}</b> daily readings</div>'
    f'<div class="aq-chip"><b>{S["photo_rows"]:,}</b> labelled photos</div>'
    f'</div></div>{_hero_photo}</div></div>')
FOOTER = (
    '<div class="aq"><div class="aq-footer">A student project. Predictions are estimates and '
    f'can be wrong: the date model is off by about {S["date_scores"]["model"]["MAE"]:.0f} AQI '
    'points on average, and photo estimates are less reliable for cities without training '
    'photos. The advice is general information, not medical advice.<br>'
    'Data: daily AQI from the CPCB daily bulletin, Government of India. Photos and photo model: '
    'Air Pollution Image Dataset from India and Nepal (Rouniyar et al.), used for '
    'non-commercial purposes. Health impact per category as stated by the CPCB.</div></div>')
EMPTY_CARD = message_card('Your result will appear here. Choose a city, then predict from a '
                          'date or a photo.')


# ---------------------------------------------------------------- Presentation tab
def _scatter_svg(scatter):
  """Colourfulness of the photos against AQI, one dot per photo session."""
  points = scatter['points']
  xs = [p[0] for p in points]
  x0, x1 = min(xs), max(xs)
  w, h, left, bottom, top = 400, 250, 62, 36, 10
  dots, grid = [], []
  for x, y in points:
    cx = left + (x - x0) / (x1 - x0) * (w - left - 12)
    cy = top + (1 - min(y, 500) / 500) * (h - top - bottom)
    dots.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{band_of(y)[2]}" '
                'stroke="#FFFFFF" stroke-width="1"/>')
  for value in (0, 100, 200, 300, 400, 500):
    cy = top + (1 - value / 500) * (h - top - bottom)
    grid.append(f'<line x1="{left}" y1="{cy:.1f}" x2="{w - 8}" y2="{cy:.1f}" stroke="#ECE9DD"/>'
                f'<text x="{left - 8}" y="{cy + 4:.1f}" text-anchor="end" font-size="11" '
                f'fill="#5C6F66">{value}</text>')
  return (f'<svg viewBox="0 0 {w} {h}" style="width:100%;max-width:460px;display:block" '
          'role="img" aria-label="Colourfulness of photos against AQI">'
          + ''.join(grid) + ''.join(dots)
          + f'<text x="{(left + w) / 2:.0f}" y="{h - 8}" text-anchor="middle" font-size="12" '
          'fill="#45584F">Colourfulness of the photo (less to more)</text>'
          f'<text x="14" y="{h / 2 - 12:.0f}" text-anchor="middle" font-size="12" fill="#45584F" '
          f'transform="rotate(-90 14 {h / 2 - 12:.0f})">Measured AQI</text></svg>')


def build_slides():
  date, mix, cross = S['date_scores'], S['category_mix'], S['cross_check']
  winter, monsoon = S['winter_bad_share'], S['monsoon_bad_share']
  by_kind = [loc['matched_to'] for loc in S['locations']]
  mismatch = S['label_mismatch_rows']
  labels_ok = ('All' if mismatch == 0 else f'All but {mismatch}' if mismatch < 100
               else f'{S["label_match_share"]:.1f}%')
  top_share = max(S['bad_share_by_month'])
  green, grey = '#059669', '#B9C4BC'

  problem = _slide(
      'Why this project', 'Polluted air is common, and most cities have one monitor',
      'The Air Quality Index (AQI) is one number from 0 to 500 that says how polluted the air '
      'is. We wanted a way to estimate it for any Indian city, on any date or from one photo.',
      _tiles([
          (f'{S["share_above_100"]:.0f}%', 'of city-days in our data have an AQI above 100'),
          (f'{winter:.0f}%', 'of city-days from November to January are Poor or worse'),
          (f'{S["single_station_share"]:.0f}%', 'of daily readings come from a single '
                                                'monitoring station'),
      ])
      + '<div class="aq-h3">What we set out to do</div>'
      + _numbered(['<b>Forecast</b> the AQI of a city for any date.',
                   '<b>Estimate</b> the AQI from an outdoor photo taken in that city.',
                   '<b>Explain</b> the number, so a person knows what to do.'])
      + '<div class="aq-small">The three figures above are from our own data. Separately, '
        "IQAir's World Air Quality Report 2024 ranked India the fifth most polluted country, "
        "with 13 of the world's 20 most polluted cities.</div>")

  photo = (f'<img class="aq-photo" src="{GRID_PHOTO}" alt="Six photos from the dataset">'
           '<div class="aq-small">Six photos from the dataset, from clean air to severe '
           'pollution.</div>' if GRID_PHOTO else '')
  data = _slide(
      'Data collection', 'Two public datasets, both downloaded from Kaggle',
      'One is a table of daily AQI readings. The other is a set of outdoor photos, each '
      'labelled with the AQI at the time it was taken.',
      '<div class="aq-cols">'
      + _panel('Daily AQI of Indian cities', _listed([
          'One row is <b>one city on one day</b>.',
          f'<b>{S["n_cities"]}</b> cities in <b>{S["n_states"]}</b> states and union territories.',
          f'{_date_long(S["date_min"])} to {_date_long(S["date_max"])}.',
          'Origin: the daily AQI bulletin of the CPCB, Government of India.']),
          big=f'{S["aqi_rows"]:,} rows')
      + _panel('Photos labelled with AQI', _listed([
          'One row is <b>one photo</b>, 224 by 224 pixels.',
          f'<b>{S["n_locations"]}</b> locations and <b>{S["n_sessions"]}</b> photo sessions.',
          'Each photo carries the AQI measured at that place and time.',
          'Air Pollution Image Dataset from India and Nepal, by Rouniyar and others.']),
          big=f'{S["photo_rows"]:,} photos')
      + '</div><div class="aq-h3">Where the daily AQI comes from</div>'
      + _flow(['Monitoring stations', 'CPCB daily bulletin', 'Kaggle dataset', 'Our notebook'],
              key=(3,))
      + '<div class="aq-cols"><div><div class="aq-h3">How the two sources are joined</div>'
      + _numbered([
          f'<b>Photo to image file:</b> by file name, one to one. All {S["photos_with_file"]:,} '
          'labelled photos matched.',
          '<b>Photo to AQI table:</b> by place and month. Each photo location is matched to a '
          "city, then we look up that city's usual AQI for the month."])
      + f'</div><div>{photo}</div></div>')

  cleaning = _slide(
      'Checks and cleaning', 'We checked the data first, then cleaned it',
      'The checks confirm that the downloaded tables match the official scale and agree with '
      'each other. The cleaning makes them ready for a model.',
      _tiles([
          (labels_ok, f'of {S["aqi_rows"]:,} category labels match the official CPCB ranges'),
          (f'{cross["corr"]:.2f}', 'correlation between the AQI on the photos and the CPCB '
                                   'value for the same city and day'),
          (f'{S["photos_with_file"]:,}', 'labelled photos, every one matched to its image file'),
          (f'{S["duplicate_rows"] + S["unreadable_rows"]}', 'repeated city-day rows or '
                                                            'unreadable values'),
      ])
      + '<div class="aq-h3">Six cleaning steps</div>'
      + _numbered([
          '<b>Convert text to dates and numbers.</b> The files store everything as text.',
          '<b>Give each city a "city, state" key.</b> Aurangabad is in two states.',
          '<b>Check for repeated rows.</b> No city has two rows for one day.',
          '<b>Link each photo to its image file</b> by the file name.',
          f'<b>Match photo locations to cities.</b> {by_kind.count("city")} matched a city and '
          f'{by_kind.count("state")} could only be matched to a state.',
          f'<b>Group photos into {S["n_sessions"]} sessions.</b> Photos taken at one place and '
          f'hour share one AQI, about {S["photos_per_session"]} photos in a typical session.'])
      + '<div class="aq-small">Why sessions matter: photos from one session are near copies of '
        'each other, so a session is never split between training and testing.</div>')

  months = _columns(S['bad_share_by_month'], MONTHS,
                    [_ramp(v / top_share) for v in S['bad_share_by_month']],
                    [f'{v:.0f}%' if v >= 1 else '&lt;1%' for v in S['bad_share_by_month']])
  scatter = ''
  if S.get('scatter'):
    scatter = ('<div><div class="aq-h3">Polluted days look less colourful in photos</div>'
               + _scatter_svg(S['scatter'])
               + f'<div class="aq-small">One dot is one photo session. The link is real but '
                 f'weak (correlation {S["scatter"]["corr"]:.2f}), so one measure is not '
                 'enough.</div></div>')
  analysis = _slide(
      'Data analysis', 'The season and the city explain most of the pattern',
      f'About {winter:.0f}% of city-days are Poor or worse from November to January, and '
      f'under {max(round(monsoon + 0.5), 1)}% from July to September. This told us which features to build.',
      '<div class="aq-h3">Share of city-days that are Poor or worse, by month</div>' + months
      + '<div class="aq-cols"><div><div class="aq-h3">How often each category occurs</div>'
      + _bars([(name, mix[name], BAND[name][2]) for name in mix], digits=1, unit='%')
      + '</div><div><div class="aq-h3">Cities with the highest average AQI</div>'
      + _bars([(html.escape(city), value, band_of(value)[2]) for city, value in S['top_cities']])
      + f'</div>{scatter}<div><div class="aq-h3">What stands out</div>'
      + _listed([
          f'<b>{S["share_above_100"]:.1f}%</b> of city-days have an AQI above 100.',
          f'<b>PM10 or PM2.5</b> is a main pollutant on {S["pm_share"]:.0f}% of city-days.',
          f'<b>{html.escape(S["cleanest_city"][0])}</b> has the cleanest air, with an average '
          f'AQI of {S["cleanest_city"][1]:.0f}.'])
      + '</div></div>')

  # Step 9's results with the pretrained network, when the website itself runs without it.
  FULL = S.get('photo_scores_full') if not N_EMB else None
  cnn = []
  if N_EMB or FULL:
    cnn = [f'<b>Deep features{"" if N_EMB else ", tried in the notebook"}:</b> 1,280 values from '
           'EfficientNetB0, a network already trained on over a million images, reduced to 32.']
  features = _slide(
      'Feature engineering', 'Turning a date and a photo into numbers',
      'A model cannot read a date or a photo directly. Each one is turned into numbers that '
      'carry useful information.',
      '<div class="aq-cols">'
      + _panel('From the city and date', _listed([
          '<b>Time of year:</b> two wave values, so December sits next to January.',
          '<b>Calendar:</b> month, day of the week and year.',
          '<b>City and month level:</b> the usual AQI of that city in that month.',
          '<b>City level:</b> the usual AQI of that city overall.',
          '<b>State and month level:</b> a fallback for cities with little data.']))
      + _panel('From the city and photo', _listed([
          '<b>Haze measures:</b> 14 numbers for brightness, contrast, colour and sharpness.',
          '<b>Sky region:</b> the same measures on the top third of the photo.'] + cnn + [
          '<b>City and month level:</b> the usual AQI of that city in that month.']))
      + '</div><div class="aq-small">The averages are worked out from the training rows only, '
        'so the test stays fair.</div>')

  date_part = (
      '<div class="aq-h3">Model 1: AQI from a city and a date</div>'
      + _flow([('Train', f'{_month_year(S["train_start"])} to {_month_year(S["train_end"])}, '
                         f'{S["train_rows"]:,} rows'),
               ('Test, never seen in training', f'{_month_year(S["test_start"])} to '
                f'{_month_year(S["test_end"])}, {S["test_rows"]:,} rows')], key=(1,))
      + '<div class="aq-cols"><div><div class="aq-small">Average error in AQI points on the '
        'test year (lower is better)</div>'
      + _bars([('City average', date['city_avg']['MAE'], grey),
               ('City-by-month average', date['city_month']['MAE'], grey),
               ('Our date model', date['model']['MAE'], green)], digits=1)
      + '</div><div>'
      + _listed([
          f'<b>{date["model"]["status_acc"] * 100:.0f}%</b> of predictions land in the exact '
          'category.',
          f'<b>{date["model"]["within_1_band"] * 100:.0f}%</b> land in the right category or '
          'the one next to it.',
          'The model is gradient boosting: 400 small decision trees, each correcting the last.'])
      + '</div></div><div class="aq-small">It only narrowly beats the city-by-month average, '
        "because a date tells the model the season and not that day's weather.</div>")
  photo_part = ('<div class="aq-h3">Model 2: AQI from a city and a photo</div>'
                '<div class="aq-small">The test results for this model were not included in '
                'this export.</div>')
  if S.get('photo_scores'):
    by = {(r['test'], r['model']): r['MAE'] for r in S['photo_scores']}
    tests = [('New session in a known city', 'new session, known city'),
             ('City never photographed', 'city never seen in photos')]
    kinds = [('City level only', 'baseline: city prior only', grey),
             ('Photo only', 'photo only', '#8FA398'),
             ('Photo and city level', 'photo + city prior', green)]
    top = max(by.values())
    charts = ''.join(
        f'<div><div class="aq-small"><b>{title}</b></div>'
        + _bars([(label, by[(key, model)], colour) for label, model, colour in kinds], top=top)
        + '</div>' for title, key in tests)
    known = by[('new session, known city', 'photo + city prior')]
    new = by[('city never seen in photos', 'photo + city prior')]
    base = by[('new session, known city', 'baseline: city prior only')]
    network = 'Pretrained network and haze measures' if N_EMB else 'Haze measures'
    photo_part = (
        '<div class="aq-h3">Model 2: AQI from a city and a photo</div>'
        + _flow(['Photo', network, 'Gradient boosting', 'AQI and category'], key=(3,))
        + '<div class="aq-small">Average error in AQI points (lower is better). Whole photo '
          'sessions, or whole cities, are held out for testing.</div>'
        + f'<div class="aq-cols">{charts}</div>'
        + f'<div class="aq-small">In a city we have photos from, adding the photo brings the '
          f'error from {base:.0f} down to {known:.0f}. In a city we have no photos from, it '
          f'goes up to {new:.0f}. The photos come from only {S["n_locations"]} places.</div>')
    full = {(r['test'], r['model']): r['MAE'] for r in FULL or []}
    full_known = full.get(('new session, known city', 'photo + city prior'))
    full_new = full.get(('city never seen in photos', 'photo + city prior'))
    if full_known is not None and full_new is not None:
      pairs = ''.join(
          f'<div><div class="aq-small"><b>{title}</b></div>'
          + _bars([('Haze measures only', light, green), ('With the network', deep, '#8FA398')],
                  top=max(known, new, full_known, full_new))
          + '</div>' for title, light, deep in [('New session in a known city', known, full_known),
                                                ('City never photographed', new, full_new)])
      photo_part += (
          '<div class="aq-h3">We also tried a deep learning network</div>'
          + _flow(['Photo', 'EfficientNetB0 and haze measures', 'Gradient boosting',
                   'AQI and category'])
          + '<div class="aq-small">In the notebook we added 1,280 features from EfficientNetB0, '
            'a network already trained on over a million images. Same tests, average error in '
            'AQI points.</div>'
          + f'<div class="aq-cols">{pairs}</div>'
          + f'<div class="aq-small">With the network the error is {full_known:.0f} against '
            f'{known:.0f} in a known city, and {full_new:.0f} against {new:.0f} in a new one. '
            'This website runs the model without the network, which is light enough for a '
            'free server.</div>')
  models = _slide(
      'Machine learning', 'Two models, each tested on data it never saw',
      'For both models we also measured a simple method with no machine learning, to see '
      'whether the model really adds anything.', date_part + photo_part)

  app = _slide(
      'The app', 'From a prediction to advice a person can use',
      'The number alone does not tell a person what to do. So the app passes the result to an '
      'AI model and asks for a plain explanation.',
      _flow(['City', 'Date or photo', 'Model', 'AQI and category', 'AI adviser'], key=(4,))
      + '<div class="aq-cols">'
      + _panel('What the app does', _listed([
          '<b>City search:</b> finds the closest city, so "Bangalore" finds Bengaluru.',
          '<b>Recorded or estimated:</b> shows the recorded AQI when the day is in our data, '
          'and the model estimate otherwise.',
          "<b>Grounded advice:</b> the city's main pollutants from our data go into the "
          'question for the AI model.',
          '<b>Follow-up questions:</b> purifier, mask, vulnerable people, exercise, and how to '
          'reduce pollution.',
          '<b>Always an answer:</b> standard CPCB guidance is shown when the AI model is busy.']))
      + _panel('How it is built', _listed([
          '<b>Notebook:</b> Python, pandas and scikit-learn in Google Colab.',
          '<b>Photo features:</b> Pillow and SciPy' + (
              ', with TensorFlow.' if N_EMB else ', plus TensorFlow in the notebook.' if FULL
              else '.'),
          '<b>Website:</b> Gradio, hosted on Render.',
          '<b>Advice:</b> the Gemini API, with Groq as a backup.']))
      + '</div>')

  limits = _slide(
      'Limits and next steps', 'What it cannot do yet, and what comes next',
      'We report the weak results as plainly as the good ones.',
      '<div class="aq-cols">'
      + _panel('Limits', _listed([
          '<b>No weather:</b> the date model predicts what is usual for the season, so it '
          'misses unusual days.',
          '<b>Winter is hardest:</b> the error is largest from November to January, when '
          'pollution is worst.',
          f'<b>Few places:</b> the photos come from {S["n_locations"]} locations and a few '
          'months.',
          '<b>New cities:</b> the photo estimate is not reliable where we have no training '
          'photos.']))
      + _panel('Next steps', _listed([
          '<b>Recent readings:</b> add the AQI of the last few days as an input.',
          '<b>Weather:</b> add wind, rain and temperature.',
          '<b>More photos:</b> collect photos from more cities and seasons.',
          '<b>Fixed cameras:</b> compare photos of one place over time.']))
      + '</div>')

  return [('1 Problem', problem), ('2 Data', data), ('3 Cleaning', cleaning),
          ('4 Analysis', analysis), ('5 Features', features), ('6 Models', models),
          ('7 App', app), ('8 Limits', limits)]


SLIDES = build_slides()


# ---------------------------------------------------------------- page
EMBED = build_embedder() if N_EMB else None  # the pretrained network, when the model needs it


def photo_tab(city, image, date_text):
  if N_EMB and EMBED is None:
    return message_card('Photo prediction is not available right now.'), None, ''
  try:
    return by_photo(city, image, date_text)
  except Exception as e:
    print(f'photo prediction failed: {type(e).__name__}: {e}')
    return message_card('Sorry, this photo could not be read. Please try another one.'), None, ''


START_CITY = 'Delhi'
_start = [key for key, _ in city_options(START_CITY)]
TODAY = str(pd.Timestamp.today().date())

# Older Gradio takes the theme, CSS and script in gr.Blocks(); newer Gradio takes them in launch().
STYLE = {'theme': make_theme(), 'css': CSS, 'js': FORCE_LIGHT_JS, 'footer_links': ['gradio']}
_blocks_params = inspect.signature(gr.Blocks.__init__).parameters
_launch_params = inspect.signature(gr.Blocks.launch).parameters
BLOCKS_STYLE = {k: v for k, v in STYLE.items() if k in _blocks_params}
LAUNCH_STYLE = {k: v for k, v in STYLE.items() if k not in BLOCKS_STYLE and k in _launch_params}


def date_box(label, value=None):
  """A calendar picker where this Gradio has one, otherwise a plain text box."""
  if hasattr(gr, 'DateTime'):
    try:
      return gr.DateTime(label=label, value=value, include_time=False, type='string')
    except Exception:
      pass
  return gr.Textbox(label=label + ' (YYYY-MM-DD)', value=value)


with gr.Blocks(title='Seeing the Air', **BLOCKS_STYLE) as demo:
  gr.HTML(HERO)
  with gr.Tabs():
    with gr.Tab('Home'):
      last_result = gr.State(None)
      gr.HTML(section_title(1, 'Choose a city', 'Type a name and pick the match from our data.'))
      with gr.Row():
        city_text = gr.Textbox(label='City', value=START_CITY, elem_id='city-box', min_width=260,
                               placeholder='Type a city, for example Bangalore')
        city_pick = gr.Dropdown(label='Matching cities in our data', choices=_start,
                                value=_start[0] if _start else None, interactive=True,
                                min_width=260)
      gr.HTML(section_title(2, 'Predict the AQI', 'Use a date, or upload an outdoor photo.'))
      with gr.Tabs():
        with gr.Tab('From a date'):
          date_text = date_box('Date', TODAY)
          date_button = gr.Button('Predict AQI for this date', variant='primary',
                                  elem_id='date-button')
        with gr.Tab('From a photo'):
          photo = gr.Image(label='Outdoor photo', type='pil', height=300)
          photo_date = date_box('Date of the photo (empty means today)')
          photo_button = gr.Button('Predict AQI from this photo', variant='primary',
                                   elem_id='photo-button')
      card = gr.HTML(EMPTY_CARD)
      gr.HTML(section_title(3, 'What this means and what to do',
                            'An AI model explains the result, using the pollutants in our data.'))
      advice = gr.Markdown('*The explanation appears here after a prediction.*', elem_id='advice')
      gr.HTML(section_title(4, 'Ask for more detail'))
      question = gr.Radio(choices=list(QUESTIONS), label='Choose a question')
      ask_button = gr.Button('Ask', elem_id='ask-button')
      answer = gr.Markdown('*Get a prediction, choose a question and press Ask.*', elem_id='answer')
    with gr.Tab('Presentation'):
      with gr.Tabs():
        for _name, _html in SLIDES:
          with gr.Tab(_name):
            gr.HTML(_html)
  gr.HTML(FOOTER)

  city_text.change(find_cities, city_text, city_pick)
  date_button.click(by_date, [city_pick, date_text], [card, last_result, advice]).then(
      advise, last_result, advice)
  photo_button.click(photo_tab, [city_pick, photo, photo_date], [card, last_result, advice]).then(
      advise, last_result, advice)
  ask_button.click(follow_up, [last_result, question], answer)

if __name__ == '__main__':
  # A web host such as Render gives the port to listen on in PORT, and the app must then
  # accept visitors from outside the machine. On a laptop PORT is not set.
  _port = os.environ.get('PORT')
  _host = {'server_name': '0.0.0.0', 'server_port': int(_port)} if _port else {}
  demo.launch(**LAUNCH_STYLE, **_host)
