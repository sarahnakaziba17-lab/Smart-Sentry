# Maintenance Smart-Sentry

NLP failure classification and top-3 corrective-action retrieval from root cause analysis records (CAI 7202 capstone).

- `app.py`: Streamlit dashboard (trains its models on start-up from the CSV)
- `tracker_public.csv`: the tracker data used by the app (only the columns it needs)
- `requirements.txt`: dependencies

Run locally: `pip install -r requirements.txt` then `streamlit run app.py`
