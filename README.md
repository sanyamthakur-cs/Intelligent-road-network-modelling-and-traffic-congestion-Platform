# Traffic Congestion Analysis Dashboard

Interactive dashboard for traffic congestion analysis and ML-based congestion estimation.

## What it does
- Road network from OpenStreetMap (OSMnx / NetworkX)
- Simulated vehicle demand (peak/off-peak, vehicle-class mix, day-of-week effects)
- Congestion statistics, Random Forest model, Streamlit + Plotly dashboard
- Plain-language insights generated with the Groq API (Llama 3.3 70B)

## Data note
The road network is real (OpenStreetMap). Traffic demand is **simulated**, not measured,
so results are a methodology prototype and not validated against real traffic data.

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Pipeline
The full pipeline is in the Colab notebook in this repo.
Place analysed: Chandigarh, India
