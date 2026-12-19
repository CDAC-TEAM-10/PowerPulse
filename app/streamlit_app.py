"""PowerPulse prediction app; run: python -m streamlit run app/streamlit_app.py."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import streamlit as st
from src.final_predict import load_models,predict_one

st.set_page_config(page_title="PowerPulse",layout="centered")
st.title("PowerPulse")
st.caption("Daily building energy and peak-overload probability")
@st.cache_resource
def get_models():return load_models()
try:models=get_models()
except FileNotFoundError:
    st.warning("Train the production pair first: python -m scripts.run_final_evaluation")
    st.stop()
with st.form("building"):
    st.subheader("Building")
    a,b=st.columns(2)
    with a:
        building_type=st.selectbox("Building type",["Residential","Office","Mall","Hospital","Warehouse","Hotel"])
        floor_area_m2=st.number_input("Floor area (m²)",min_value=1,value=6000,step=100)
        floors=st.number_input("Floors",min_value=1,value=5,step=1)
        year_built=st.number_input("Year built",min_value=1900,max_value=2026,value=2000)
        occupancy_pct=st.slider("Occupancy (%)",0,100,70)
        city=st.selectbox("City",["Mumbai","Delhi","Bengaluru","Ahmedabad","Chennai","Kolkata"])
        month=st.slider("Month",1,12,6)
        day_type=st.selectbox("Day type",["Weekday","Saturday","Sunday"])
    with b:
        avg_temp_c=st.number_input("Temperature (°C)",min_value=-10.,max_value=60.,value=28.)
        humidity_pct=st.slider("Humidity (%)",0,100,65)
        solar_panels=int(st.checkbox("Solar panels"))
        hvac_type=st.selectbox("HVAC",["Split","Central","VRF","No HVAC"])
        insulation=st.selectbox("Insulation",["Average","Good","Poor"])
        led_lighting_pct=st.slider("LED lighting (%)",0,100,60)
        ev_chargers=st.number_input("EV chargers",min_value=0,value=1,step=1)
    submitted=st.form_submit_button("Predict")
if submitted:
    keys=["building_type","floor_area_m2","floors","year_built","occupancy_pct","city","month","day_type","avg_temp_c","humidity_pct","solar_panels","hvac_type","insulation","led_lighting_pct","ev_chargers"]
    values={k:globals()[k] for k in keys}
    try:
        p=predict_one(values,models)
        a,b=st.columns(2);a.metric("Daily energy",f"{p['energy_mwh']:.3f} MWh");b.metric("Overload probability",f"{p['peak_overload']:.1%}")
        (st.warning if p["warning"] else st.info)("Peak-overload warning" if p["warning"] else "Below warning threshold")
    except ValueError as exc:st.error(str(exc))
st.caption("Forecast only, not a control system. Unseen conditions and extreme building sizes may reduce reliability.")
