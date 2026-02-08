import streamlit as st
import tensorflow as tf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

@st.cache_resource
def load_model():
    return tf.keras.models.load_model('traffic_light_model_dir.keras')
model = load_model()

st.title("predict traffic flow")
temperature = st.number_input("Enter temperature (°C):", value=20.0)
dew_point = st.number_input("Enter dew point (°C):", value=10.0)
humidity = st.number_input("Enter humidity (%):", value=50.0)
wind_direction = st.selectbox("Enter wind direction (Compass direction):", options=['E', 'ESE', 'N', 'NE', 'NNW', 'NW', 'S', 'SE', 'SSE', 'SSW', 'SW', 'VAR', 'W', 'WNW', 'WSW'], index=3)
wind_speed = st.number_input("Enter wind speed (mph):", value=10.0)
pressure = st.number_input("Enter atmospheric pressure (in):", value=29.0)

# Encode wind direction as an integer
wind_direction_encoded = {'E': 0, 'ESE': 1, 'N': 2, 'NE': 3, 'NNW': 4, 'NW': 5, 'S': 6, 'SE': 7, 'SSE': 8, 'SSW': 9, 'SW': 10, 'VAR': 11, 'W': 12, 'WNW': 13, 'WSW': 14}
wind_direction_int = wind_direction_encoded[wind_direction]

# Decode Direction int to direction
direction_decoded = {0: 'e_to_e', 1: 'e_to_n', 2: 'e_to_s', 3: 'e_to_w', 4: 'n_to_e', 5: 'n_to_s', 6: 'n_to_w', 7: 's_to_e', 8: 's_to_n', 9: 's_to_w', 10: 'w_to_e', 11: 'w_to_n', 12: 'w_to_s', 13: 'w_to_w'}
def get_direction_label(direction_int):
    return direction_decoded.get(direction_int, "Unknown")

# Prepare input data for the model
input_data = pd.DataFrame({
    'temperature': [temperature],
    'dew_point': [dew_point],
    'humidity': [humidity],
    'wind': [wind_direction_int],
    'wind_speed': [wind_speed],
    'pressure': [pressure]
})

if st.button("Predict Traffic Flow"):
    hours = [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18] 
    weekdays = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    direction_list = ['n_to_e','n_to_s','n_to_w',
                   'e_to_e', 'e_to_s','e_to_w','e_to_n',
                   's_to_w','s_to_n','s_to_e',
                   'w_to_w', 'w_to_n','w_to_e','w_to_s']
    
    #predict per day per hour
    predictions = []
    for i, weekday in enumerate(weekdays):
        input_data['Weekday'] = i
        Hour_predictions = {hour: [] for hour in hours}

        for hour in hours:
            input_data['Hour'] = hour
            prediction = model.predict(input_data, verbose=0)
            # prediction is a list of 14 arrays, one for each direction output
            for direction_idx, direction in enumerate(direction_list):
                Hour_predictions[hour].append(prediction[direction_idx][0])
        
        weekday_name = weekdays[i] + "_directions"
        predictions.append({weekday_name: Hour_predictions})
    
    # Create dataframe with all 14 directions
    for x in range(len(weekdays)):
        st.header(f"{weekdays[x]} Traffic Flow Directions")
        result_data = {hour: predictions[x][f"{weekdays[x]}_directions"][hour] for hour in hours}
        # Calculate percentage for each hour
        result_data_pct = {}
        for hour in hours:
            hour_total = sum(result_data[hour])
            result_data_pct[hour] = [np.round(pred / hour_total * 100, 2) for pred in result_data[hour]]
        result_df = pd.DataFrame(result_data_pct, index=direction_list)
        fliped_df = result_df.T
        fliped_df = fliped_df.applymap(
    lambda x: float(x) if isinstance(x, (int, float, np.number, np.ndarray)) else x)
        st.dataframe(fliped_df.style.format("{:.2f}"), use_container_width=True)
        fliped_df.index.name = 'Hour (H)'
        fliped_df.columns.name = 'Direction'
    st.button("Export to CSV")
    st.button("Export to XML")
