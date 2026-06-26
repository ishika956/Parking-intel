"""
Generates synthetic data matching the real parking violation schema,
purely so we can build and test the full pipeline before running on
the real 298k-row dataset in Colab.
"""
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

np.random.seed(42)
random.seed(42)

N = 20000

# Simulate ~30 junctions clustered around Bengaluru coordinates
junctions = [
    ("Madiwala", 12.9255, 77.6186),
    ("Koramangala", 12.9352, 77.6245),
    ("Bellandur", 12.9255, 77.6700),
    ("Indiranagar", 12.9719, 77.6412),
    ("Jayanagar", 12.9250, 77.5938),
    ("HSR Layout", 12.9116, 77.6389),
    ("Whitefield", 12.9698, 77.7500),
    ("MG Road", 12.9756, 77.6066),
    ("Electronic City", 12.8452, 77.6602),
    ("Marathahalli", 12.9569, 77.7011),
]

violation_options = [
    '["WRONG PARKING"]',
    '["NO PARKING"]',
    '["PARKING IN A MAIN ROAD","WRONG PARKING"]',
    '["PARKING IN A MAIN ROAD","NO PARKING"]',
    '["WRONG PARKING","DEFECTIVE NUMBER PLATE"]',
    '["PARKING ON FOOTPATH","WRONG PARKING"]',
    '["NO PARKING","DOUBLE PARKING"]',
]

vehicle_types = ["SCOOTER", "CAR", "MOTOR CYCLE", "PASSENGER AUTO", "MAXI-CAB", "LGV", "VAN"]

rows = []
start_date = datetime(2023, 11, 9)

# Give each junction a different "risk profile" to simulate real hotspots
junction_weights = np.random.dirichlet(np.ones(len(junctions)) * 0.5)

for i in range(N):
    j_idx = np.random.choice(len(junctions), p=junction_weights)
    jname, jlat, jlon = junctions[j_idx]

    # jitter around junction coords
    lat = jlat + np.random.normal(0, 0.004)
    lon = jlon + np.random.normal(0, 0.004)

    # time bias: more violations during peak hours (8-10am, 5-8pm)
    hour_weights = np.array([
        1,1,1,1,1,2,4,8,10,8,5,4,4,4,5,6,8,10,9,7,5,3,2,1
    ], dtype=float)
    hour_weights /= hour_weights.sum()
    hour = np.random.choice(24, p=hour_weights)
    minute = np.random.randint(0, 60)

    day_offset = np.random.randint(0, 150)
    dt = start_date + timedelta(days=int(day_offset), hours=int(hour), minutes=int(minute))

    rows.append({
        "id": f"FKID{i:06d}",
        "latitude": lat,
        "longitude": lon,
        "location": f"{jname} area road",
        "vehicle_number": f"FKN00GL{i:04d}",
        "vehicle_type": random.choice(vehicle_types),
        "violation_type": random.choice(violation_options),
        "offence_code": "[112,104]",
        "created_datetime": dt.strftime("%Y-%m-%d %H:%M:%S+00"),
        "device_id": f"DEV{j_idx:03d}",
        "police_station": jname,
        "junction_name": jname if np.random.rand() > 0.3 else "No Junction",
    })

df = pd.DataFrame(rows)
df.to_csv("/home/claude/parking_intel/data/synthetic_parking_data.csv", index=False)
print("Synthetic data generated:", df.shape)
print(df.head())
