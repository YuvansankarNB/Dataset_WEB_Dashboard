import pandas as pd, json, os
from sklearn.ensemble import IsolationForest
import warnings
warnings.filterwarnings('ignore')

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(base_dir, 'dataset', 'data.csv'))

df_filtered = df[['Sales', 'Profit']].dropna()
model = IsolationForest(contamination=0.05, random_state=42)
df_filtered['Anomaly'] = model.fit_predict(df_filtered[['Sales', 'Profit']])

anomalies = df_filtered[df_filtered['Anomaly'] == -1].sample(min(20, len(df_filtered[df_filtered['Anomaly'] == -1])))
normal = df_filtered[df_filtered['Anomaly'] == 1].sample(min(50, len(df_filtered[df_filtered['Anomaly'] == 1])))

data = []
for _, r in anomalies.iterrows():
    data.append({'x': float(r['Sales']), 'y': float(r['Profit']), 'is_anomaly': True})
for _, r in normal.iterrows():
    data.append({'x': float(r['Sales']), 'y': float(r['Profit']), 'is_anomaly': False})

print(json.dumps({'data': data}))
