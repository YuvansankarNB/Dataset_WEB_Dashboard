import pandas as pd, json, os, sys
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(base_dir, 'dataset', 'data.csv'))

features = ['Quantity', 'Sales']
df_filtered = df[features].dropna()

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df_filtered['Cluster'] = kmeans.fit_predict(df_filtered)

sample = df_filtered.sample(min(100, len(df_filtered)))
data = []
for idx, row in sample.iterrows():
    data.append({'x': int(row['Quantity']), 'y': float(row['Sales']), 'cluster': int(row['Cluster'])})

print(json.dumps({'clusters': data}))
