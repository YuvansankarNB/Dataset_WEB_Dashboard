import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import json
import os
import sys
import warnings

warnings.filterwarnings('ignore')

# Load dataset
base_dir = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(base_dir, '../dataset/data.csv'))

# Prepare data
df_filtered = df[['Sales', 'Profit']].dropna()
X = df_filtered[['Sales']]
y = df_filtered['Profit']

# Train model
model = LinearRegression()
model.fit(X, y)

# Regression line
x_min, x_max = int(X.min().iloc[0]), int(X.max().iloc[0])
x_line = np.linspace(x_min, x_max, 5)
y_line = model.predict(x_line.reshape(-1, 1))

# Scatter sample
sample = df_filtered.sample(min(50, len(df_filtered)))
scatter = [{'x': float(r['Sales']), 'y': float(r['Profit'])} for _, r in sample.iterrows()]
line = [{'x': float(x), 'y': float(y)} for x, y in zip(x_line, y_line)]

# ---- FUTURE FORECAST SUPPORT ----
months_ahead = 0
if len(sys.argv) > 1:
    try:
        months_ahead = int(sys.argv[1])
    except:
        months_ahead = 0

future = []

if months_ahead > 0:
    last_sales = X.max().iloc[0]

    # simple growth assumption
    growth = (X.max().iloc[0] - X.min().iloc[0]) / len(X)

    future_sales = [last_sales + (i+1)*growth for i in range(months_ahead)]
    future_profit = model.predict(np.array(future_sales).reshape(-1,1))

    future = [{'x': float(x), 'y': float(y)} for x, y in zip(future_sales, future_profit)]

# Output JSON
print(json.dumps({
    'scatter': scatter,
    'line': line,
    'coef': float(model.coef_[0]),
    'future': future
}))