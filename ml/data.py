
import pandas as pd, sys, json, os
x_col = sys.argv[1]
y_col = sys.argv[2]
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(base_dir, 'dataset', 'data.csv'))

grouped = df.groupby(x_col)[y_col].sum().reset_index()
grouped = grouped.sort_values(by=y_col, ascending=False).head(20)

print(json.dumps({
    'labels': grouped[x_col].astype(str).tolist(),
    'values': grouped[y_col].tolist()
}))
