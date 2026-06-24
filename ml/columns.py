
import pandas as pd, json, os
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df=pd.read_csv(os.path.join(base_dir, 'dataset', 'data.csv'))

categorical = [col for col in df.columns if df[col].dtype in ['object', 'category', 'bool']]
numerical = [col for col in df.columns if df[col].dtype in ['int64', 'float64', 'int32', 'float32']]

print(json.dumps({"categorical": categorical, "numerical": numerical}))
