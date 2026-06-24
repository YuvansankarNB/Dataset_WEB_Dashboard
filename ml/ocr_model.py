import pandas as pd
import sys, json, os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import warnings

warnings.filterwarnings('ignore')

# Load dataset
base_dir = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(base_dir, '../dataset/IMDB Dataset.csv'))

# Convert labels
df['sentiment_label'] = df['sentiment'].map({'positive':1, 'negative':0})

# Train model
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
X = tfidf.fit_transform(df['review'])
y = df['sentiment_label']

model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# Get input text from Node.js
input_text = ""
if len(sys.argv) > 1:
    input_text = sys.argv[1]

# Prediction
if input_text.strip() == "":
    result = "No input provided"
else:
    vec = tfidf.transform([input_text])
    pred = model.predict(vec)[0]

    if pred == 1:
        result = "Positive 😊"
    else:
        result = "Negative 😡"

# Output JSON
print(json.dumps({
    "review": input_text,
    "sentiment": result
}))