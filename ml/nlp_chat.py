import sys, json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

query = sys.argv[1] if len(sys.argv) > 1 else "hello"

faqs = [
    {"q": "What is the highest selling product?", "a": "Based on the dataset, specific high-tech electronics typically hold the highest sales volume if you aggregate Category and Sales."},
    {"q": "How do you detect anomalies?", "a": "We use an Isolation Forest algorithm that isolates rare transactions branching off the normal distribution tree. It detects mathematically improbable behavior."},
    {"q": "Can you forecast future profits?", "a": "Yes! Our Supervised Linear Regression model calculates the correlation coefficient between historical Sales and Profit to plot a predictive timeline."},
    {"q": "What is K-Means clustering?", "a": "K-Means is an unsupervised clustering algorithm. We use it to group transactions into high-density groups automatically based on Quantity vs Sales mapping."},
    {"q": "Who built this AI Suite?", "a": "This is a custom-coded 7-page Web App utilizing a Node backend and 5 distinct Python Machine Learning models (NLP, Regression, Isolation Forest, K-Means, and OCR)."}
]

questions = [item["q"] for item in faqs]
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(questions + [query])
similarities = cosine_similarity(X[-1], X[:-1]).flatten()
best_match_idx = similarities.argmax()

if similarities[best_match_idx] > 0.1:
    answer = faqs[best_match_idx]["a"]
else:
    answer = "I am a local Mathematical TF-IDF NLP model. My domain is currently restricted to questions about our E-Commerce Dataset and ML Models. Ask me about Anomaly Detection, K-Means Clustering, Forecasting, or the Dashboard architecture!"

print(json.dumps({"response": answer, "confidence": float(similarities[best_match_idx])}))
