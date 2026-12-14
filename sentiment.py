"""Classify movie reviews as positive or negative (TF-IDF + Logistic Regression)."""
import io, sys, urllib.request, zipfile
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).parent
ZIP = HERE / "movie_reviews.zip"
URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/movie_reviews.zip"
if not ZIP.exists():
    urllib.request.urlretrieve(URL, ZIP)

texts, labels = [], []
with zipfile.ZipFile(ZIP) as z:
    for name in z.namelist():
        if name.endswith(".txt") and ("/pos/" in name or "/neg/" in name):
            texts.append(z.read(name).decode("latin-1"))
            labels.append("positive" if "/pos/" in name else "negative")

x_train, x_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels)
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                      LogisticRegression(C=10, max_iter=1000))
model.fit(x_train, y_train)
pred = model.predict(x_test)
print(f"Accuracy: {accuracy_score(y_test, pred):.4f}")
print(classification_report(y_test, pred))
print(confusion_matrix(y_test, pred))

if len(sys.argv) > 1:
    review = " ".join(sys.argv[1:])
    prob = model.predict_proba([review])[0]
    print(f"\n{review!r} -> {model.classes_[prob.argmax()]} (confidence {prob.max():.0%})")
