# Machine Learning Projects: Month 2

## 1. Sentiment Analysis
Classifies movie reviews as positive or negative using TF-IDF and Logistic Regression.
Data: NLTK movie_reviews (2,000 reviews). Test accuracy: **87%**.
Short sentences can get low-confidence results, since it learned from long reviews.

    python sentiment-analysis/sentiment.py "Boring plot and terrible acting"

## 2. Movie Recommendation System
Item-based collaborative filtering with cosine similarity on MovieLens (about 100,000 ratings, GroupLens).
Only movies with 50 or more ratings are used.

    python movie-recommender/recommend.py Matrix

## Setup
    pip install -r requirements.txt
