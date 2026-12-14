"""Item-based collaborative filtering on MovieLens ratings."""
import sys
from pathlib import Path
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

HERE = Path(__file__).parent
movies = pd.read_csv(HERE / "movies.csv")
ratings = pd.read_csv(HERE / "ratings.csv")

# movies x users table; ignore movies with fewer than 50 ratings
counts = ratings.movieId.value_counts()
popular = ratings[ratings.movieId.isin(counts[counts >= 50].index)]
table = popular.pivot_table(index="movieId", columns="userId", values="rating").fillna(0)
similarity = pd.DataFrame(cosine_similarity(table), index=table.index, columns=table.index)
titles = movies.set_index("movieId").title


def recommend(query, n=5):
    found = titles[titles.index.isin(table.index) &
                   titles.str.contains(query, case=False, regex=False)]
    if found.empty:
        print("Movie not found (or it has fewer than 50 ratings).")
        return
    movie_id = counts[found.index].idxmax()
    print(f"Because you liked {titles[movie_id]}:")
    top = similarity[movie_id].drop(movie_id).nlargest(n)
    for i, (other, score) in enumerate(top.items(), 1):
        print(f"  {i}. {titles[other]}  (similarity {score:.2f})")


recommend(" ".join(sys.argv[1:]) or "Toy Story")
