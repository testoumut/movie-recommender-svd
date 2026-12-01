# Predicting Movie Ratings with Low-Rank Matrices

![Test error of every model we built](figures/hero.png)

**Our best model (`iterative SVD`, $k=2$) predicts 9,968 hidden MovieLens ratings to within 0.929 stars (RMSE)—2.7% better than the combined user-and-movie bias baseline (0.955)—and without being told any genres it discovered a "sci-fi/action vs. musicals/family" taste factor.**

## The question
Can you predict what someone will like from what everyone else likes? Using 100,000 movie ratings from 943 users across 1,682 films, we test whether low-rank linear algebra can uncover shared taste patterns and beat simple average-based predictors.

## The idea
Put the ratings in a matrix: one row per user, one column per movie. 93.7% of it is empty. If tastes depend on a few hidden factors, the full matrix should be close to low rank. We predict the baseline (average + user effect + movie effect), then let the SVD fill in the personal part with its best rank-$k$ approximation. We hid 10% of the ratings (9,968 ratings) as a test set and never used them to build any model.

## Results
1. **Low rank beats averages, but only with the baseline subtracted.** Filling missing entries with movie averages before taking the SVD never beats the bias baseline (`0.9731` validation RMSE), whereas applying SVD to baseline residuals lowers validation RMSE to `0.9492` ($k=15$) and iterative rank-2 SVD reaches `0.9286` on the final hidden test set.

![Test error against k](figures/rmse_vs_k.png)

2. **What it learned.** Without being told any genres, the SVD discovered a "dark R-rated vs. mainstream blockbuster" factor (Factor 1) and a "sci-fi/action vs. musicals/family" factor (Factor 3); from just 12 personal ratings, it boosted sci-fi and thriller titles by over +0.20 stars and pushed romance/family films down by up to -0.35 stars, though over half of its top-10 picks remained universal crowd favorites.

## Limitations
With only 10–12 ratings, a new user still receives mostly the same universally high-rated crowd favorites as everyone else, and for a brand-new user with zero ratings (cold start) the model can only fall back to movie averages.

## How to run it
Open any notebook in `notebooks/`, click "Open in Colab", then `Runtime -> Run all`. Each notebook downloads the data itself. Our functions are in `src/evaluate.py` and `src/models.py`.

## Data and references
- MovieLens 100K, GroupLens Research (https://grouplens.org/datasets/movielens/100k/). Not included here, as required by its license.
- F. M. Harper and J. A. Konstan (2015), *The MovieLens Datasets: History and Context*, ACM TiiS 5(4).
- C. Eckart and G. Young (1936), *The approximation of one matrix by another of lower rank*, Psychometrika 1, 211–218.


## About
Umut Yildirim, MATH 344L, University of South Carolina
