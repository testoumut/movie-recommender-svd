# Predicting Movie Ratings with Low-Rank Matrices

![Test error of every model we built](figures/hero.png)

**Our best model (iterative SVD with k=2, selected on validation data) predicts 9,968 hidden MovieLens ratings to within 0.929 stars (RMSE), about 2.7% better than the user + movie bias baseline (0.955), and without being told any genres it picked up a "sci-fi/action vs. musicals/family" taste factor.**

## The question
Can you predict what movies someone will like just from how everyone else rated them? Using 100,000 ratings from 943 users across 1,682 movies, this project tests whether low-rank matrix approximations can find shared taste patterns and beat simple averages.

## The idea
Put the ratings in a matrix: one row per user, one column per movie. About 93.7% of it is empty. If people's tastes depend on a small number of hidden factors, the full matrix should be close to low rank. We first predict the baseline (overall average + user effect + movie effect), then let the SVD fill in the personal part with a rank-k approximation. We hid 10% of the ratings (9,968 ratings) as a test set and never used them while building or tuning any model.

## Results
1. **Low rank beats averages, but only after subtracting the baseline.** Filling missing entries with movie averages before running SVD never beat the bias baseline (0.973 validation RMSE). Subtracting the baseline first lowered validation RMSE to 0.949 at k=15, and iterative SVD at k=2 reached 0.943 on validation and 0.929 on the final hidden test set.

![Test error against k](figures/rmse_vs_k.png)

2. **What it learned.** Without any genre labels, the SVD separated dark R-rated films from mainstream blockbusters in Factor 1 and sci-fi/action from musicals/family films in Factor 3. From just 12 personal ratings, it moved sci-fi and thriller movies up by more than +0.20 stars and pushed romance/family films down by up to -0.35 stars, though over half of its top-10 picks were still the same crowd favorites the baseline recommends.

## Limitations
With only 10 to 12 ratings, a new user still gets mostly the same universally high-rated movies as everyone else, and for a brand-new user with no ratings at all (cold start) the model can only fall back to movie averages.

## How to run it
Open any notebook in `notebooks/`, click "Open in Colab", then choose `Runtime -> Run all`. Each notebook downloads the data itself. The shared functions live in `src/evaluate.py` and `src/models.py`.

## Data and references
- MovieLens 100K, GroupLens Research (https://grouplens.org/datasets/movielens/100k/). Not included in this repository, as required by its license.
- F. M. Harper and J. A. Konstan (2015), *The MovieLens Datasets: History and Context*, ACM TiiS 5(4).
- C. Eckart and G. Young (1936), *The approximation of one matrix by another of lower rank*, Psychometrika 1, 211–218.

## Use of AI tools
I used Google Gemini to help debug NumPy/Python errors, double-check the math behind SVD imputation, and review the wording of my explanations and README. I ran and checked all the code myself.

## About
Umut Yildirim, MATH 344L, University of South Carolina, Fall 2026.
