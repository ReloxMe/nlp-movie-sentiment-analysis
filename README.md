# Movie Review Sentiment Analysis with NLP

## Project Overview
This project was developed for the **Film Junky Union**, a community for classic movie reviews. The objective was to train a Machine Learning model to automatically detect negative reviews using a dataset of movie ratings from IMDB.

The goal was to build a classifier that reaches an **F1-score of at least 0.85**, effectively distinguishing between positive and negative sentiments.

## 📊 Dataset Access
Due to the dataset size, the raw data is hosted externally. You can download the required CSV file here:
* [**Download Movie Reviews Dataset (IMDB)**](https://drive.google.com/drive/folders/1Ko8T_-tyfXX0chAF1crSzu0j9oD4419c?usp=drive_link)

*Note: For the notebook to run correctly, ensure the file is placed in a folder named `data/` at the root of the project.*

## Key Features & Workflow
* **Data Cleaning:** Removing HTML tags, punctuation, and converting text to lowercase.
* **Text Preprocessing:** Tokenization and Lemmatization using `spaCy` to reduce words to their base forms.
* **Exploratory Data Analysis (EDA):** Analyzing class balance and review distribution over time.
* **Vectorization:** Transforming text into numerical features using **TF-IDF** (Term Frequency-Inverse Document Frequency).
* **Model Benchmarking:** Comparing Logistic Regression, Random Forest, and LightGBM models.

## Technical Stack
* **Python:** Pandas, NumPy.
* **NLP Libraries:** `spaCy`, `NLTK`.
* **Machine Learning:** `scikit-learn`, `LightGBM`.
* **Visualizations:** `Matplotlib`, `Seaborn`.

## Results
The final implementation uses a Logistic Regression model with TF-IDF vectorization, achieving an **F1-score of 0.88** on the test set, comfortably surpassing the project's target threshold.
