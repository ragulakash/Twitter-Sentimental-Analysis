<h1 align="center">Twitter Sentiment Analysis</h1>

Modern Tkinter app for classifying tweet sentiment with multiple classical ML models.

## Overview
- Multi-model predictions: Multinomial Naive Bayes, Multinomial Logistic Regression, Binary Logistic Regression, Linear Classifier, Linear SVC, Decision Tree, Random Forest, Extra Trees
- Clean ttk-based UI with tabs for Results and Statistics
- Works with both original and curated dataset formats

## Folder Structure
```
Twitter-Sentimental-Analysis/
  enhanced_ui.py                # Main Tkinter application
  PreProcess.py                 # Text preprocessing
  BinaryLogisticRegression.py   # Model helpers
  DecisionTreeClassifier.py
  ExtraTreeClassifier.py
  LinearClassifier.py
  LinearSupportVectorClassifier.py
  MultinomialLogisitcRegression.py
  MultinomialNaiveBayes.py
  RandomForestClassifier.py
  make_pdf.py                   # Generate Project_Overview.pdf
  Train.csv                     # Original dataset
  twitter_training.csv          # Curated dataset
  twitter_validation.csv        # Curated dataset
  PROJECT_OVERVIEW.md           # Detailed documentation
  README.md
  LICENSE
```

## Workflow
1. Dataset selection in the UI (Original/Training/Validation)
2. Load CSV with pandas
3. Preprocess text via `PreProcess.pre_processing()`
4. Train/test split with scikit-learn
5. Fit `CountVectorizer` on train; transform train/test and input tweets
6. Run predictions across all models and render per-tweet outputs
7. Display dataset statistics (label counts, proportions)

## Setup
- Python 3.x
- Install dependencies:
```
pip install pandas
pip install scikit-learn
```

## Run
Windows cmd:
```
cd /d C:\Users\ragul\OneDrive\Desktop\TwitterAnalysis\Twitter-Sentimental-Analysis
python enhanced_ui.py
```

## Datasets
- Original `Train.csv`: columns include `sentence` and binary `label` (0/1)
- Curated `twitter_training.csv` / `twitter_validation.csv`: sentiment label is second-last column; text is last column

## Models
Each model helper exposes a callable used by the UI to train on the vectorized data and predict sentiment for new inputs. Models are from scikit-learn APIs and operate on `CountVectorizer` features.

## Extend
- Swap `CountVectorizer` with TF-IDF
- Add metrics and charts in a separate tab
- Export predictions to CSV/JSON
- Integrate live Twitter API (requires credentials and rate limit handling)

---

## Interview Cheat Sheet
- Problem: classify tweet sentiment with a desktop UI for model comparison
- Why classical ML: fast, interpretable, low resource, easy to iterate
- Features: bag-of-words via `CountVectorizer` (swappable to TF-IDF, n-grams)
- Models: NB, Logistic (multi/binary), Linear SVC, Trees, RF, ExtraTrees
- Workflow: load → preprocess → split → vectorize → train/predict → display
- Trade-offs: ignores order/context; upgrade path to transformers
- Data: original (binary) and curated (3-class) formats supported
- Next steps: metrics dashboard, TF-IDF, API integration, transformer encoder
