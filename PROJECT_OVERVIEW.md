## Twitter Sentiment Analysis – Project Overview

### Purpose
This project analyzes the sentiment of short texts (tweets) using multiple classical machine learning models in Python. It provides a clean Tkinter-based UI to preview model outputs for sampled inputs and view simple dataset statistics.

### Key Features
- Multi-model inference: Multinomial Naive Bayes, Multinomial Logistic Regression, Binary Logistic Regression, Linear Classifier, Linear SVC, Decision Tree, Random Forest, Extra Trees
- Fast text preprocessing pipeline
- Compact, professional Tkinter UI with tabs for results and statistics
- Works with multiple dataset formats: original `Train.csv` and curated `twitter_training.csv` / `twitter_validation.csv`

### Tech Stack
- Language: Python 3
- UI: Tkinter + ttk
- ML: scikit-learn (feature extraction, model APIs)
- Data: pandas CSV

---

## Repository Structure

```
Twitter-Sentimental-Analysis/
  enhanced_ui.py                # Main Tkinter application
  PreProcess.py                 # Text cleaning / normalization pipeline

  # Models (imported and used by the UI)
  MultinomialNaiveBayes.py
  MultinomialLogisitcRegression.py
  BinaryLogisticRegression.py
  LinearClassifier.py
  LinearSupportVectorClassifier.py
  DecisionTreeClassifier.py
  RandomForestClassifier.py
  ExtraTreeClassifier.py

  # Datasets
  Train.csv
  twitter_training.csv
  twitter_validation.csv

  # Docs / Assets
  PROJECT_OVERVIEW.md
  README.md
  Twitterlogo.png
  LICENSE
```

---

## Data Flow and Processing
1. Load dataset (Original or Training/Validation variants)
2. Preprocess text via `PreProcess.pre_processing()`
   - Typical steps include lowercasing, URL/user/tag cleanup, punctuation/whitespace normalization, optional stemming/stopword removal
3. Split data into train/test sets
4. Fit a `CountVectorizer` on training data; transform train/test and the input tweets
5. Run predictions across all selected models and aggregate outputs
6. Display per-tweet results and dataset-level statistics in the UI

---

## Main Components

### UI (`enhanced_ui.py`)
Implements a modern ttk-themed interface:
- Header: title + subtitle
- Control Panel: dataset selection, number of tweets, analysis type, and action buttons
- Results: scrollable text view of per-tweet model outputs
- Statistics: dataset distribution summaries

### Preprocessing (`PreProcess.py`)
Encapsulates text cleaning for consistent downstream vectorization and modeling.

### Models
Each file exposes a function used by the UI to fit/score on the vectorized data and predict the sentiment of new inputs.

---

## How to Run
1. Install Python 3 and required packages
2. Run the UI:
   - Windows CMD:
     - `cd /d C:\Users\ragul\OneDrive\Desktop\TwitterAnalysis\Twitter-Sentimental-Analysis`
     - `python enhanced_ui.py`

If scikit-learn or pandas are missing, install them with pip (see Dependencies).

---

## Dependencies
- pandas
- scikit-learn

Install individually:
```
pip install pandas
pip install scikit-learn
```

---

## Datasets
- `Train.csv` (original): columns include `sentence` and `label` (0/1)
- `twitter_training.csv` / `twitter_validation.csv`: last column is text; second-last column is sentiment label (e.g., Positive/Negative/Neutral)

---

## Extending the Project
- Replace `CountVectorizer` with TF-IDF or subword features
- Add model performance metrics and visualizations
- Export results to CSV/JSON
- Hook into live Twitter API (requires credentials and rate-limit handling)

---

## License
See `LICENSE` for details.

---

## Interview Prep

### Problem Statement (30–60s)
Build a desktop app that classifies short texts (tweets) into sentiment classes using multiple classical ML models, with a simple UI for exploration and comparison.

### Design Choices
- Classical ML over deep learning for speed, simplicity, and interpretability
- `CountVectorizer` features enable fast baselines; consistent preprocessing avoids data leakage
- Modular model helpers allow easy addition/removal of algorithms
- Tkinter + ttk for a lightweight, cross-platform GUI without external runtime

### Workflow Summary
1. Load dataset (original/curated)
2. Preprocess text (normalize, clean)
3. Train/test split → fit `CountVectorizer`
4. Train models and transform incoming text
5. Predict per-tweet; aggregate and display results and dataset statistics

### Complexity and Performance
- Vectorization: O(N · V) where V is vocabulary size
- Each model training varies: e.g., Naive Bayes ~ O(N · V), trees depend on depth/features
- Memory is primarily driven by sparse matrix size; fits comfortably for typical tweet datasets

### Trade-offs
- Pros: fast iteration, low hardware requirements, easy to explain
- Cons: limited context understanding vs. transformers; bag-of-words ignores word order
- Mitigation: can swap in TF-IDF, n-grams, or plug a transformer encoder later

### Data Considerations
- Original dataset uses binary labels; curated datasets include Neutral
- Class imbalance may affect metrics; consider stratification and metrics beyond accuracy

### Testing Strategy
- Sanity checks on preprocessing (URLs, mentions removal)
- Hold-out validation with accuracy/F1; cross-validate if needed
- Manual spot checks in UI for edge cases (short/emoji/URL-heavy tweets)

### Security/Privacy
- Current version reads local CSVs only; no live PII ingestion
- If adding API access, store credentials securely and respect rate limits/ToS

### Extensions (Roadmap)
- TF-IDF / n-gram features, calibration, probability outputs
- Model metrics view with charts and comparisons
- Inference service + thin UI client
- Transformer-based encoder with distillation for speed

### Quick Pitch Bullets
- Multi-model, modular, and fast
- Clean UI for exploration and demos
- Clear upgrade path to modern NLP while keeping classical baselines


