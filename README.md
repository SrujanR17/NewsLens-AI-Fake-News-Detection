# NewsLens AI – Fake News Detection

## Project Information

- **Developer:** Sparsh Srujan Reddy Sama
- **Module:** M516 – Business Project in Big Data & AI
- **University:** GISMA University of Applied Sciences

## Project Overview

NewsLens AI is a machine learning-based fake news detection system that uses Natural Language Processing (NLP) to classify news articles as potentially real or fake.

The project includes data preprocessing, feature extraction, model training, cross-validation, performance evaluation and an interactive Streamlit application.

## Dataset

ISOT Fake and Real News Dataset

https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF
- Streamlit
- Joblib
- Google Colab

## Machine Learning Models

- Logistic Regression
- Multinomial Naive Bayes
- Passive Aggressive Classifier

## Final Model Performance

| Metric | Result |
|---|---|
| Selected Model | Passive Aggressive Classifier |
| Feature Extraction | TF-IDF |
| Test Accuracy | 98.64% |
| Macro F1-Score | 98.63% |

## Repository Structure

| File | Description |
|---|---|
| M516_Fake_News_Detection.ipynb | Complete machine learning implementation |
| app.py | Streamlit application |
| fake_news_model.pkl | Trained classification pipeline |
| requirements.txt | Python dependencies |
| model_results.csv | Model evaluation results |
| cross_validation_results.csv | Cross-validation results |

## Installation and Execution

Python 3.12 is recommended.

Clone the repository:

```bash
git clone https://github.com/SrujanR17/NewsLens-AI-Fake-News-Detection.git
cd NewsLens-AI-Fake-News-Detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the application:

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Application Screenshots

### Real News Prediction

![Real News Prediction](02_Real_News_Prediction.png)

### Fake News Prediction

![Fake News Prediction](03_Fake_News_Prediction.png)

Both screenshots demonstrate the application using illustrative news examples.

## Limitations

The model classifies articles based on learned textual patterns. It does not independently verify factual accuracy. Predictions may be affected by dataset bias, unfamiliar topics and changes in writing styles.

## Future Improvements

- Integration with fact-checking services
- Multilingual news classification
- Transformer-based models
- Explainable AI techniques
- Evaluation using more recent datasets

## Video Demonstration

[Watch Project Demonstration](https://drive.google.com/file/d/1ynBN-1QTHihJ2ruz5xGADHG9I5MD4_Cp/view?usp=sharing)

## Academic Purpose

This project was developed as part of the M516 Business Project in Big Data & AI module.
