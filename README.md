# 🤖 BotTrainer — NLU Model Trainer & Evaluator

A complete Natural Language Understanding (NLU) pipeline for chatbot development,
built with Python, Streamlit, and scikit-learn.

## Project Structure

    bottrainer/
    ├── app.py                          # Main Streamlit entry point (Home)
    ├── requirements.txt                # Python dependencies
    ├── data/
    │   └── sample_dataset.json         # 56 labeled utterances, 7 intents
    ├── models/                         # Saved models (created after training)
    ├── pages/
    │   ├── 1_Dataset_Manager.py        # Upload, explore, annotate data
    │   ├── 2_Train_Model.py            # Configure and train classifier
    │   ├── 3_Evaluate.py               # Metrics, confusion matrix, CV
    │   ├── 4_Live_Inference.py         # Real-time predictions + entities
    │   └── 5_Compare_Algorithms.py     # Benchmark all algorithms
    └── utils/
        ├── nlu_engine.py               # Core ML: preprocessing, training, eval
        └── charts.py                   # Plotly visualization helpers

## Quick Start

    # 1. Create virtual environment
    python -m venv venv
    source venv/bin/activate      # Linux/macOS
    venv\Scripts\activate         # Windows

    # 2. Install dependencies
    pip install -r requirements.txt

    # 3. Run the app
    streamlit run app.py

App opens at http://localhost:8501

## Workflow

1. Dataset Manager  - Load sample dataset or upload your own JSON/CSV
2. Train Model      - Pick algorithm, set hyperparameters, train
3. Evaluate         - Accuracy, F1, confusion matrix, cross-validation
4. Live Inference   - Type messages, get predictions + entity extraction
5. Compare Models   - Benchmark all 5 algorithms side-by-side

## Algorithms Supported

    Logistic Regression | SVM | Naive Bayes | Random Forest | Gradient Boosting

## Production Usage

    import joblib
    from utils.nlu_engine import predict_intent

    model_data = joblib.load("models/nlu_model.joblib")
    result = predict_intent(model_data["pipeline"], model_data["label_encoder"], "book a flight")
    print(result["intent"], result["confidence"], result["entities"])
