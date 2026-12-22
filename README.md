# Mushroom Classifier Studio

**Python · Streamlit · Supervised learning**

Compare logistic regression, random forest and support vector machines on the same mushroom dataset. Change model settings and inspect how the errors shift using confusion matrices, ROC curves and precision-recall plots.

[Setup](#setup) · [Run locally](#run-locally) · [Model comparisons](#screenshots) · [Project background](#guided-project-vs-enhancement)

![Classifier selection and model controls](assets/screenshots/home.png)

Adapted from the Coursera guided project *Build a Machine Learning Web App with Streamlit and Python*. I expanded the interface and separated model controls from the evaluation views.

## Features

- Dark theme with model controls in the sidebar
- Sidebar-based classifier selection and parameter tuning
- Compact hover help using native Streamlit widget help text
- Cached dataset loading for repeated experiments
- `st.metric` cards for accuracy, precision, and recall
- Visual diagnostics for confusion matrix, ROC curve, and precision-recall curve
- Dataset preview and feature overview sections
- Preserved baseline implementation in `base_app.py`

## Tech Stack

- Python
- Streamlit
- Pandas
- scikit-learn
- Matplotlib

## Screenshots

### Model Evaluation

![Logistic regression evaluation](assets/screenshots/logistic_regression_evaluation.png)

![Random forest results](assets/screenshots/random_forest_results.png)

### Sidebar and Tuning Panel

![SVM panel](assets/screenshots/svm_panel.png)

## Project Structure

```text
streamlit-ml-classifier-app/
|-- app.py
|-- base_app.py
|-- mushrooms.csv
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- LICENSE
`-- assets/
    `-- screenshots/
```

## Guided Project vs Enhancement

### Original Guided Project

- Loaded the mushroom dataset
- Let the user choose a classifier
- Included basic hyperparameter controls
- Split the data into training and testing sets
- Reported accuracy, precision, and recall
- Displayed confusion matrix, ROC curve, and precision-recall curve

### Changes I Made

- Added a dark theme and moved model settings into the sidebar
- Split training and evaluation into reusable functions
- Added summary cards so you can compare accuracy, precision and recall at a glance
- Grouped the evaluation plots alongside the metrics
- Added concise help text throughout the interface
- Kept the original implementation in `base_app.py` for comparison

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/OmarNayyar/streamlit-ml-classifier-app.git
cd streamlit-ml-classifier-app
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Run Locally

```bash
streamlit run app.py
```

Then open the local Streamlit URL shown in your terminal.

## Future Improvements

- Add optional cross-validation mode
- Add a lightweight multi-model comparison summary
- Add exportable experiment results
- Deploy the app on Streamlit Community Cloud

## Author

**Omar Nayyar**  

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
