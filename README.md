# IT9002 NLP Project: Spotting Unhappy Customers and What They Complain About

**Student:** Mahmood Alarab (202609323)
**Course:** IT9002 Natural Language Processing, MSc Artificial Intelligence, Bahrain Polytechnic
**Dataset:** Amazon Review Polarity (Zhang et al., 2015), https://huggingface.co/datasets/fancyzhx/amazon_polarity (Apache 2.0)

## Notebooks

| Notebook | What it does |
|---|---|
| `202609323_Task1.ipynb` | Task 1: positive/negative classification (baseline, TF-IDF + Logistic Regression and Linear SVM, fine-tuned DistilBERT), experiments, final test results, Part F |
| `202609323_LLM.ipynb` | Task 1 solved by prompting Qwen3-1.7B (zero-shot and few-shot) |
| `202609323_Task2.ipynb` | Task 2 (Option A): tagging complaint phrases in negative reviews with DistilBERT; Part F pipeline |
| `202609323_Demo.ipynb` | Live demo for the video: trains the final models again with the chosen settings (Colab does not keep model files), then runs the preprocessing, the models and the LLM prompt on new sample reviews |

The notebooks are saved with all their outputs from the final runs. Run order: Task 1 → LLM → Task 2 (Task 2 needs the Task 1 predictions; the Task 1 comparison table needs the LLM results).

To run one again, open it in Google Colab with a T4 GPU and choose Runtime → Run all. Each notebook downloads the dataset from Hugging Face and reads the files below from this repository. GPU training is not fully deterministic, so DistilBERT numbers can change slightly between runs.

## The `data` folder

| File | Made by | Used by |
|---|---|---|
| `train.csv`, `val.csv`, `test.csv` | Task 1 (10,000-review sample, seed 42) | LLM, Task 2 |
| `llm_predictions.csv`, `llm_summary.csv` | LLM notebook | Task 1 (comparison table) |
| `complaint_labels_sheet.csv` | my labelling sheet (400 negative validation reviews) | Task 2 |
| `complaint_labels.csv` | Task 2 (one row per labelled phrase) | Task 1 (Part F) |
| `task1_test_predictions.csv`, `task1_val_predictions.csv` | Task 1 | Task 2 (pipeline, Part F) |

These are small curated samples, not the raw dataset.
