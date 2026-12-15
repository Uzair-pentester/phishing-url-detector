# 🛡️ Phishing URL Detector

A simple Machine Learning project that checks a URL and tells you if it is **LEGIT** or **PHISHING**, and **explains why**.

---

## 1. What is phishing?

Phishing is a trick where an attacker creates a **fake website** that looks like a real one (PayPal, a bank, Google, etc.) and sends the link to victims by email, SMS or social media. When the victim enters their password or card number, the attacker steals it.

Phishing links often have warning signs: an IP address instead of a name, an `@` symbol, very long URLs, words like `verify` or `login`, no HTTPS, and so on.

## 2. How does the AI work?

1. **Dataset**: a CSV of URLs, each labelled `0 = Legit` or `1 = Phishing`.
2. **Feature extraction** (`features.py`): each URL is turned into 10 numbers, for example its length, number of dots, and whether it has an `@` or an IP address.
3. **Training** (`train.py`): the data is split 80% for training and 20% for testing. Two models learn the patterns: **Random Forest** (main) and **Logistic Regression** (comparison).
4. **Evaluation**: Accuracy, Precision, Recall, F1-Score and the Confusion Matrix are printed. The model with the better F1-Score is saved as `model.pkl`.
5. **Prediction + Explanation** (`app.py`): the model gives a probability (the confidence). `explain_url()` lists which warning signs were found, in simple English.

### The 10 features

| # | Feature | Meaning |
|---|---------|---------|
| 1 | `url_length` | Number of characters |
| 2 | `has_ip` | IP address in the URL |
| 3 | `has_at` | Contains `@` |
| 4 | `num_dots` | Number of dots |
| 5 | `num_slashes` | Number of `/` |
| 6 | `has_https` | Starts with https |
| 7 | `has_suspicious` | Contains login, verify, secure, account, update, free, paypal, bank |
| 8 | `has_hyphen` | Hyphen in the domain |
| 9 | `has_double_slash` | `//` after the protocol |
| 10 | `subdomain_length` | Length of the subdomain |

## 3. Project structure

```
phishing-detector/
├── app.py                 # Streamlit web app
├── train.py               # trains and compares the models, saves model.pkl
├── features.py            # extract_features() and explain_url()
├── model.pkl              # the trained model (created by train.py)
├── phishing.csv           # REAL dataset: Kaggle 'Phishing Site URLs' (columns: URL, Label)
├── results.txt            # scores written by train.py
├── confusion_*.png        # confusion matrix pictures written by train.py
├── requirements.txt
├── .streamlit/config.toml # dark theme
└── README.md
```

## 4. How to run

```bash
# 1. (Optional) create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac / Linux

# 2. Install the libraries
pip install -r requirements.txt

# 3. Train the models (creates model.pkl, results.txt and confusion matrix images)
python train.py

# 4. Start the web app
streamlit run app.py
```

Your browser opens at `http://localhost:8501`. A ready-made `model.pkl` is already included, so step 3 is optional.

## 5. Dataset

`phishing.csv` is the real **Kaggle "Phishing Site URLs"** dataset (`phishing_site_urls.csv`, 549,346 rows, about 31 MB). It has two columns:

| Column | Meaning |
|--------|---------|
| `URL` | the link (most are written without `http://` or `https://`) |
| `Label` | `good` = Legit, `bad` = Phishing (`train.py` converts these to 0 / 1) |

**Where to put it:** in the same folder as `train.py`, with the name `phishing.csv`. It is already there.

**To download it again yourself:** log in to kaggle.com, search for **"Phishing Site URLs"**, click Download, unzip it, rename the CSV to `phishing.csv` and copy it into the project folder.

### What `train.py` does to clean it

1. Removes duplicate URLs (549,346 rows becomes about 507,000).
2. Removes broken rows that contain unreadable binary characters.
3. Result: **506,154 URLs**, 392,504 Legit and 113,650 Phishing.

Any other CSV with a URL column and a label column works too. Text labels such as `good/bad` or `legitimate/phishing` are converted automatically. If your labels are numbers, make sure they are `0 = Legit, 1 = Phishing`; some datasets use the opposite.

## 6. Results (real dataset, 20% test split = 101,231 URLs)

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **Random Forest** (saved) | 0.8565 | 0.8895 | 0.4123 | 0.5634 |
| Logistic Regression | 0.8391 | 0.8265 | 0.3589 | 0.5004 |

Random Forest is better on every score, so it is saved as `model.pkl`. The exact numbers are written to `results.txt` each time you run `train.py`, and can change slightly if you change the settings.

How to read them: when the model says **Phishing** it is right about 89% of the time (high precision), but it only catches about 41% of all phishing links (low recall). Ten simple URL features cannot see everything about a fake site.

## 7. Limitations (be honest in class!)

- Only 10 simple features, so **recall is low** (about 41%): many phishing URLs look normal. Real detectors also use domain age, page content and reputation lists.
- Most URLs in this dataset have no `http://` / `https://`, so the **HTTPS feature is never used** by the model (its importance is 0). The app still warns when you type `http://`.
- The dataset has its own quirks. For example, legit URLs in it almost always end with `/`, so `features.py` treats `google.com` and `google.com/` the same way. Results on links from the wider internet will differ.
- The reasons come from simple rules in `explain_url()`; the confidence comes from the model. They usually agree, but not always.
- Words like `login` or `paypal` also appear in real URLs (e.g. `paypal.com/signin`), so a suspicious word alone is not proof.

## 8. 5 lines for your presentation

1. "Phishing is when fake websites steal passwords, and the link itself often gives it away."
2. "My system turns every URL into 10 simple numbers, such as its length, dots, and whether it has an IP address or an @ symbol."
3. "I trained on a real Kaggle dataset of about 500,000 URLs and compared Random Forest with Logistic Regression; Random Forest won with 86% accuracy and 89% precision."
4. "The app doesn't just say Phishing or Legit: it shows a confidence percentage and the reasons in simple English."
5. "It catches about 4 in 10 phishing links with few false alarms; adding more features, like domain age, would improve it."
