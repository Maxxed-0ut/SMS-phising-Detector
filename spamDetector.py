"""SMS spam detection: TF-IDF features + classical ML classifiers.
Run:  python spam_detector.py sms.tsv
Data: tab-separated file, columns label (ham/spam) and message."""
import os, sys, csv, time
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def features():
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])

MODELS = {
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
    "Logistic Regression": LogisticRegression(C=10, max_iter=2000, class_weight="balanced"),
    "Linear SVM": LinearSVC(C=1.0, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

args = [a for a in sys.argv[1:] if not a.startswith("--")]
path = args[0] if args else os.path.join(os.path.dirname(os.path.abspath(__file__)), "sms.tsv")
if not os.path.exists(path):
    sys.exit(f"Dataset not found: {path}\nPut sms.tsv in the same folder as this script.")
df = pd.read_csv(path, sep="\t", names=["label", "text"], quoting=csv.QUOTE_NONE)
print("raw", len(df), df.label.value_counts().to_dict())
df = df.drop_duplicates(subset="text")
print("unique", len(df), df.label.value_counts().to_dict())
y = (df.label == "spam").astype(int)
Xtr, Xte, ytr, yte = train_test_split(df.text, y, test_size=0.2, stratify=y, random_state=42)
print("train", len(Xtr), int(ytr.sum()), "test", len(Xte), int(yte.sum()))
cv = StratifiedKFold(5, shuffle=True, random_state=42)
for name, clf in MODELS.items():
    pipe = Pipeline([("features", features()), ("clf", clf)])
    f = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="f1")
    t = time.time(); pipe.fit(Xtr, ytr); fit = time.time() - t
    p = pipe.predict(Xte)
    print(f"{name}: cvF1={f.mean():.4f}+-{f.std():.4f} acc={accuracy_score(yte,p):.4f} "
          f"prec={precision_score(yte,p):.4f} rec={recall_score(yte,p):.4f} f1={f1_score(yte,p):.4f} "
          f"cm={confusion_matrix(yte,p).tolist()} fit={fit:.2f}s")

# Prototype: classify messages with the model chosen on cross-validation
best = Pipeline([("features", features()), ("clf", MODELS["Linear SVM"])]).fit(Xtr, ytr)
samples = [
    "Congratulations! You have won a 1000 cash prize. Call 09061701461 to claim now",
    "Are we still meeting for the project review at 4 pm?",
    "Your bank account is blocked. Update KYC immediately at http://bit.ly/kyc-upd",
    "Mom, I will be late today. Please keep dinner for me.",
    "Dear customer, your electricity will be disconnected tonight. Contact officer 9876500000",
]
for s in samples:
    print("SPAM" if best.predict([s])[0] else "HAM ", round(float(best.decision_function([s])[0]), 2), s)

# Command-line prototype: python spam_detector.py sms.tsv --interactive
if "--interactive" in sys.argv:
    print("Type a message (blank line to quit).")
    for line in sys.stdin:
        if not line.strip():
            break
        print("Result:", "SPAM - do not click links or share details" if best.predict([line])[0] else "HAM - looks legitimate")