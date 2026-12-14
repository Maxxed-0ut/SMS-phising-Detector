"""Train the Linear SVM from the report and save it as model.json for the website.
Run:  python export_model.py sms.tsv imc25.csv"""
import re, sys, csv, json
import pandas as pd
from ham_notices import NOTICES
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import precision_score, recall_score, f1_score

def clean(t):
    # Same steps as clean() in predict.js. Links and long numbers become tokens, so the
    # placeholders in the IMC25 data (<URL>, <PHONE_NUMBER>) do not give the label away.
    t = re.sub(r"<url>|(?:https?://|www\.)\S+|\b[\w-]+\.(?:com|in|ly|co|net|org)\b(?:/\S*)?", " linktoken ", t.lower())
    t = re.sub(r"<phone_number>|\d{7,}", " numtoken ", t)
    return re.sub(r"<[a-z_]+>", " ", t)

uci = pd.read_csv(sys.argv[1], sep="\t", names=["label", "text"], quoting=csv.QUOTE_NONE)
imc = pd.read_csv(sys.argv[2])
imc = imc[(imc.language == "English") & imc.text.notna()][["text"]].assign(label="spam")

def split(d):
    d = d.assign(text=d.text.map(clean))
    d = d.loc[~d.text.str.replace(r"\W|\d", "", regex=True).duplicated()]  # drop near-copies
    y = (d.label == "spam").astype(int)
    return train_test_split(d.text, y, test_size=0.2, stratify=y, random_state=42)

u_tr, u_te, uy_tr, uy_te = split(uci)
i_tr, i_te, iy_tr, iy_te = split(imc)
# keep IMC25 test messages out of training data from either source
i_tr = i_tr.sample(1500, random_state=42); iy_tr = iy_tr.loc[i_tr.index]
extra = pd.Series([clean(t) for t in NOTICES])
Xtr = pd.concat([u_tr, i_tr, extra]); ytr = pd.concat([uy_tr, iy_tr, pd.Series([0] * len(extra))])
print("train", len(Xtr), "spam", int(ytr.sum()), "| UCI test", len(u_te), "| IMC25 test", len(i_te))
features = FeatureUnion([
    ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3)),
])
clf = LinearSVC(C=1.0, class_weight="balanced").fit(features.fit_transform(Xtr), ytr)

model, start = {"intercept": float(clf.intercept_[0])}, 0
for name, vec in features.transformer_list:
    w = clf.coef_[0][start:start + len(vec.vocabulary_)]
    start += len(vec.vocabulary_)
    model[name] = {t: [round(float(vec.idf_[i]), 5), round(float(w[i]), 5)] for t, i in vec.vocabulary_.items()}
with open("model.json", "w", encoding="utf-8") as f:
    json.dump(model, f, ensure_ascii=False, separators=(",", ":"))
# model.json is all the website needs

p = clf.predict(features.transform(u_te))
print("UCI test: precision %.4f recall %.4f f1 %.4f" % (precision_score(uy_te, p), recall_score(uy_te, p), f1_score(uy_te, p)))
print("UCI ham wrongly flagged:", int(((p == 1) & (uy_te == 0)).sum()), "of", int((uy_te == 0).sum()))
print("IMC25 newer scams caught: %.4f" % clf.predict(features.transform(i_te)).mean())
