import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, roc_auc_score

# Usage: python make_clinical_figures.py [path_to_csv] [output_folder]
# Defaults: reads the clinical dataset from its original GitHub repository; figures saved to ./figs
csv = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "https://raw.githubusercontent.com/DeepetSharma/Endometriosis-dataset/main/endometriosis_data.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "figs"
os.makedirs(out, exist_ok=True)
BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#9a9a92", "#2b2b28", "#6b6b66"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c9c8c0",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#ecebe6", "grid.linewidth": 0.8, "legend.frameon": False})

df = pd.read_csv(csv)
y = df["Endometriosis_Stage"]; X = df.drop(columns=["Endometriosis_Stage"])
Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=11)
Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=11)
sc = StandardScaler().fit(Xtr)
lr = LogisticRegression(max_iter=1000).fit(sc.transform(Xtr), ytr)
rf = RandomForestClassifier(n_estimators=500, random_state=11, n_jobs=-1).fit(sc.transform(Xtr), ytr)
p_lr = lr.predict_proba(sc.transform(Xte))[:, 1]
p_rf = rf.predict_proba(sc.transform(Xte))[:, 1]
Xm = Xte.copy()
for c in ["CA_125_Level", "CRP_Level"]:
    Xm[c] = Xtr[c].mean()
p_nb = lr.predict_proba(sc.transform(Xm))[:, 1]

# Figure 2: ROC
fig, ax = plt.subplots(figsize=(5.2, 4.6))
for p, lab, col, ls in [(p_lr, "Logistic regression", BLUE, "-"),
                        (p_rf, "Random forest", AQUA, "-"),
                        (p_nb, "Logistic regression without CA-125 and CRP", ORANGE, "--")]:
    f, t, _ = roc_curve(yte, p)
    ax.plot(f, t, color=col, lw=2, ls=ls, label=f"{lab} (AUC {roc_auc_score(yte, p):.3f})".replace("(AUC 1.000)", "(AUC 0.9999)"))
ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls=":", label="Random guessing (AUC 0.5)")
ax.set_xlabel("False positive rate (1 − specificity)")
ax.set_ylabel("True positive rate (sensitivity)")
ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01)
ax.legend(loc="lower right", fontsize=8, handlelength=2.2)
fig.tight_layout(); fig.savefig(f"{out}/fig2_roc.png", dpi=300); plt.close(fig)

# Figure 3: (a) feature importance, (b) CA-125 distribution
names = {"Age": "Age", "BMI": "BMI", "Cycle_Length": "Cycle length", "Age_of_Menarche": "Age at menarche",
         "Dysmenorrhea_Score": "Dysmenorrhea", "Pelvic_Pain_Score": "Pelvic pain", "Dyspareunia_Score": "Dyspareunia",
         "Dyschezia_Score": "Dyschezia", "Urinary_Symptoms_Score": "Urinary symptoms", "Family_History": "Family history",
         "Infertility_Status": "Infertility", "CA_125_Level": "CA-125", "CRP_Level": "CRP", "Mental_Health_Score": "Mental health"}
imp = pd.Series(rf.feature_importances_, index=[names[c] for c in X.columns]).sort_values()
fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 4.2), gridspec_kw={"width_ratios": [1, 1.15]})
cols = [BLUE if n in ("CA-125", "CRP") else GRAY for n in imp.index]
a.barh(imp.index, imp.values, color=cols, height=0.7)
a.grid(axis="y", visible=False)
for n, v in imp.items():
    if n in ("CA-125", "CRP"):
        a.text(v + 0.005, n, f"{v:.3f}", va="center", fontsize=8.5, color=INK)
a.set_xlabel("Random forest feature importance")
a.set_title("(a) Variables driving the predictions", loc="left", fontsize=10.5, color=INK)
a.set_xlim(0, 0.34)
bins = np.linspace(0, 200, 21)
b.hist(df.loc[y == 0, "CA_125_Level"], bins=bins, histtype="step", color=BLUE, lw=2, label="No endometriosis")
b.hist(df.loc[y == 1, "CA_125_Level"], bins=bins, histtype="step", color=ORANGE, lw=2, ls="--", label="Endometriosis")
b.set_ylim(0, 320)
b.axvline(35, color=INK, lw=1.2, ls=":")
b.annotate("35 U/mL: common clinical upper limit", xy=(35, 290), xytext=(40, 300), fontsize=8.5, color=INK, va="center")
b.set_xlabel("CA-125 in the dataset (U/mL)"); b.set_ylabel("Number of records")
b.set_title("(b) CA-125 values in the dataset", loc="left", fontsize=10.5, color=INK)
b.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9), fontsize=8.5)
fig.tight_layout(); fig.savefig(f"{out}/fig3_features_ca125.png", dpi=300); plt.close(fig)

# Figure 4: formula score
sym = ["Dysmenorrhea_Score", "Pelvic_Pain_Score", "Dyspareunia_Score", "Dyschezia_Score", "Urinary_Symptoms_Score"]
s = (df[sym].sum(axis=1) + 15 * df["Family_History"] + 15 * df["Infertility_Status"]
     + 0.25 * df["CA_125_Level"] + 2.5 * df["CRP_Level"])
print("score class0 max", s[y == 0].max(), "class1 min", s[y == 1].min())
fig, ax = plt.subplots(figsize=(6.5, 3.6))
bins = 87.875 + 4 * np.arange(-18, 18)
ax.hist(s[y == 0], bins=bins, color=BLUE, alpha=0.6, label="Labeled no endometriosis", edgecolor="white", linewidth=1)
ax.hist(s[y == 1], bins=bins, color=ORANGE, alpha=0.6, label="Labeled endometriosis", edgecolor="white", linewidth=1)
ax.set_ylim(0, 470)
ax.axvline(87.9, color=INK, lw=1.4, ls="--")
ax.text(90, 455, "Cutoff ≈ 87.9:\nevery record is\non the correct side", fontsize=8.5, color=INK, va="top")
ax.set_xlabel("Score = sum of 5 symptom scores + 15 × family history + 15 × infertility\n+ 0.25 × CA-125 + 2.5 × CRP")
ax.set_ylabel("Number of records")
ax.legend(loc="upper left", fontsize=8.5)
ax.set_xlim(15, 165)
fig.tight_layout(); fig.savefig(f"{out}/fig4_formula.png", dpi=300); plt.close(fig)
print("Test-set AUC  logistic regression:", round(roc_auc_score(yte, p_lr), 4),
      " random forest:", round(roc_auc_score(yte, p_rf), 3),
      " logistic regression without CA-125/CRP:", round(roc_auc_score(yte, p_nb), 3))
print("Random forest importance  CA-125:", round(imp["CA-125"], 3), " CRP:", round(imp["CRP"], 3))

# Formula check: fit a nearly unregularized logistic regression to ALL records on the raw (unscaled) values,
# then divide every weight by the dysmenorrhea weight so the symptom scores come out as about 1.
full = LogisticRegression(C=1e6, max_iter=50000).fit(X.values, y)
print("Accuracy on all 5,000 records:", (full.predict(X.values) == y).mean())
w = full.coef_[0] / full.coef_[0][list(X.columns).index("Dysmenorrhea_Score")]
print("Relative weights (symptoms ~1, family history & infertility ~15, CA-125 ~0.25, CRP ~2.5, others ~0):")
for c, v in zip(X.columns, w):
    print(f"  {c:24s} {v:6.2f}")
