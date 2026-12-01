#isolation forest

#imports
from sklearn.ensemble import IsolationForest

from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer

from sklearn.preprocessing import StandardScaler

from astropy.io import fits
from astropy.table import Table
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import gaussian_kde

import shap
####################################################
#parameters
n_imp_features = 10
n_estimators = 100
sample_size = 256
ran_state = 22
anomaly_frac = 0.05  
n_explain = 500
merger_threshold = 0.5

####################################################
#load data

path = Path("/user/home/dl23921/ass1/DIP_2026")
morph_cat = "EUC_MER_FINAL-MORPH-CAT_TILE102159484-AE979F_20241026T003045.182961Z_00.00.fits"

with fits.open(path / morph_cat) as hdul:
    morph_cat_table = Table(hdul[1].data)

ids = np.asarray(morph_cat_table["OBJECT_ID"]).astype(np.int64)

#validation features
val_features = ["MAJOR_MERGER", "PECULIAR_YES", "CLUMP_COUNT_UNUSUAL_ANY_THRESHOLD"]

#get rid of positional/error and other features not useful for anomalies
metadata_features = [col for col in morph_cat_table.colnames
    if (
        col.endswith("_ERR")
        or "FLAG" in col
        or "ITERATIONS" in col
        or "DURATION" in col
        or "REDUCED_CHI2" in col
        or col in [
            "OBJECT_ID",
            "RIGHT_ASCENSION",
            "DECLINATION"
        ]
    )
]

#select physical features as everything that isnt in metadata and validation
physical_features = [
    col for col in morph_cat_table.colnames
    if col not in metadata_features and col not in val_features
]

#clean the data
morph_cat_df = pd.DataFrame( {f: np.asarray(morph_cat_table[f], dtype=float) for f in physical_features})
morph_cat_df = morph_cat_df.replace([np.inf, -np.inf], np.nan)
morph_cat_df = morph_cat_df.loc[:, morph_cat_df.nunique(dropna=True) > 1]

print("Rows and columns after cleaning:", morph_cat_df.shape)

#make validation features dataframe 
val_df = pd.DataFrame(
    {f: np.asarray(morph_cat_table[f])[morph_cat_df.index] for f in val_features},
    index=morph_cat_df.index,
)

#convert true/false into binary
def convert_to_binary(series):
    s = series.astype(str).str.lower().str.strip()
    return s.map({'true': 1.0, 'yes': 1.0, '1': 1.0, '1.0': 1.0, 
                  'false': 0.0, 'no': 0.0, '0': 0.0, '0.0': 0.0}).fillna(0.0)

#convert validation columns
val_df["MAJOR_MERGER"] = convert_to_binary(val_df["MAJOR_MERGER"])
val_df["PECULIAR_YES"] = convert_to_binary(val_df["PECULIAR_YES"])

#check values of validation features
print("\nValidation data:")
for col in val_df.columns:
    print(f"\nFeature: {col}")
    try:
        #convert to numerical
        numeric_col = pd.to_numeric(val_df[col], errors='coerce')
        
        if numeric_col.notna().sum() > 0:
            print(f"  Count:  {numeric_col.count()}")
            print(f"  Mean:   {numeric_col.mean():.4f}")
            print(f"  Std:    {numeric_col.std():.4f}")
            print(f"  Min:    {numeric_col.min():.4f}")
            print(f"  Max:    {numeric_col.max():.4f}")
        else:
            print("  (No numeric data found in this column)")
    except Exception as e:
        print(f"  Could not calculate numeric stats: {e}")

####################################################
#impute and scale data
X_imp = SimpleImputer(strategy="median").fit_transform(morph_cat_df)
morph_cat_df_imputed = pd.DataFrame(X_imp, columns=morph_cat_df.columns, index=morph_cat_df.index)
X_scaled = StandardScaler().fit_transform(X_imp)

#run pca to select top features 
pca_model = PCA(n_components=0.95)
X_pca = pca_model.fit_transform(X_scaled)

#calculate importance of features from PCA loadings
feature_importance = np.sum(
    pca_model.components_**2 * pca_model.explained_variance_ratio_[:, None],
    axis=0,
)

print("Number of PCA components:", pca_model.n_components_)
print(f"Explained variance for PCA 1 & 2:", pca_model.explained_variance_ratio_)
print(f"Explained variance total:", np.sum(pca_model.explained_variance_ratio_))


#make dataframe of important features
feature_importance_df = pd.DataFrame({
    'Feature': morph_cat_df.columns,
    'Importance': feature_importance
})

#sort important features
feature_importance_df = feature_importance_df.sort_values(
    by='Importance',
    ascending=False
)

#make sure collumns align to original data
assert len(feature_importance) == len(morph_cat_df.columns)
assert len(feature_importance_df) == len(morph_cat_df.columns)

print("Shape of important features:", len(feature_importance))
print("Number of cleaned features:", len(morph_cat_df.columns))

#plot feature importance for top features
plt.figure(figsize=(10, 8))

plt.barh(
    feature_importance_df['Feature'].head(n_imp_features)[::-1],
    feature_importance_df['Importance'].head(n_imp_features)[::-1],
    color = 'm', align = "center"
)

plt.xlabel('PCA Feature Contribution')
plt.ylabel('Feature')
plt.title(f'Top {n_imp_features} Features from PCA')

plt.tight_layout()
plt.savefig('pca_imp_feat.png', dpi=200)

####################################################
#select  most important original features
top_features = feature_importance_df['Feature'].head(n_imp_features).tolist()

#extract selected features from scaled dataset
selected_indices = [list(morph_cat_df.columns).index(col)for col in top_features]

X_selected = X_scaled[:, selected_indices]

####################################################
#train isolation forest
iso_forest = IsolationForest(contamination=anomaly_frac, 
                             n_estimators=n_estimators, 
                             max_samples=sample_size, 
                             random_state=ran_state)

iso_forest.fit(X_selected)

#Extract decision function scores for all samples
iso_decision_scores = iso_forest.decision_function(X_selected)
####################################################
#calculate anomaly scores and predictions

anomaly_threshold = np.quantile(iso_decision_scores, anomaly_frac)

morph_cat_df_imputed["anomaly_score"] = -iso_decision_scores
morph_cat_df_imputed["anomaly"] = np.where(iso_decision_scores < anomaly_threshold, -1, 1)

print('Total anomalies:', morph_cat_df_imputed["anomaly"].value_counts())

#make normal and anomaly dataframes
normal = morph_cat_df_imputed[morph_cat_df_imputed["anomaly"] == 1]
anomalies = morph_cat_df_imputed[morph_cat_df_imputed["anomaly"] == -1]

#calculate anomaly scores
morph_cat_df_imputed["anomaly_score"] = iso_decision_scores 
ano_score = morph_cat_df_imputed["anomaly_score"].to_numpy()
####################################################
#density plots of normal vs anomalous objects for every feature

#visualise anomaly scores using density plot

#density plots of normal vs anomalous objects for every feature
n_cols = 4
n_rows = int(np.ceil(n_imp_features / n_cols))         

fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
axes = axes.flatten()

for ax, col in zip(axes, top_features):
    
    data_norm = normal[col].dropna()
    data_anom = anomalies[col].dropna()
    
    all_data = pd.concat([data_norm, data_anom])

    if len(data_norm) > 1 and np.std(data_norm) > 0:

        if len(data_anom) > 10000:
            data_anom = np.random.choice(data_anom, 10000, replace=False)

        kde_anom = gaussian_kde(data_anom)
        kde_norm = gaussian_kde(data_norm)

        lo = all_data.min()
        hi = all_data.max()

        x = np.linspace(lo, hi, 300)

        ax.plot(x,kde_norm(x),color="tab:green",label=f"Normal (N={len(normal[col].dropna()):,})")
        ax.fill_between(x, kde_norm(x), color="tab:green", alpha=0.25)
        ax.plot(x,kde_anom(x),color="tab:red",label=f"Anomaly (N={len(anomalies[col].dropna()):,})")
        ax.fill_between(x, kde_anom(x), color="tab:red", alpha=0.25)

        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    else:
        ax.set_title(f"{col} (No Data)")

#remove unused subplots
for ax in axes[len(top_features):]:
    ax.set_visible(False)

fig.suptitle("Anomaly Density across Features", fontsize=16)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("anomaly_density_iso_forest.png", dpi=200)

####################################################
#visualise anomaly scores using density plot

#density plots of normal vs anomalous objects for every feature
n_cols = 4
n_rows = int(np.ceil(n_imp_features / n_cols))         

fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
axes = axes.flatten()

for ax, col in zip(axes, top_features):
    
    data_norm = normal[col].dropna()
    data_anom = anomalies[col].dropna()
    
    all_data = pd.concat([data_norm, data_anom])

    if len(data_norm) > 1 and np.std(data_norm) > 0:

        if len(data_anom) > 10000:
            data_anom = np.random.choice(data_anom, 10000, replace=False)

        kde_anom = gaussian_kde(data_anom)
        kde_norm = gaussian_kde(data_norm)

        lo = all_data.min()
        hi = all_data.max()

        x = np.linspace(lo, hi, 300)

        ax.plot(x,kde_norm(x),color="tab:green",label=f"Normal (N={len(normal[col].dropna()):,})")
        ax.fill_between(x, kde_norm(x), color="tab:green", alpha=0.25)
        ax.plot(x,kde_anom(x),color="tab:red",label=f"Anomaly (N={len(anomalies[col].dropna()):,})")
        ax.fill_between(x, kde_anom(x), color="tab:red", alpha=0.25)

        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    else:
        ax.set_title(f"{col} (No Data)")

#remove unused subplots
for ax in axes[len(top_features):]:
    ax.set_visible(False)

fig.suptitle("Anomaly Density across Features", fontsize=16)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("anomaly_density_hdbscan.png", dpi=200)

####################################################
#plot total anomaly scores for all objects

plt.figure(figsize=(10, 6))

anomaly_labels = morph_cat_df_imputed["anomaly"].to_numpy()

normal_scores = ano_score[anomaly_labels == 1]
anomaly_scores = ano_score[anomaly_labels == -1]

#sample data to reduce computation time
if len(normal_scores) > 10000:
    normal_scores = np.random.choice(normal_scores, 10000, replace=False)

if len(anomaly_scores) > 10000:
    anomaly_scores = np.random.choice(anomaly_scores, 10000, replace=False)

kde_anom = gaussian_kde(anomaly_scores)
kde_norm = gaussian_kde(normal_scores)

lo = np.concatenate([anomaly_scores, normal_scores]).min()
hi = np.concatenate([anomaly_scores, normal_scores]).max()

x = np.linspace(lo, hi, 300)

plt.plot(x, kde_norm(x), color="tab:green", label=f"Normal (N={len(normal_scores):,})")
plt.fill_between(x, kde_norm(x), color="tab:green", alpha=0.25)
plt.plot(x, kde_anom(x), color="tab:red", label=f"Anomaly (N={len(anomaly_scores):,})")
plt.fill_between(x, kde_anom(x), color="tab:red", alpha=0.25)

plt.axvline(anomaly_threshold, color="black", linestyle="--", label="Anomaly threshold")

plt.xlabel("Anomaly Score")
plt.ylabel("Density")
plt.title("Anomaly Density for Isolation Forest")

plt.legend()
plt.tight_layout()

plt.savefig("isolation_forest_total_anomalies_density.png", dpi=200)


####################################################
#valide using the val features

#define anomaly score
ano_score = -morph_cat_df_imputed["anomaly_score"].to_numpy()
flagged = morph_cat_df_imputed["anomaly"].to_numpy() == -1

#threshold merger and perculiar score
is_merger = (val_df["MAJOR_MERGER"] > merger_threshold).to_numpy()
is_peculiar = (val_df["PECULIAR_YES"] > merger_threshold).to_numpy()

labelled_merger = val_df["MAJOR_MERGER"].notna().to_numpy()
labelled_peculiar = val_df["PECULIAR_YES"].notna().to_numpy()

#picks most top anomalous objects
def top_mask(score_array, fraction):
    cutoff = np.quantile(score_array, 1 - fraction)
    return score_array >= cutoff

#compares anomalies
def evaluate(flagged, truth, labelled_mask):
    f = flagged & labelled_mask
    t = truth & labelled_mask

    total_labelled = labelled_mask.sum()
    
    if total_labelled == 0:
        return {"flagged": 0, "true_pos": 0, "base_rate": 0, "precision": 0, "recall": 0, "lift": 0}

    base_rate = t.sum() / total_labelled
    tp = (f & t).sum()
    
    precision = tp / f.sum() if f.sum() > 0 else 0
    recall = tp / t.sum() if t.sum() > 0 else 0
    lift = precision / base_rate if base_rate > 0 else 0
    
    return {"flagged": int(f.sum()), "true_pos": int(tp), "base_rate": base_rate,
            "precision": precision, "recall": recall, "lift": lift}

#combines validation features
print(f"\nMerger base rate: {is_merger.mean():.2%}") # Use the actual mean of the truth
for name, truth, l_mask in [("MAJOR_MERGER", is_merger, labelled_merger), 
                            ("PECULIAR_YES", is_peculiar, labelled_peculiar)]:
    print(name, evaluate(flagged, truth, l_mask))

####################################################
#precision-at-k curve 

print("\nPrecision-at-k Analysis")
print(f"{'Flagged %':<12} | {'Precision':<12} | {'Lift':<10}")
print("-" * 40)

for frac in [0.01, 0.02, 0.05, 0.10, 0.20]:
    # Generate mask for the top X% of most anomalous objects
    mask = top_mask(ano_score, frac)
    r = evaluate(mask, is_merger, labelled_merger)

    print(f"Top {frac:>4.0%}    | {r['precision']:>10.2%} | {r['lift']:>10.2f}x")


####################################################
#use shap to determine what is counted as an anomaly
order = np.argsort(-ano_score)
cand = order[:n_explain]

explainer = shap.TreeExplainer(iso_forest)
sv = explainer.shap_values(X_selected[cand])

#use random sample for large spread of score
rng = np.random.default_rng(ran_state)
bg = rng.choice(len(X_selected), n_explain, replace=False)
sv_bg = explainer.shap_values(X_selected[bg])
corr = np.corrcoef(sv_bg.sum(axis=1), iso_forest.decision_function(X_selected[bg]))[0, 1]

print(f"Correlation between summed SHAP and decision_function: {corr:.2f}")
if corr < 0:
    sv, sv_bg = -sv, -sv_bg

rows = []
for r, i in enumerate(cand):
    j = np.argsort(sv[r])[:3]    
    reason = "; ".join(f"{top_features[k]} ({'high' if X_selected[i, k] > 0 else 'low'}, z={X_selected[i, k]:+.1f})"
                       for k in j)
    rows.append({"OBJECT_ID": ids[i], "anomaly_score": ano_score[i], "reason": reason})
candidates = pd.DataFrame(rows)
candidates.to_csv("isoforest_top_candidates.csv", index=False)

print("\nTop candidates:")
print(candidates.head(n_imp_features).to_string(index=False))

plt.close('all') 

####################################################
#plot shap summary plot
shap.summary_plot(sv, X_selected[cand], feature_names=top_features, show=False)
plt.title("Feature Importance (SHAP Values)", fontsize=16, pad=20)
plt.tight_layout()
plt.savefig("isoforest_shap_summary.png", dpi=200)

####################################################
#save anomalies to csv file
assert len(ids) == len(ano_score)
pd.DataFrame({"OBJECT_ID": ids, "score": ano_score}).to_csv("scores_isoforest.csv", index=False)