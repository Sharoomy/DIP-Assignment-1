#imports
import hdbscan

from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from astropy.io import fits
from astropy.table import Table
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import gaussian_kde

import os
from joblib import Memory

####################################################

#settings
min_cluster_sizes = [10, 50, 100, 200, 300, 500]
min_samples = [5, 10, 20]
anomaly_frac = 0.05
n_imp_features = 10

####################################################
#load data
path = Path("/user/home/dl23921/ass1/DIP_2026")
morph_cat = "EUC_MER_FINAL-MORPH-CAT_TILE102159484-AE979F_20241026T003045.182961Z_00.00.fits"

with fits.open(path / morph_cat) as hdul:
    morph_cat_table = Table(hdul[1].data)

#extract ids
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

####################################################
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


#impute and scale data
X_imp = SimpleImputer(strategy="median").fit_transform(morph_cat_df)
morph_cat_df_imputed = pd.DataFrame(X_imp, columns=morph_cat_df.columns, index=morph_cat_df.index)
X_scaled = StandardScaler().fit_transform(X_imp)

####################################################
#run pca to select top features 
pca_model = PCA(n_components=0.95)
X_pca = pca_model.fit_transform(X_scaled)

#calacute importance of features from pca loadings
feature_importance = np.sum(
    pca_model.components_**2 * pca_model.explained_variance_ratio_[:, None],
    axis=0,
)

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

#select  most important original features
top_features = feature_importance_df['Feature'].head(n_imp_features).tolist()

#extract selected features from scaled dataset
selected_indices = [list(morph_cat_df.columns).index(col)for col in top_features]

X_selected = X_scaled[:, selected_indices]

####################################################
#grid search for hdbscan evaluation using a scoring system based on silhouette score

#implement memory to save computation time
memory = Memory("hdbscan_cache", verbose=0)
n_cores = int(os.environ.get("SLURM_CPUS_PER_TASK", len(os.sched_getaffinity(0))))

best_score = -np.inf
best_params = {'min_cluster_size': None, 'min_samples': None}
results_log = []

for mcs in min_cluster_sizes:
    for ms in min_samples: 
        
        #run hdbscan
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=mcs, 
            min_samples=ms,
            gen_min_span_tree=True,
            memory=memory,
            core_dist_n_jobs=n_cores
        )
        labels = clusterer.fit_predict(X_selected)
        
        #identify non noise points
        is_noise = (labels == -1)
        n_clusters = len(np.unique(labels[~is_noise]))
        noise_frac = is_noise.mean()

        #evaluate using dbvc
        if n_clusters >= 2:
            try:
                score = float(clusterer.relative_validity_)

                if not np.isfinite(score):
                    score = -1

            except (ValueError, AttributeError):
                score = -1

        else:
            score = -1
        
        #store results
        results_log.append({'mcs': mcs, 'ms': ms, 'score': score, 'n_clusters': n_clusters, 'noise_frac': noise_frac})
        print(f"Tested: mcs={mcs}, ms={ms} | Clusters={n_clusters} | Noise={noise_frac:.1%} | DBCV={score:.3f}")

        #select best parameters
        if score > best_score:
            best_score = score
            best_params = {'min_cluster_size': mcs, 'min_samples': ms}


print(f"Best Parameters Found: {best_params}")
print(f"Best DBCV Score: {best_score:.3f}")

results_df = pd.DataFrame(results_log)
results_df.to_csv("hdbscan_parameter_results.csv", index=False)

#convert results into a heatmap format

heatmap_data = results_df.pivot(
    index="mcs",
    columns="ms",
    values="score"
)

plt.figure(figsize=(8, 6))

plt.imshow(heatmap_data, cmap="viridis", aspect="auto")
plt.colorbar(label="DBCV Score")

plt.xticks(range(len(heatmap_data.columns)), heatmap_data.columns)
plt.yticks(range(len(heatmap_data.index)),heatmap_data.index)

plt.xlabel("Minimum Samples")
plt.ylabel("Minimum Cluster Size")
plt.title("HDBSCAN Parameter Optimisation using Grid Search")

#add score values to each cell
for i in range(len(heatmap_data.index)):
    for j in range(len(heatmap_data.columns)):
        plt.text(
            j, i,
            f"{heatmap_data.iloc[i, j]:.3f}",
            ha="center",
            va="center",
            color="white"
        )

plt.tight_layout()
plt.savefig("hdbscan_parameter_heatmap.png", dpi=200)

####################################################
#train hdbscan use best parameters

clusterer = hdbscan.HDBSCAN(
    min_cluster_size=best_params['min_cluster_size'], 
    min_samples=best_params['min_samples'], 
    memory=memory,
    core_dist_n_jobs=n_cores,
    prediction_data=True)

labels = clusterer.fit_predict(X_selected)
scores = clusterer.outlier_scores_

#evaluate hdbscan
labels_s = pd.Series(labels, index=morph_cat_df.index, name="cluster")
is_noise = labels == -1
n_clusters = len(set(labels[~is_noise]))

print(f"\nClusters: {n_clusters}")
print(f"Noise points: {is_noise.sum():,} ({is_noise.mean():.1%})")
print("Largest groups (-1 = noise):")

####################################################
#desnity plot for each feature across each cluster

n_cols = 4
n_rows = int(np.ceil(n_imp_features / n_cols))

groups = labels_s.value_counts().index[:6]            

fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
axes = axes.flatten()

for j, (ax, feat) in enumerate(zip(axes, top_features)):
    col = X_selected[:, j]
    lo, hi = np.percentile(col, [0.5, 99.5])
    bins = np.linspace(lo, hi, 60)                    

    for cluster in groups:
        data = col[labels == cluster]
        name = "noise" if cluster == -1 else f"Cluster {cluster}"
        ax.hist(data, bins=bins, histtype="step", density=True, lw=1.5,label=f"{name} (N={len(data):,})")

    ax.set_xlabel(f"{feat} (z-score)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=7)

for i in range(len(top_features), len(axes)):
    axes[i].set_visible(False)

plt.title("Density For Each Feature Across Clusters")       
plt.tight_layout()
plt.savefig("hdbscan_cluster_density.png", dpi=200)

####################################################
#set threshold for anomalies based on the top anomaly_frac fraction of scores
threshold = np.quantile(scores, 1 - anomaly_frac)

morph_cat_df_imputed["anomaly_score"] = scores
morph_cat_df_imputed["anomaly"] = np.where(scores > threshold, -1, 1)

print(morph_cat_df_imputed["anomaly"].value_counts())

#make normal and anomaly dataframes
normal = morph_cat_df[morph_cat_df_imputed["anomaly"] == 1]
anomalies = morph_cat_df[morph_cat_df_imputed["anomaly"] == -1]

#calculate anomaly scores
morph_cat_df_imputed["anomaly_score"] = scores 
ano_score = morph_cat_df_imputed["anomaly_score"].to_numpy()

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

plt.axvline(threshold, color="black", linestyle="--", label="Anomaly threshold")

plt.xlabel("Anomaly Score")
plt.ylabel("Density")
plt.title("Anomaly Density for HDBSCAN")

plt.legend()
plt.tight_layout()

plt.savefig("hdbscan_total_anomalies_density.png", dpi=200)


####################################################
#save anomalies to csv file
assert len(ids) == len(ano_score) == len(labels)
pd.DataFrame({"OBJECT_ID": ids, "score": ano_score, "cluster": labels}).to_csv("scores_hdbscan.csv", index=False)

print("Code complete :)")