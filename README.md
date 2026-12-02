# DIP-Assignment-1
## Project brief:

Anomalies are to be detected within the Euclid Q1 data release across a single sky-tile (TILE ID 102159484). Three different data analysis methods were implemented for anomaly detection:
Isolation Forest, Convolutional Autoencoder and HDBSCAN. The goal is to build a scalable system which can be extended to include the entire Euclid data release, identifying anomalies with high precision.

## Pipeline details:

Fits files are loaded and managed using TensorFlow prefetching and generator-based loading in order to manage memory usage.

Table data was pre-processed using median imputation for missing values and ensuring all columns are numerical. A PCA was implemented in order to rank feature importance, reducing the dimensionality of the dataset and removing any unnecessary meta-data features which would skew the models.

Image data from the mosaic tile was also pre-processed by creating cut-outs. These were resized, normalised and stored for later analysis to save memory.

Isolation Forest: finds extreme statistical outliers quickly

Convolutional autoencoder: flags anomalies as galaxies that are hard to reconstruct

HDBSCAN: density based clustering and identifies outliers as observations lying in low density regions

## Using the code
Change the pathing of the FITS file to the location of your tile data. If a different sky tile is being used, names of files may have to be changed.

## Requirements
To execute you require:
* Python 
* Skikit-Learn
* Tensorflow
* NumPy
* Matplotlib
* Pandas
* Astropy
* Scipy
* Shap
