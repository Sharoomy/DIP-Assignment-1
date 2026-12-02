#imports
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import gaussian_kde

import tensorflow as tf
from tensorflow.keras import layers, losses
from tensorflow.keras.models import Model

from astropy.io import fits
from astropy.table import Table
from pathlib import Path

from astropy.wcs import WCS
from astropy.nddata import Cutout2D
from astropy.nddata.utils import NoOverlapError
from astropy.coordinates import SkyCoord
import astropy.units as u

####################################################
#settings
cutout_size = 64
latent_dimensions = 64
epochs = 5
batch_size = 32
img_size = 28
anomaly_frac = 0.05

####################################################
#load data
path = Path("/user/home/dl23921/ass1/DIP_2026")
cutout_cat = "EUC_MER_FINAL-CUTOUTS-CAT_TILE102159484-73BCF1_20241025T145359.184204Z_00.00.fits"

with fits.open(path / cutout_cat) as hdul:
    cutout_table = Table(hdul[1].data)

#load visual mosaic
vis_mosaic = "EUC_MER_BGSUB-MOSAIC-VIS_TILE102159484-116033_20241025T015934.885975Z_00.00.fits"

####################################################
#make cutouts of galaxies from mosaic image using info from galaxy cutouts catalog
def gal_img_gen(mosaic_img, wcs, cutout_table, split=None):

    for i, row in enumerate(cutout_table):

        #get train and test data
        if split == "train" and i % 5 == 0:
            continue

        if split == "test" and i % 5 != 0:
            continue

        #get galaxy position from catalog
        ra = row['RIGHT_ASCENSION']
        dec = row['DECLINATION']

        #convert coords into position
        position = SkyCoord(ra=ra*u.deg, dec=dec*u.deg)

        #make the cutout
        try:
            cutout = Cutout2D(
                mosaic_img,
                position,
                size=(cutout_size, cutout_size),
                wcs=wcs,
                mode='partial',
                fill_value=np.nan
            )

        except NoOverlapError:
            continue

        #make sure cutout is valid
        if np.isfinite(cutout.data).all():

            image = cutout.data.astype(np.float32)

            yield image, np.int64(row['OBJECT_ID'])

####################################################
#resize the images for processing
def normalise_images(images, galaxy_id):

    img_min = tf.reduce_min(images)
    img_max = tf.reduce_max(images)

    #add small value to prevent dividing by 0
    image = (images - img_min) / (img_max - img_min + 1e-7)

    #resize images to img_size for autoencoder input
    image = tf.image.resize(image[..., tf.newaxis], (img_size, img_size))

    return image, galaxy_id

####################################################
#make autoencoder model
class CNNAutoencoder(Model):

    def __init__(self, latent_dimensions, img_size):
        super(CNNAutoencoder, self).__init__()
        self.img_size = img_size

        self.encoder = tf.keras.Sequential([
            layers.Input(shape=(img_size, img_size, 1)),
            
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2), padding='same'),

            layers.Conv2D(16, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2), padding='same'),
            
            layers.Flatten(),
            layers.Dense(latent_dimensions, activation='relu')
        ])

        self.decoder_shape = (img_size // 4, img_size // 4, 16)

        self.decoder = tf.keras.Sequential([

            layers.Input(shape=(latent_dimensions,)),
            layers.Dense(np.prod(self.decoder_shape), activation='relu'),
            layers.Reshape(self.decoder_shape),

            layers.Conv2D(16, (3, 3), activation='relu', padding='same'),
            layers.UpSampling2D((2, 2)),

            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.UpSampling2D((2, 2)),

            layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same')
        ])

    def call(self, input_data):
        encoded = self.encoder(input_data)
        decoded = self.decoder(encoded)
        return decoded
    
####################################################
#open the mosaic tile and keep open for all future processing
with fits.open(path / vis_mosaic, memmap=True) as hdul:
    mosaic_img = hdul[0].data
    wcs = WCS(hdul[0].header)

    print(f"Mosaic image shape: {mosaic_img.shape}")

    #estimate normalisation from a sample of images
    sample_images = []

    for i, (image, galaxy_id) in enumerate(
    gal_img_gen(mosaic_img, wcs, cutout_table)
    ):

        if i >= 200:
            break

        sample_images.append(image.ravel())

    if len(sample_images) == 0:
        raise ValueError("No cutouts found")

    sample_pixels = np.concatenate(sample_images)

    #get normalisation limits from samples
    lower = np.percentile(sample_pixels, 1)
    upper = np.percentile(sample_pixels, 99)

    if upper <= lower:
        raise ValueError("Normalisaton limits not valid")

    print("Normalisation lower limit:", lower)
    print("Normalisation upper limit:", upper)

####################################################
    #create train and test datasets
    output_signature = (
        tf.TensorSpec(shape=(cutout_size, cutout_size), dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int64)
    )

    #get images from generator 
    train_images = tf.data.Dataset.from_generator(lambda: gal_img_gen(mosaic_img, wcs, cutout_table, split="train"),
                                                  output_signature=output_signature)

    test_images = tf.data.Dataset.from_generator(lambda: gal_img_gen(mosaic_img, wcs, cutout_table, split="test"),
                                                output_signature=output_signature)
    
####################################################
    #preprocess datasets (shuffle training data)
    x_train = train_images.map(normalise_images, num_parallel_calls=tf.data.AUTOTUNE).cache() \
                      .map(lambda image, galaxy_id: (image, image)) \
                      .shuffle(500).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    x_val = test_images.map(normalise_images, num_parallel_calls=tf.data.AUTOTUNE).cache() \
                      .map(lambda image, galaxy_id: (image, image)) \
                      .batch(batch_size).prefetch(tf.data.AUTOTUNE).cache()

    #keeps galaxy ids for anomaly detection
    x_test = test_images.map(normalise_images, num_parallel_calls=tf.data.AUTOTUNE).cache() \
                        .batch(batch_size).prefetch(tf.data.AUTOTUNE).cache()

####################################################
    #train autoencoder
    autoencoder = CNNAutoencoder(latent_dimensions, img_size)
    autoencoder.compile(optimizer='adam', loss=losses.MeanSquaredError())

    history = autoencoder.fit(
        x_train,
        epochs=epochs,
        validation_data=x_val
    )

####################################################
    #calculate reconstruction error for anomaly detection
    recon_errs = []
    og_imgs = []
    recon_imgs = []
    test_ids = []

    for images, targets in x_test:

        #reconstructed images
        reconstructed = autoencoder(images, training=False)
        errors = tf.reduce_mean(tf.square(images - reconstructed),axis=(1, 2, 3))

        recon_errs.extend(errors.numpy())
        og_imgs.extend(images.numpy())
        recon_imgs.extend(reconstructed.numpy())
        test_ids.extend(targets.numpy())

#convert to array
recon_errs = np.array(recon_errs)
test_ids = np.array(test_ids)

print("Reconstruction errors shape:", recon_errs.shape)

####################################################
#visualise reconstruction error
plt.figure(figsize=(10, 5))

plt.hist(recon_errs, density=True, color = 'm', bins=50)

plt.xlabel("Reconstruction error")
plt.ylabel("Density")
plt.title("Galaxy Reconstruction Errors")

plt.savefig("recon_error_autoencoder.png", dpi=200)

####################################################
#identify anomalies based on reconstruction error

#set threshold for anomalies
threshold = np.quantile(recon_errs, 1 - anomaly_frac)
anomaly_indices = np.where(recon_errs > threshold)[0]

#calculate normal and anomaly errors
normal_mask = recon_errs <= threshold
normal_errors = recon_errs[normal_mask]

anomaly_errors = recon_errs[anomaly_indices]
anomaly_ids = test_ids[anomaly_indices]


####################################################
#visualise anomalies using reconstruction error density plot
plt.figure(figsize=(10, 6))

plot_norm = normal_errors
plot_anom = anomaly_errors

if len(plot_norm) > 10000:
    plot_norm = np.random.choice(plot_norm, 10000, replace=False)

if len(plot_anom) > 10000:
    plot_anom = np.random.choice(plot_anom, 10000, replace=False)

kde_norm = gaussian_kde(plot_norm)
kde_anom = gaussian_kde(plot_anom)

lo = np.concatenate([plot_norm, plot_anom]).min()
hi = np.concatenate([plot_norm, plot_anom]).max()

x = np.linspace(lo, hi, 300)

plt.plot(x, kde_norm(x), color="tab:green", label=f"Normal (N={len(plot_norm):,})")
plt.fill_between(x, kde_norm(x), color="tab:green", alpha=0.25)
plt.plot(x, kde_anom(x), color="tab:red", label=f"Anomaly (N={len(plot_anom):,})")
plt.fill_between(x, kde_anom(x), color="tab:red", alpha=0.25)

plt.axvline(threshold, color="black", linestyle="--", label="Anomaly threshold")

plt.xlabel("Reconstruction Error")
plt.ylabel("Density")
plt.title("Anomaly density for Autoencoder")

plt.legend()
plt.tight_layout()

plt.savefig("anomaly_density_autoencoder.png", dpi=200)

####################################################
#compare galaxies with reconstructed images for anomalies

#anomalies for three random anomalies
original_anomalies = [og_imgs[i] for i in anomaly_indices[:3]]
reconstructed_anomalies = [recon_imgs[i] for i in anomaly_indices[:3]]
    
    
#compare reconstructed cutout to actual
n_images = min(len(original_anomalies), 3)
fig, axes = plt.subplots(3, n_images, figsize=(12, 10))

for i in range(len(original_anomalies)):

    #get images
    original_image = np.asarray(original_anomalies[i]).squeeze()
    reconstructed_image = np.asarray(reconstructed_anomalies[i]).squeeze()
        
    pixel_error = np.square(original_image - reconstructed_image)
    pixel_error = pixel_error / (pixel_error.max() + 1e-8)
        
    #original image
    axes[0, i].imshow(original_image, cmap='gray')
    axes[0, i].set_title("Original")
    axes[0, i].axis('off')

    #reconstructed image
    axes[1, i].imshow(reconstructed_image, cmap='gray')
    axes[1, i].set_title("Reconstructed")
    axes[1, i].axis('off')

    #overlaid heatmap
    axes[2, i].imshow(original_image, cmap='gray')
    axes[2, i].imshow(pixel_error, cmap='hot', alpha=0.6, vmin=0, vmax=1)
    axes[2, i].set_title("Overlaid Heatmap")
    axes[2, i].axis('off')


plt.tight_layout()
plt.savefig("gal_compare_autoencoder.png", dpi=200, bbox_inches='tight')

####################################################
#save anomalies in file
assert len(anomaly_ids) == len(anomaly_errors)
pd.DataFrame({"OBJECT_ID": anomaly_ids, "score": anomaly_errors}).to_csv("scores_autoencoder.csv", index=False)
