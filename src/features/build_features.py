import pandas as pd

import numpy as np
import matplotlib.pyplot as plt
from DataTransformation import LowPassFilter, PrincipalComponentAnalysis
from TemporalAbstraction import NumericalAbstraction
from FrequencyTransformation import FourierTransformation
from sklearn.cluster import KMeans



# --------------------------------------------------------------
# Load data
# --------------------------------------------------------------
dataFrame = pd.read_pickle("../../data/interim/02_outliers_removed_chauvenet.pkl")
predictor_columns = list(dataFrame.columns[:6])
#plot setting
plt.style.use('fivethirtyeight')
plt.rcParams['figure.figsize'] = (20, 5)
plt.rcParams['figure.dpi'] = 100
plt.rcParams['lines.linewidth'] = 2
# --------------------------------------------------------------
# Dealing with missing values (imputation)
# --------------------------------------------------------------

dataFrame.info()
for col in predictor_columns:
    dataFrame[col] = dataFrame[col].interpolate()

dataFrame.info()
# --------------------------------------------------------------
# Calculating set duration
# --------------------------------------------------------------
for s in dataFrame['set'].unique():

    start = dataFrame[dataFrame['set'] == s].index[0]
    end = dataFrame[dataFrame['set'] == s].index[-1]
    duration = end - start
    dataFrame.loc[(dataFrame['set'] == s), 'duration'] = duration.seconds

duration_df = dataFrame.groupby('category')['duration'].mean()

#duration of each repetition
duration_df.iloc[0]/5
duration_df.iloc[1]/10
# --------------------------------------------------------------
# Butterworth lowpass filter
# --------------------------------------------------------------

df_lowpass = dataFrame.copy()
lowpass = LowPassFilter()

fs = 1000/200
cutoff = 1.3

df_lowpass = lowpass.low_pass_filter(df_lowpass, 'acc_y', fs, cutoff, order=5)

subset = df_lowpass[df_lowpass['set'] == 35]
print(subset['label'][0])

fig,ax = plt.subplots(nrows=2,sharex=True,figsize=(20,10))
ax[0].plot(subset['acc_y'].reset_index(drop=True),label='raw data')
ax[1].plot(subset['acc_y_lowpass'].reset_index(drop=True), label='lowpass filtered data')
ax[0].legend(loc='upper right')
ax[1].legend(loc='upper right')


for col in predictor_columns:
    df_lowpass = lowpass.low_pass_filter(df_lowpass, col, fs, cutoff, order=5)
    df_lowpass[col] = df_lowpass[col + '_lowpass']
    del df_lowpass[col + '_lowpass']
# --------------------------------------------------------------
# Principal component analysis PCA
# --------------------------------------------------------------
df_pca = df_lowpass.copy()
PCA = PrincipalComponentAnalysis()

pc_values = PCA.determine_pc_explained_variance(df_pca,predictor_columns)
plt.figure(figsize=(10, 5))
plt.plot(range(1, len(pc_values) + 1), pc_values)
plt.xlabel('Principal Component')
plt.ylabel('Explained Variance')
plt.title('PCA Explained Variance')

df_pca = PCA.apply_pca(df_pca, predictor_columns, 3)
subset = df_pca[df_pca['set']==35]
subset[['pca_1','pca_2','pca_3']].plot()
# --------------------------------------------------------------
# Sum of squares attributes
# --------------------------------------------------------------
df_squared = df_pca.copy()

acc_r = df_squared['acc_x'] ** 2 + df_squared['acc_y'] ** 2 + df_squared['acc_z'] ** 2
gyro_r = df_squared['gyro_x'] ** 2 + df_squared['gyro_y'] ** 2 + df_squared['gyro_z'] ** 2

df_squared['acc_r'] = np.sqrt(acc_r)
df_squared['gyro_r'] = np.sqrt(gyro_r)

subset = df_squared[df_squared['set'] == 18]
subset['label'][0]

subset[["acc_r","gyro_r"]].plot(subplots=True)
# --------------------------------------------------------------
# Temporal abstraction
# --------------------------------------------------------------

df_temp = df_squared.copy()

NumAbs = NumericalAbstraction()

predictor_columns = predictor_columns + ["acc_r","gyro_r"]

ws = 1000 // 200  # window size is 1 second and 200ms is our step size

temporal_abstraction_list = []
for s in df_temp['set'].unique():
    subset = df_temp[df_temp['set'] == s].copy()
    for c in predictor_columns:
        subset = NumAbs.abstract_numerical(subset, [c], ws, "mean")
        subset = NumAbs.abstract_numerical(subset, [c], ws, "std")
    temporal_abstraction_list.append(subset)
df_temp = pd.concat(temporal_abstraction_list)

subset[["acc_y","acc_y_temp_mean_ws_5","acc_y_temp_std_ws_5"]].plot()
subset[["gyro_y","gyro_y_temp_mean_ws_5","gyro_y_temp_std_ws_5"]].plot()



# --------------------------------------------------------------
# Frequency features
# --------------------------------------------------------------
df_freq = df_temp.copy().reset_index()
Freqabs = FourierTransformation()
fs = int(1000/200)
ws = int(2800/200)
df_freq_list = []
for s in df_freq["set"].unique():
    subset = df_freq[df_freq["set"] == s].reset_index(drop=True).copy()
    subset = Freqabs.abstract_frequency(data_table=subset,cols=predictor_columns,window_size=ws,sampling_rate=fs)
    df_freq_list.append(subset)

df_freq = pd.concat(df_freq_list).set_index("epoch (ms)", drop=True)








# --------------------------------------------------------------
# Dealing with overlapping windows
# --------------------------------------------------------------

df_freq = df_freq.dropna()
df_freq.iloc[::2]

# --------------------------------------------------------------
# Clustering
# --------------------------------------------------------------
df_cluster = df_freq.copy()
cluster_columns = predictor_columns[:3]

k_values = range(2,10)
inertias = []
for k in k_values:
    subset = df_cluster[cluster_columns]
    kmeans = KMeans(n_clusters=k, n_init=20, random_state=0)
    cluster_labels = kmeans.fit_predict(subset)
    inertias.append(kmeans.inertia_)

plt.figure(figsize=(10,10))
plt.plot(k_values, inertias)
plt.xlabel("k")
plt.ylabel("sum of squared distances")
plt.show()

kmeans = KMeans(n_clusters=5,n_init=20,random_state=0)
subset = df_cluster[cluster_columns]
df_cluster["cluster"] = kmeans.fit_predict(subset)

fig = plt.figure(figsize=(15,15))
ax  = fig.add_subplot(projection="3d")
for l in df_cluster["label"].unique():
    subset = df_cluster[df_cluster["label"] == l]
    ax.scatter(subset["acc_x"],subset["acc_y"],subset["acc_z"], label=l)
ax.set_xlabel("X - axis")
ax.set_ylabel("Y - axis")
ax.set_zlabel("Z - axis")
plt.legend()
plt.show()

fig = plt.figure(figsize=(15,15))
ax  = fig.add_subplot(projection="3d")
for c in df_cluster["cluster"].unique():
    subset = df_cluster[df_cluster["cluster"] == c]
    ax.scatter(subset["acc_x"],subset["acc_y"],subset["acc_z"], label=c)
ax.set_xlabel("X - axis")
ax.set_ylabel("Y - axis")
ax.set_zlabel("Z - axis")
plt.legend()
plt.show()
# --------------------------------------------------------------
# Export dataset
# --------------------------------------------------------------

df_cluster.to_pickle("../../data/interim/03_data_features.pkl")