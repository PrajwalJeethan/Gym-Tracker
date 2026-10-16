import pandas as pd

import numpy as np
import matplotlib.pyplot as plt
from DataTransformation import LowPassFilter, PrincipalComponentAnalysis
from TemporalAbstraction import NumericalAbstraction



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
df_freq = df_temp.copy()


# --------------------------------------------------------------
# Dealing with overlapping windows
# --------------------------------------------------------------


# --------------------------------------------------------------
# Clustering
# --------------------------------------------------------------


# --------------------------------------------------------------
# Export dataset
# --------------------------------------------------------------
