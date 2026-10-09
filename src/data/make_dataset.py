import pandas as pd
from glob import glob
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]

data_file = project_root / "data/raw/MetaMotion/MetaMotion/"

files = glob(str(data_file) + "/*.csv")

def read_data_from_files(files):
    acc_df = pd.DataFrame()
    gyro_df = pd.DataFrame()

    acc_set = 1 #to add a set column to the dataframe to differentiate between different files
    gyro_set = 1

    for f in files:
        participant = f.split("-")[1].replace("Tracker/data/raw/MetaMotion/MetaMotion/","")
        label = f.split("-")[2].rstrip("_")
        category = f.split("-")[3].rstrip("123").rstrip("_MetaWear_2019")
        df = pd.read_csv(f)

        df["participant"] = participant
        df["label"] = label
        df["category"] = category
        
        if "Accelerometer" in f:
            df["set"] = acc_set
            acc_set += 1
            acc_df = pd.concat([acc_df, df])
        elif "Gyroscope" in f:
            df["set"] = gyro_set
            gyro_set += 1
            gyro_df = pd.concat([gyro_df, df])

    acc_df.index = pd.to_datetime(acc_df["epoch (ms)"], unit="ms")
    gyro_df.index = pd.to_datetime(gyro_df["epoch (ms)"], unit="ms")

    del acc_df["epoch (ms)"]
    del gyro_df["epoch (ms)"]
    del acc_df["elapsed (s)"]
    del gyro_df["elapsed (s)"]
    del acc_df["time (01:00)"]
    del gyro_df["time (01:00)"]

    return acc_df, gyro_df

acc_df, gyro_df = read_data_from_files(files)

#print("Accelerometer DataFrame:")
#print(acc_df.head())

data_merged = pd.concat([acc_df.iloc[:,:3],gyro_df],axis = 1)

data_merged.columns = ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z', 'participant', 'label', 'category', 'set']

sampling = {
    "acc_x": "mean",
    "acc_y": "mean",
    "acc_z": "mean",
    "gyro_x": "mean",
    "gyro_y": "mean",
    "gyro_z": "mean",
    "participant": "last",
    "label": "last",
    "category": "last",
    "set": "last"
}

# split the data into days
days = [g for _, g in data_merged.groupby(pd.Grouper(freq="D"))]

data_resampled = pd.concat([df.resample("200ms").apply(sampling).dropna() for df in days])
data_resampled["set"] = data_resampled["set"].astype(int)
data_resampled.info()
data_resampled.to_pickle(project_root / "data/interim/01_data_processed.pkl")