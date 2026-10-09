import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

df = pd.read_pickle("../../data/interim/01_data_processed.pkl")

#mpl.style.use('seaborn-v0_8-deep')
#mpl.rcParams['figure.figsize'] = (20, 5)
#mpl.rcParams['figure.dpi'] = 100


labels = df['label'].unique()
participants = df['participant'].unique()

for label in labels:
    for participant in participants:
        combined_plot_df = (
            df.query(f"label == '{label}'")
            .query(f"participant == '{participant}'")
            .reset_index(drop=True)
        )
        if not combined_plot_df.empty:
            fig,ax = plt.subplots(nrows=2, sharex=True, figsize=(20, 10))
            combined_plot_df[["acc_x", "acc_y", "acc_z"]].plot(ax=ax[0])
            combined_plot_df[["gyro_x", "gyro_y", "gyro_z"]].plot(ax=ax[1])
    
            ax[0].set_ylabel("acc_y")
            ax[1].set_ylabel("gyro_y")
            ax[1].set_xlabel("samples")
            ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), fancybox=True, shadow=True, ncol=3)
            ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), fancybox=True, shadow=True, ncol=3)
            plt.savefig(f"../../reports/figures/{label.title()}_({participant}).png")
            plt.show()