import os
import sys
#import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import Config

sys.path.append('/home/plu/tox-ml-pipeline')
#from utils.plot import plot_boxplots


dfs = []

for i in os.listdir("results/temp"):
    if "per_fold_results" in i:
        df = pd.read_csv(os.path.join("results/temp", i))
        for _, row in df.iterrows(): 
            if isinstance(row["cv_results"], str) and "'Repeat': 2" in row["cv_results"]:
                dfs.extend(eval(row["cv_results"]))

per_fold_results = pd.DataFrame(dfs).reset_index(drop=True)
per_fold_results.loc[per_fold_results["Model"] == "SVM", "ROC_AUC"] = np.nan

per_fold_results.to_csv('results/temp/per_fold_results_final.csv', index=False)

summary = per_fold_results.groupby(['Descriptor', 'Model'])[Config.METRICS].mean().reset_index()
for metric in Config.METRICS:
    summary[metric] = summary[metric].round(3)

summary.to_csv("results/temp/results_summary.csv", index=False)
