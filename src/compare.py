import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

def paired_diff(champion_p: ArrayLike, 
                challenger_p : ArrayLike,
                y: ArrayLike , vehicle_ids : ArrayLike) -> tuple[float,float,float]:

    challenger_p = np.asarray(challenger_p)
    champion_p = np.asarray(champion_p)
    y = np.asarray(y)
    vehicle_ids = np.asarray(vehicle_ids)

    d = (challenger_p - y) ** 2 - (champion_p - y) **2
    mean_diff = d.mean()

    cluster_sums = (pd.Series(d - mean_diff).groupby(vehicle_ids).sum())

    n = len(d)
    g = len(cluster_sums)

    if g < 2:
        raise ValueError("At least two vehicles are required")

    se = np.sqrt((g/(g-1))*np.sum(cluster_sums ** 2)/ n ** 2 )

    return(
        float(mean_diff),
        float(mean_diff - 1.96 * se),
        float(mean_diff + 1.96 * se)
    )