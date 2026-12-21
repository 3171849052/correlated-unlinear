from pathlib import Path
import sys
import pandas as pd
import numpy as np

starts = [1, 11, 51, 236, 471]
deltas = ["1e-1", "1e-2", "1e-4", "1e-6", "1e-8"]
methods = ["Moment", "Adam"] + ["STP " + d for d in deltas]


def read(p, name):
    return pd.read_csv(p / (name + ".csv"), float_precision="round_trip")
