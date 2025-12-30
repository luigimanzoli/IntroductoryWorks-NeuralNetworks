import numpy as np
import pandas as pd

init_df = pd.read_excel("Trabalho3dados.xlsx")
data = init_df.to_numpy()

print(data)