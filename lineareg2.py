import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_wine

wine_data = load_wine()

print(wine_data.keys())

wine = pd.DataFrame(wine_data.data, columns = wine_data.feature_names)
print(wine.head())

wine["MEDV"] = wine_data.target

sns.set(rc = {"figure.figsize" : (11.7, 8.27,)})
sns.displot(wine["MEDV"], bins = 30)
plt.show()