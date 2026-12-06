import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

df = pd.read_csv("xydataset.csv", header=None)

x = df[[1]]
y = df[2]

model = LinearRegression()
model.fit(x, y)

plt.scatter(x, y)
plt.plot(x, model.predict(x))
plt.show()