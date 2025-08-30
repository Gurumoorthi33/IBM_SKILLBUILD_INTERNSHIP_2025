import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv('farmer_advisor_dataset.csv')
print(df)

print(df['Crop_Type'].isnull().sum())

crop_count = df['Crop_Type'].value_counts()
print(crop_count)


print(df['Crop_Type'].isnull().sum())

plt.figure(figsize=(10,8))

