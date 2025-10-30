import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import Birch
from sklearn.metrics import davies_bouldin_score, silhouette_score
import matplotlib.pyplot as plt

dataset = pd.read_csv('customer_segmentation.csv')

dataset.shape
dataset.head(10)

dataset.info()
print(dataset.isnull().sum())

dataset['Income'].fillna(dataset['Income'].median(), inplace = True)

dataset.drop('ID',axis=1,inplace=True)
dataset.T

le=LabelEncoder()
dataset['Education']=le.fit_transform(dataset['Education'])
dataset['Marital_Status']=le.fit_transform(dataset['Marital_Status'])

dataset['Dt_Customer'] = pd.to_datetime(dataset['Dt_Customer'],format="%d-%m-%Y")
dates = []

for i in dataset['Dt_Customer']:
  i = i.date()
  dates.append(i)

print(max(dates))
print(min(dates))

dataset.drop('Dt_Customer',axis=1,inplace=True)
# plt.figure(figsize=(25,25))
# sns.heatmap(dataset.corr(),annot=True)

dataset['Annual_Spending'] = dataset['MntWines'] + dataset['MntFruits'] + dataset['MntMeatProducts'] + dataset['MntFishProducts'] + dataset['MntSweetProducts'] + dataset['MntGoldProds']
dataset['Annual_Spending']

dataset['Age'] = 2015 - dataset['Year_Birth']
dataset['Age']

# columns =  ['Year_Birth', 'Education', 'Marital_Status', 'Income', 'Kidhome','Teenhome', 'Recency','Annual_Spending','NumDealsPurchases', 'NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases', 'NumWebVisitsMonth', 'AcceptedCmp3', 'AcceptedCmp4', 'AcceptedCmp5', 'AcceptedCmp1','AcceptedCmp2', 'Complain', 'Z_CostContact', 'Z_Revenue', 'Response']
# plt.rcParams['figure.figsize'] = [60,20]
# sns.boxplot(data = dataset[columns], orient="v", palette="Set2" ,whis=1.5,saturation=1, width=0.7)
# plt.title("Outliers Variable Distribution", fontsize = 40, fontweight = 'bold')
# plt.ylabel("Range", fontsize = 30, fontweight = 'bold')
# plt.xlabel("Attributes", fontsize = 30, fontweight = 'bold')
# plt.show()

Q1 = dataset.Income.quantile(0.05)
Q3 = dataset.Income.quantile(0.95)
IQR = Q3 - Q1
data_cleaned = dataset[(dataset.Income >= Q1 - 1.5*IQR) & (dataset.Income <= Q3 + 1.5*IQR)]
print(dataset.shape,data_cleaned.shape)

data = data_cleaned[['Income', 'Annual_Spending', 'Age', 'Recency']]
data.head(10)
data.describe().T

scaler = StandardScaler()
data_scaled = scaler.fit_transform(data)
data_scaled_s = pd.DataFrame(data_scaled)
data_scaled_s.columns = ['Income', 'Annual_Spending', 'Age', 'Recency']
data_scaled_s

# Ejecutamos el algotitmo de birch
model = Birch(n_clusters=2, threshold=2.0)
labels = model.fit_predict(data_scaled_s)

# Resultados de evaluacion
print("Silhouette:", silhouette_score(data_scaled_s, labels))
print("DaviesBouldin:", davies_bouldin_score(data_scaled_s, labels))
print("Counts per cluster:\n", pd.Series(labels).value_counts())

# Calcula los centroides para birch
unique_labels = sorted(set(labels))
centroids_scaled = np.vstack([data_scaled_s[labels==lab].mean(axis=0) for lab in unique_labels])
centroids = scaler.inverse_transform(centroids_scaled)
centroids_df = pd.DataFrame(centroids, columns=data.columns)
centroids_df['cluster'] = unique_labels
print(centroids_df)

# Graficar los resultados
plt.figure(figsize=(10,7))
plt.scatter(data['Income'], data['Annual_Spending'], c=labels, alpha=0.6)
plt.scatter(centroids_df['Income'], centroids_df['Annual_Spending'], marker='X', s=200, c='red', label='Centroids')
plt.xlabel('Income'); plt.ylabel('Annual_Spending'); plt.title('Birch clustering')
plt.legend(); plt.show()
