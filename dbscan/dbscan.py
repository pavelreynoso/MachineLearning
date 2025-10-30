import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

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

# Aplicación de DBSCAN
dbscan_model = DBSCAN(eps=1, min_samples=3)
cluster_labels = dbscan_model.fit_predict(data_scaled_s)

# Evaluación del modelo
if len(set(cluster_labels)) > 1:
    silhouette = silhouette_score(data_scaled_s, cluster_labels)
    print(f"Silhouette Score (DBSCAN): {silhouette:.4f}")
else:
    print("Silhouette Score (DBSCAN): No se puede calcular, solo hay un clúster.")

# Visualización de resultados
plt.figure(figsize=(10, 8))
plt.title("Income vs Annual Spending (DBSCAN Clustering)", fontsize=15)
scatter = plt.scatter(data['Income'], data['Annual_Spending'], c=cluster_labels, cmap='viridis', alpha=0.5)
plt.xlabel('Income', fontsize=15)
plt.ylabel('Annual_Spending', fontsize=15)
cbar = plt.colorbar(scatter)
cbar.set_label('Clusters')
plt.show()

# Correlación entre Income y Annual_Spending
correlation = data['Income'].corr(data['Annual_Spending'])
print(f"Correlación entre Income y Annual_Spending: {correlation:.2f}")