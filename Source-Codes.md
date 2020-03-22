`import numpy as np`<br>
`import pandas as pd`<br>
`import sklearn`<br>
`import scipy`<br>
`import matplotlib.pyplot as plt`<br>
`import seaborn as sns`<br>
`from sklearn.metrics import classification_report,accuracy_score`<br>
`from sklearn.ensemble import IsolationForest`<br>
`from sklearn.neighbors import LocalOutlierFactor`<br>
`from sklearn.svm import OneClassSVM`<br>
`from pylab import rcParams`<br>
`rcParams['figure.figsize'] = 14, 8`<br>
`RANDOM_SEED = 42`<br>
`LABELS = ["Normal", "Fraud"]`<br>
<br>
`data = pd.read_csv('creditcard.csv',sep=',')`<br>
`data.head()`<br>
<br>
`data.info()`<br>
<br>
`data.tail()`<br>
<br>
`data.insull().values.any()`<br>

`count_classes = pd.value_counts(data['Class'], sort = True)`<br>

`count_classes.plot(kind = 'bar', rot=0)`<br>

`plt.title("Transaction Class Distribution")`<br>

`plt.xticks(range(2), LABELS)`<br>

`plt.xlabel("Class")`<br>

`plt.ylabel("Frequency")`<br>

`fraud = data[data['Class']==1]`<br>

`normal = data[data['Class']==0]`<br>

`print(fraud.shape,normal.shape)`<br>

`fraud.Amount.describe()`<br>

`normal.Amount.describe()`<br>

`f, (ax1, ax2) = plt.subplots(2, 1, sharex=True)`<br>
`f.suptitle('Amount per transaction by class')`<br>
`bins = 50`<br>
`ax1.hist(fraud.Amount, bins = bins)`<br>
`ax1.set_title('Fraud')`<br>
`ax2.hist(normal.Amount, bins = bins)`<br>
`ax2.set_title('Normal')`<br>
`plt.xlabel('Amount ($)')`<br>
`plt.ylabel('Number of Transactions')`<br>
`plt.xlim((0, 20000))`<br>
`plt.yscale('log')`<br>
`plt.show();`<br>
<br>
`f, (ax1, ax2) = plt.subplots(2, 1, sharex=True)`<br>
`f.suptitle('Time of transaction vs Amount by class')`<br>
`ax1.scatter(Fraud.Time, Fraud.Amount)`<br>
`ax1.set_title('Fraud')`<br>
`ax2.scatter(Normal.Time, Normal.Amount)`<br>
`ax2.set_title('Normal')`<br>
`plt.xlabel('Time (in Seconds)')`<br>
`plt.ylabel('Amount')`<br>
`plt.show()`<br>
<br>
`data1= data.sample(frac = 0.1,random_state=1)`<br>
`data1.shape`<br>
<br>
`data.shape`<br>
<br>
`Fraud = data1[data1['Class']==1]`<br>
<br>
`Valid = data1[data1['Class']==0]`<br>
<br>
`outlier_fraction = len(Fraud)/float(len(Valid))`<br>

`print(outlier_fraction)`<br>

`print("Fraud Cases : {}".format(len(Fraud)))`<br>

`print("Valid Cases : {}".format(len(Valid)))`<br>

`## Correlation`
`import seaborn as sns`
`#get correlations of each features in dataset`
`corrmat = data1.corr()`
`top_corr_features = corrmat.index`
`plt.figure(figsize=(20,20))`
`#plot heat map`
`g=sns.heatmap(data[top_corr_features].corr(),annot=True,cmap="RdYlGn")`