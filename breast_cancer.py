import pandas as pd
import numpy as np
import seaborn as sns # bunun için terminale 
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier, NeighborhoodComponentsAnalysis, LocalOutlierFactor
from sklearn.decomposition import PCA
import joblib
import mlflow
import mlflow.sklearn

import warnings
warnings.filterwarnings("ignore")
mlflow.set_tracking_uri('http://localhost:5000')

try:
    data = pd.read_csv("breast_cancer.csv")
    print("Veri seti yüklendi.")
except FileNotFoundError:
    print("breast_cancer.csv dosyası bulunamadı. Lütfen dosyanın doğru dizinde olduğundan emin olun.")
    exit()

print("Veri kalitesi kontrolleri başlıyor...")

# boş değerlerin olduğu sütunları kontrol et
null_columns = data.columns[data.isnull().any()]
if not null_columns.empty:
    print(f"Uyarı: Aşağıdaki sütunlarda eksik (Null) değerler var: {null_columns.tolist()}")

data.drop(['Unnamed: 32','id'], inplace = True, axis = 1)

# Kontrol 1: Null değer var mı?
assert data.isnull().sum().sum() == 0, "Hata: Veri setinde eksik (Null) değerler bulundu!"
 
# Kontrol 2: 'diagnosis'sütunu sadece beklenen değerleri mi içeriyor?
known_diagnoses = ['M', 'B']
assert data['diagnosis'].isin(known_diagnoses).all(), f"Hata: 'diagnosis' sütununda beklenmedik değerler var! Sadece {known_diagnoses} bekleniyordu."

# Kontrol 3: Mantıksal veri kontrolü 
assert (data['radius_mean'] > 0).all(), "Hata: 'radius_mean' sütununda 0 veya negatif değerler bulundu!"

print("Veri kalitesi kontrolleri başarıyla tamamlandı. Tüm veriler geçerli.")

data = data.rename(columns = {"diagnosis":"target"})

sns.countplot(data["target"])
print(data.target.value_counts())

data["target"] = [1 if i.strip() == "M" else 0 for i in data.target]

print(len(data))

print(data.head())

print("Data shape ", data.shape)

data.info()

describe = data.describe()


# EDA

# Correlation
corr_matrix = data.corr()
sns.clustermap(corr_matrix, annot = True, fmt = ".2f")
plt.title("Correlation Between Features")
plt.show()

# 
threshold = 0.5
filtre = np.abs(corr_matrix["target"]) > threshold
corr_features = corr_matrix.columns[filtre].tolist()
sns.clustermap(data[corr_features].corr(), annot = True, fmt = ".2f")
plt.title("Correlation Between Features w Corr Threshold 0.75")

"""
there some correlated features
"""

# box plot 
data_melted = pd.melt(data, id_vars = "target",
                      var_name = "features",
                      value_name = "value")

plt.figure()
sns.boxplot(x = "features", y = "value", hue = "target", data = data_melted)
plt.xticks(rotation = 90)
plt.show()

"""
standardization-normalization
"""

# pair plot 
sns.pairplot(data[corr_features], diag_kind = "kde", markers = "+",hue = "target")
plt.show()

"""
skewness
"""

# outlier
y = data.target
x = data.drop(["target"],axis = 1)
columns = x.columns.tolist()

clf = LocalOutlierFactor()
y_pred = clf.fit_predict(x)
X_score = clf.negative_outlier_factor_

outlier_score = pd.DataFrame()
outlier_score["score"] = X_score

# threshold
threshold = -2.5
filtre = outlier_score["score"] < threshold
outlier_index = outlier_score[filtre].index.tolist()


plt.figure()
plt.scatter(x.iloc[outlier_index,0], x.iloc[outlier_index,1],color = "blue", s = 50, label = "Outliers")
plt.scatter(x.iloc[:,0], x.iloc[:,1], color = "k", s = 3, label = "Data Points")

radius = (X_score.max() - X_score)/(X_score.max() - X_score.min())
outlier_score["radius"] = radius
plt.scatter(x.iloc[:,0], x.iloc[:,1], s = 1000*radius, edgecolors = "r",facecolors = "none", label = "Outlier Scores")
plt.legend()
plt.show()

# drop outliers
x = x.drop(outlier_index)
y = y.drop(outlier_index).values

# Train test split
test_size = 0.3
X_train, X_test, Y_train, Y_test = train_test_split(x, y, test_size = test_size, random_state = 42)



scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train_df = pd.DataFrame(X_train, columns = columns)
X_train_df_describe = X_train_df.describe()
X_train_df["target"] = Y_train
# box plot 
data_melted = pd.melt(X_train_df, id_vars = "target",
                      var_name = "features",
                      value_name = "value")

plt.figure()
sns.boxplot(x = "features", y = "value", hue = "target", data = data_melted)
plt.xticks(rotation = 90)
plt.show()


# pair plot 
sns.pairplot(X_train_df[corr_features], diag_kind = "kde", markers = "+",hue = "target")
plt.show()


# logistic regression  mlflow
with mlflow.start_run(run_name="Logistic_Regression"):
    mlflow.sklearn.autolog() # automatic logging

    mlflow.log_param("model_type", "Logistic Regression")
    mlflow.log_param("test_size", test_size)
    mlflow.log_param("scaler", "StandardScaler")
    #model training
    logistic = LogisticRegression()
    logistic.fit(X_train, Y_train)
    y_pred_lr = logistic.predict(X_test)

    acc_lr = accuracy_score(Y_test, y_pred_lr)
    cm_lr = confusion_matrix(Y_test, y_pred_lr)
    score = logistic.score(X_test, Y_test)
    f1_lr = f1_score(Y_test, y_pred_lr)

    mlflow.log_metric("accuracy", acc_lr)
    mlflow.log_metric("f1_score", f1_lr)
    mlflow.log_metric("score", score)

    print("Score: ",score)
    print("CM: ",cm_lr)
    print("Logistic Regression Acc: ",acc_lr)
    print("Logistic Regression F1 Score: ",f1_score(Y_test, y_pred_lr))

    mlflow.sklearn.log_model(logistic, "logistic_regression_model")
    print(f"Logistic Regression tamamlandı. Accuracy: {acc_lr}, F1 Score: {f1_lr}")

# Dockerize atmak için model ve scaler kaydet
joblib.dump(logistic, "winner_model.pkl")
joblib.dump(scaler, "winner_scaler.pkl")
print("Model ve Scaler dosyaları kaydedildi.")


# DT 
with mlflow.start_run(run_name="Decision_Tree"):
    mlflow.sklearn.autolog() # automatic logging

    mlflow.log_param("model_type", "Decision Tree")
    mlflow.log_param("test_size", test_size)
    mlflow.log_param("scaler", "StandardScaler")
    #model training
    tree = DecisionTreeClassifier(random_state = 42, max_depth = 5)
    tree.fit(X_train, Y_train)
    y_pred_tree = tree.predict(X_test)

    acc_tree = accuracy_score(Y_test, y_pred_tree)
    cm_tree = confusion_matrix(Y_test, y_pred_tree)
    score = tree.score(X_test, Y_test)
    f1_tree = f1_score(Y_test, y_pred_tree)

    mlflow.log_metric("accuracy", acc_tree)
    mlflow.log_metric("f1_score", f1_tree)
    mlflow.log_metric("score", score)

    print("Score: ",score)
    print("CM: ",cm_tree)
    print("Decision Tree Acc: ",acc_tree)
    print("Decision Tree F1 Score: ",f1_tree)

    mlflow.sklearn.log_model(tree, "decision_tree_model")
    print(f"Decision Tree tamamlandı. Accuracy: {acc_tree}, F1 Score: {f1_tree}")


def KNN_Best_Params(x_train, x_test, y_train, y_test):
    
    k_range = list(range(1,31))
    weight_options = ["uniform","distance"]
    print()
    param_grid = dict(n_neighbors = k_range, weights = weight_options)
    
    knn = KNeighborsClassifier()
    grid = GridSearchCV(knn, param_grid, cv = 10, scoring = "accuracy")
    grid.fit(x_train, y_train)
    
    print("Best training score: {} with parameters: {}".format(grid.best_score_, grid.best_params_))
    print()
    
    knn = KNeighborsClassifier(**grid.best_params_)
    knn.fit(x_train, y_train)
    
    y_pred_test = knn.predict(x_test)
    y_pred_train = knn.predict(x_train)
    
    cm_test = confusion_matrix(y_test, y_pred_test)
    cm_train = confusion_matrix(y_train, y_pred_train)
    
    acc_test = accuracy_score(y_test, y_pred_test)
    acc_train = accuracy_score(y_train, y_pred_train)
    print("Test Score: {}, Train Score: {}".format(acc_test, acc_train))
    print()
    print("CM Test: ",cm_test)
    print("CM Train: ",cm_train)
    
    return grid 
    

with mlflow.start_run(run_name="KNN"):
    mlflow.sklearn.autolog() # automatic logging

    mlflow.log_param("model_type", "KNN")
    mlflow.log_param("test_size", test_size)
    mlflow.log_param("scaler", "StandardScaler")
    #model training
    knn = KNeighborsClassifier(n_neighbors = 2)
    knn.fit(X_train, Y_train)
    y_pred_knn = knn.predict(X_test)

    acc_knn = accuracy_score(Y_test, y_pred_knn)
    cm_knn = confusion_matrix(Y_test, y_pred_knn)
    score = knn.score(X_test, Y_test)
    f1_knn = f1_score(Y_test, y_pred_knn)
    mlflow.log_metric("accuracy", acc_knn)
    mlflow.log_metric("f1_score", f1_knn)
    mlflow.log_metric("score", score)

    print("Score: ",score)
    print("CM: ",cm_knn)            
    print("KNN Acc: ",acc_knn)
    print("KNN F1 Score: ",f1_knn)
    mlflow.sklearn.log_model(knn, "knn_model")
    print(f"KNN tamamlandı. Accuracy: {acc_knn}, F1 Score: {f1_knn}")

with mlflow.start_run(run_name="KNN_Hyperparameter_Tuning"):
    mlflow.sklearn.autolog() # automatic logging

    mlflow.log_param("model_type", "KNN with Hyperparameter Tuning")
    mlflow.log_param("test_size", test_size)
    mlflow.log_param("scaler", "StandardScaler")
    mlflow.log_param("cv_folds", 10)
    
    #gridsearch
    print("KNN Hyperparameter Tuning Başladı...")
    grid_knn = KNN_Best_Params(X_train, X_test, Y_train, Y_test)
    print("KNN Hyperparameter Tuning Tamamlandı...")

    mlflow.sklearn.autolog(disable = True) 

    # best model
    best_model_knn = grid_knn.best_estimator_

    # test metrics
    y_pred_knn_best = best_model_knn.predict(X_test)
    acc_knn_best = accuracy_score(Y_test, y_pred_knn_best)
    cm_knn_best = confusion_matrix(Y_test, y_pred_knn_best)
    f1_knn_best = f1_score(Y_test, y_pred_knn_best)

    mlflow.log_metric("test_accuracy", acc_knn_best)
    mlflow.log_metric("test_f1_score", f1_knn_best)

    print(f"Best KNN Test Acc: {acc_knn_best}, F1 Score: {f1_knn_best}")

print("Grid Search KNN tamamlandı.")

with mlflow.start_run(run_name="KNN_PCA"):
    mlflow.sklearn.autolog() # automatic logging

    pca_component = 2
    mlflow.log_param("model_type", "KNN with PCA")
    mlflow.log_param("test_size", test_size)
    mlflow.log_param("scaler", "StandardScaler")
    mlflow.log_param("pca_components", pca_component)
    mlflow.log_param("cv_folds", 10)

    scaler_pca = StandardScaler()
    X_train_scaled = scaler_pca.fit_transform(X_train)
    X_test_scaled = scaler_pca.transform(X_test)

    pca = PCA(n_components = pca_component)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    pca_data = pd.DataFrame(data = X_train_pca, columns = [f"PC{i+1}" for i in range(pca_component)])
    pca_data["target"] = Y_train

    fig = plt.figure()
    sns.scatterplot(x = "PC1", y = "PC2", hue = "target", data = pca_data)
    plt.title("PCA of Breast Cancer Dataset")
    
    mlflow.log_figure(fig, "pca_scatter_plot.png")
    plt.close(fig)

    print("GridSearchCV başladı...")
    grind_pca_knn = KNN_Best_Params(X_train_pca, X_test_pca, Y_train, Y_test)
    print("GridSearchCV tamamlandı.")

    mlflow.sklearn.autolog(disable = True)

    # best model
    best_model_pca_knn = grind_pca_knn.best_estimator_
    y_pred_pca_knn = best_model_pca_knn.predict(X_test_pca)

    acc_pca_knn = accuracy_score(Y_test, y_pred_pca_knn)
    cm_pca_knn = confusion_matrix(Y_test, y_pred_pca_knn)
    f1_pca_knn = f1_score(Y_test, y_pred_pca_knn)

    mlflow.log_metric("test_accuracy", acc_pca_knn)
    mlflow.log_metric("test_f1_score", f1_pca_knn)

    print(f"PCA KNN Test Acc: {acc_pca_knn}, F1 Score: {f1_pca_knn}")

print("PCA KNN tamamlandı.")

