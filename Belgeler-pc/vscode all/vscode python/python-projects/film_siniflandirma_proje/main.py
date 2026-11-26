import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns


#verisetini ayarlama/preprocessing
df = pd.read_excel('cleaned_movie_dataset.xls')

#certification kısmında unrated ve not rated'leri tek kategoride birleştirdim
df['Certification_Cleaned'] = df['Certification_Cleaned'].replace({'Unrated': 'Not Rated'})

#türler arasında 20den az örneği olan türleri sildim
gecerli_turler = df['Primary_Genre'].value_counts()[df['Primary_Genre'].value_counts() >= 20].index
df_filtered = df[df['Primary_Genre'].isin(gecerli_turler)].copy()

y = df_filtered['Primary_Genre']
X = df_filtered.drop(columns=[
    'Movie Name',
    'Primary_Genre'
], errors = 'ignore')
X = X.drop(columns=['Description', 'Description_Cleaned'], errors='ignore')

X = pd.get_dummies(X, columns=['Certification_Cleaned'], drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#modellerin eğitimi ve tahminler
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)
knn_preds = knn_model.predict(X_test_scaled)

decisionTree_model = DecisionTreeClassifier(max_depth=8, random_state=42)
decisionTree_model.fit(X_train, y_train)
decisionTree_preds = decisionTree_model.predict(X_test)

randomForest_model = RandomForestClassifier(n_estimators=100, random_state=42)
randomForest_model.fit(X_train, y_train)
randomForest_preds = randomForest_model.predict(X_test)

#metrikleri hesaplama ve kıyaslama

def metrikleri_getir(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    return acc, prec, rec, f1

modeller = {
    'KNN': knn_preds,
    'Decision Tree': decisionTree_preds,
    'Random Forest': randomForest_preds
}

metrik_sonuclari = []
for model_adi, tahminler in modeller.items():
    acc, prec, rec, f1 = metrikleri_getir(y_test, tahminler)
    metrik_sonuclari.append({
        'Model': model_adi,
        'Accuracy (%)': f"{acc * 100:.1f}",
        'Precision (%)': f"{prec * 100:.1f}",
        'Recall (%)': f"{rec * 100:.1f}",
        'F1-Score (%)': f"{f1 * 100:.1f}"
    })

karsilastirma_dataframe = pd.DataFrame(metrik_sonuclari)

print("3 MODELİN PERFORMANS KIYASLAMA TABLOSU")
print()
print(karsilastirma_dataframe.to_string(index=False))
print("\n")

#random forest için detaylı classification report
print("EN BAŞARILI MODEL (RANDOM FOREST) DETAYLI TÜRLER RAPORU")
print()
print(classification_report(y_test, randomForest_preds, zero_division=0))


fig, axes = plt.subplots(1, 3, figsize=(18, 5))
turler = sorted(y_test.unique())

for ax, (model_adi, tahminler) in zip(axes, modeller.items()):
    cm = confusion_matrix(y_test, tahminler, labels=turler)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', xticklabels=turler, yticklabels=turler, ax=ax, cbar=False)
    ax.set_title(f'{model_adi} - Confusion Matrix', fontsize=12, fontweight='bold')
    ax.set_xlabel('Tahmin Edilen Tür')
    ax.set_ylabel('Gerçek Tür')
    ax.set_xticklabels(turler, rotation=45, ha='right')

plt.tight_layout()
plt.show()
