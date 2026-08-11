"""
Proje Adı: Meme Kanseri Teşhisi
Proje Amacı: Hücre çekirdeği özelliklerini (yarıçap, pürüzsüzlük vb.) kullanarak 
             tümörün iyi huylu veya kötü huylu  olduğunu tahmin eden bir makine 
             öğrenmesi modeli geliştirmek.
Problem Türü: İkili Sınıflandırma
Kullanılan Kütüphaneler: pandas, numpy, scikit-learn, matplotlib, seaborn, shap
Çalıştırma Adımları: 
1. requirements.txt içindeki bağımlılıkları yükleyin (pip install -r requirements.txt)
2. Bu Python dosyasını baştan sona çalıştırın.
"""

import pandas as pd
from sklearn.datasets import load_breast_cancer

# Veri setini pandas ile okuma/oluşturma
cancer_data = load_breast_cancer()
df = pd.DataFrame(cancer_data.data, columns=cancer_data.feature_names)

# Hedef değişkeni belirleme 
# Problem Türü: İkili Sınıflandırma
# 0:Kötü Huylu, 1:İyi Huylu
df['target'] = cancer_data.target 
print("Problem Türü: Sınıflandırma (Classification)\n")

# Veri setinin yapısal incelemesi
print("--- Veri Setinin İlk 5 Satırı ---")
print(df.head(), "\n")

print("--- Satır ve Sütun Sayısı ---")
print(f"Satır Sayısı: {df.shape[0]}, Sütun Sayısı: {df.shape[1]}\n")

print("--- Veri Tipleri ve Bellek Kullanımı ---")
print(df.info(), "\n")

print("--- Temel İstatistiksel Özet ---")
print(df.describe().T)

import numpy as np
from sklearn.preprocessing import StandardScaler

# Eksik Değer Kontrolü 
print("\n--- Eksik Değer Kontrolü ---")
missing_values = df.isnull().sum().sum()
print(f"Toplam Eksik Değer Sayısı: {missing_values}")
# Veri setinde hiçbir eksik (NaN) değer bulunmamaktadır. 
# Bu nedenle silme veya doldurma işlemine gerek duyulmamıştır.

# Öznitelik Mühendisliği
# Gruplama 
df['tumor_size_category'] = pd.qcut(df['mean area'], q=3, labels=['Kucuk', 'Orta', 'Buyuk'])

# Türetme 
df['perimeter_to_radius_ratio'] = df['mean perimeter'] / df['mean radius']

# Kategorik Değişken Encoding 
# Ürettiğimiz 'tumor_size_category' değişkeninde doğal bir hiyerarşi
# olduğu için Label Encoding uyguluyoruz.
size_mapping = {'Kucuk': 0, 'Orta': 1, 'Buyuk': 2}
df['tumor_size_encoded'] = df['tumor_size_category'].map(size_mapping)

df.drop('tumor_size_category', axis=1, inplace=True)

# Aykırı Değerler İşlenmesi 
# IQR yöntemi kullanılarak aykırı değerler alt ve üst sınırlara baskılanır.
def cap_outliers_iqr(dataframe, column):
    Q1 = dataframe[column].quantile(0.25)
    Q3 = dataframe[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Sınırların dışındaki değerleri sınırlara eşitleriz
    dataframe[column] = np.where(dataframe[column] > upper_bound, upper_bound,
                        np.where(dataframe[column] < lower_bound, lower_bound, dataframe[column]))
    return dataframe

# Sınıflandırma hedefimiz ve yeni encode ettiğimiz kategorik sütun hariç tüm sayısal sütunları seçelim
numerical_cols = [col for col in df.columns if col not in ['target', 'tumor_size_encoded']]

for col in numerical_cols:
    df = cap_outliers_iqr(df, col)

# Veri Ölçekleme 
# Veriyi ortalaması 0, standart sapması 1 olacak şekilde dönüştürüyoruz.
scaler = StandardScaler()
df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

print("\n--- Ön İşleme Sonrası Veri Seti (İlk 3 Satır) ---")
print(df[['mean area', 'tumor_size_encoded', 'perimeter_to_radius_ratio']].head(3))
from sklearn.model_selection import train_test_split

#  Öznitelik Seçimi
# Filter Yöntemi: Hedef değişkenle korelasyonu düşük olan zayıf öznitelikleri eliyoruz.
print("\n--- Öznitelik Seçimi ---")

# Tüm özelliklerin target ile olan mutlak korelasyonunu hesaplayalım
correlations = df.corr()['target'].abs()

# Korelasyonu 0.20'den düşük olan özellikleri belirleyelim
weak_features = correlations[correlations < 0.20].index.tolist()
print(f"Elenen Zayıf Özellikler ({len(weak_features)} adet): {weak_features}")

# Zayıf özellikleri veri setinden çıkarıyoruz
df_selected = df.drop(columns=weak_features)
print(f"Seçim Sonrası Kalan Sütun Sayısı: {df_selected.shape[1]}")

# Veriyi Train, Validation ve Test Kümelerine Ayırma 

# Bağımsız değişkenler (X) ve hedef değişken (y) ayrımı
X = df_selected.drop('target', axis=1)
y = df_selected['target']

# Veriyi %70 Eğitim (Train) ve %30 Geçici (Temp) olarak ayırıyoruz
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)

# %30'luk geçici veriyi kendi içinde ikiye bölerek %15 Validation ve %15 Test elde ediyoruz
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

print("\n--- Veri Bölme İşlemi Sonuçları ---")
print(f"Eğitim (Train) Seti Boyutu: {X_train.shape[0]} satır")
print(f"Doğrulama (Validation) Seti Boyutu: {X_val.shape[0]} satır")
print(f"Test Seti Boyutu: {X_test.shape[0]} satır")
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# En Az 3 Farklı Modelin Eğitilmesi ---
print("\n--- Modellerin Eğitimi ve Validation Sonuçları ---")

# Modelleri tanımlıyoruz (Tekrarlanabilirlik için random_state=42 kullanıyoruz)
models = {
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "Destek Vektor Makineleri (SVM)": SVC(random_state=42),
    "Rastgele Orman (Random Forest)": RandomForestClassifier(random_state=42)
}

# Sonuçları tutmak için boş bir sözlük oluşturuyoruz
val_results = {}

#  Validation Sonuçlarına Göre Modellerin Karşılaştırılması ---
for model_name, model in models.items():
    # 1. Modeli Eğitim (Train) seti ile eğitiyoruz
    model.fit(X_train, y_train)
    
    # 2. Doğrulama seti üzerinde tahmin yapıyoruz
    y_val_pred = model.predict(X_val)
    
    # 3. Performans metriklerini hesaplıyoruz
    acc = accuracy_score(y_val, y_val_pred)
    f1 = f1_score(y_val, y_val_pred)
    
    # Sonuçları sözlüğe kaydediyoruz
    val_results[model_name] = {'Accuracy': acc, 'F1-Score': f1}
    
    # Sonuçları ekrana yazdırıyoruz
    print(f"Model: {model_name}")
    print(f"Accuracy: {acc:.4f} | F1-Score: {f1:.4f}\n")

# En iyi modeli Accuracy değerine göre otomatik olarak seçip ekrana yazdırıyoruz
best_model_name = max(val_results, key=lambda k: val_results[k]['Accuracy'])
print(f" Doğrulama (Validation) Setine Göre En İyi Model: {best_model_name}")
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix, classification_report
import shap
import matplotlib.pyplot as plt

# Hiperparametre Ayarlama 
print("\n--- Hiperparametre Optimizasyonu (Grid Search) ---")
# Ders notlarında belirtildiği üzere Lojistik Regresyon için C ve solver parametrelerini arıyoruz
param_grid = {
    'C': [0.01, 0.1, 1.0, 10.0, 100.0],
    'solver': ['liblinear', 'lbfgs']
}

# 5 katlı çapraz doğrulama (cv=5) ile en iyi kombinasyonu arıyoruz
grid_search = GridSearchCV(LogisticRegression(random_state=42, max_iter=1000), 
                           param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train, y_train)

best_log_reg = grid_search.best_estimator_
print(f"Grid Search ile Bulunan En İyi Parametreler: {grid_search.best_params_}")

# Test Seti Üzerinde Değerlendirme
print("\n--- Nihai Test Seti Performansı ---")
# Modelin daha önce hiç görmediği X_test verisi üzerinde tahmin yapıyoruz
y_test_pred = best_log_reg.predict(X_test)

print("Karmaşıklık Matrisi (Confusion Matrix):")
print(confusion_matrix(y_test, y_test_pred))

print("\nSınıflandırma Raporu (Accuracy, Precision, Recall, F1-Score):")
print(classification_report(y_test, y_test_pred))

#  Model Yorumu
# YORUM: Lojistik Regresyon modeli, standartlaştırılmış ve gürültüden arındırılmış 
# bu veri setinde doğrusal bir karar sınırı ile sınıfları mükemmele yakın bir şekilde ayırmayı başarmıştır. 

#  Açıklanabilirlik
print("\n--- Model Açıklanabilirliği (SHAP) Hesaplanıyor ---")
explainer = shap.LinearExplainer(best_log_reg, X_train)
shap_values = explainer.shap_values(X_test)

# SHAP Özet Grafiği (Summary Plot) oluşturulur
print("Lütfen açılan SHAP grafiği penceresini inceleyin ve kapatın.")
shap.summary_plot(shap_values, X_test, feature_names=X_test.columns)