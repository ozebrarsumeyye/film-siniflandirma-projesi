## Film Türü Sınıflandırma ve Model Karşılaştırma Projesi

Bu proje, bir film veri seti üzerindeki sayısal ve kategorik özellikleri (`Run Time`, `Movie Rating`, `Votes`, `MetaScore`, `Gross`, `Certification`) kullanarak filmlerin birincil türlerini (`Primary_Genre`) tahmin eden makine öğrenmesi modelleri geliştirmeyi ve performanslarını kıyaslamayı amaçlamaktadır.

Proje kapsamında **K-Nearest Neighbors (KNN)**, **Decision Tree (Karar Ağacı)** ve **Random Forest (Rastgele Orman)** algoritmaları eğitilmiş ve çeşitli sınıflandırma metrikleri ile değerlendirilmiştir.

---

## Kullanılan Teknolojiler ve Kütüphaneler

* **Dil:** Python 3.x
* **Veri İşleme & Analiz:** `pandas`, `numpy`
* **Makine Öğrenmesi:** `scikit-learn`
* **Görselleştirme:** `matplotlib`, `seaborn`
* **Excel Okuma:** `xlrd`, `python-calamine`

---

## Veri Seti ve Ön İşleme (Preprocessing)

* **Veri Boyutu:** 5,674 film kaydı
* **Kategorik Düzenleme:** `Certification_Cleaned` sütunundaki `Unrated` değerleri `Not Rated` kategorisi altında birleştirildi.
* **Filtreleme:** Veri setinde temsil oranı düşük olan (örnek sayısı 20'den az) nadir film türleri elendi.
* **One-Hot Encoding:** Kategorik yaş sınırı (`Certification_Cleaned`) değişkeni 0 ve 1'lerden oluşan temsilcilere dönüştürüldü.
* **Ölçeklendirme:** Uzaklık tabanlı çalışan **KNN** algoritması için girdi özellikleri `StandardScaler` ile ölçeklendi.
* **Train-Test Ayrımı:** Verinin %80'i eğitim, %20'si test seti olarak ayrıldı (`stratify=y` kullanılarak tür dağılımlarının dengesi korundu).

---

## Kurulum ve Çalıştırma

```bash
git clone [https://github.com/ozebrarsumeyye/film-siniflandirma-projesi.git](https://github.com/ozebrarsumeyye/film-siniflandirma-projesi.git)
cd film-siniflandirma-projesi
pip install -r requirements.txt
python main.py
```
