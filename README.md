# Pirinç Türü Sınıflandırma Projesi

> CNN (Evrişimli Sinir Ağı) Tabanlı Görüntü Sınıflandırma


## 1. PROJE KONUSU

### 1.1. Proje Konusu Seçilme Gerekçesi

Pirinç dünya nüfusunun büyük çoğunluğunun besin kaynağıdır. Farklı pirinç taneleri farklı pişme süresine, besin değerlerine ve fiyat etiketine sahiptir. Bu pirinç türlerini sınıflandırmada kullanılan yöntemlerde **zaman kaybı**, **maliyet** ve **hata oranları** sıkıntı çıkarır. Bu nedenle yapay zekanın bu alanda kullanılması pozitif sonuçlar doğurur.

### 1.2. Daha Önce İlgili Alanda Çalışmalar

| Çalışma | Açıklama | Doğruluk Oranı |
|---------|----------|----------------|
| **Türkiye Araştırması [1]** | 5 farklı pirinç türünden 3.600 görüntü ile eğitim | **%95** |
| **Uluslararası Araştırma [2]** | 6 farklı pirinç türünde kalite ve büyüklük tespiti | **%97** |

### 1.3. İlgili Alanın Önemi

Pirinç türünün yapay zekalı sistemlerle sınıflandırılması ekonomik olarak büyük önem arz eder:

-  **Sahteciliğin Tespiti** - Düşük kaliteli veya yanlış etiketli ürünlerin belirlenmesi
-  **Ürün İzlenebilirliği** - Tedarik zincirinde kalite kontrolü
-  **Maliyet Tasarrufu** - Manuel sınıflandırma ihtiyacının azaltılması
-  **Hız ve Verimlilik** - Büyük miktarlarda hızlı sınıflandırma

---

## 2. VERİ SETİNİN BELİRLENMESİ

Veri seti **5 farklı pirinç türünde** her birinde **15.000 pirinç resmi** olmak üzere toplamda **75.000 pirinç resmi** içermektedir [3].

| Özellik | Değer |
|---------|-------|
| **Toplam Görüntü** | 75.000 |
| **Sınıf Sayısı** | 5 |
| **Sınıf Başına Görüntü** | 15.000 |

### Pirinç Türleri

| # | Tür | Görüntü Sayısı |
|---|-----|----------------|
| 1 | **Arborio** | 15.000 |
| 2 | **Basmati** | 15.000 |
| 3 | **Ipsala** | 15.000 |
| 4 | **Jasmine** | 15.000 |
| 5 | **Karacadag** | 15.000 |

### Veri Seti Tercih Nedenleri

-  **Akademik Güvenilirlik** - Araştırmalarda kullanılması
-  **Görüntü Kalitesi** - Net ve yüksek çözünürlüklü resimler
-  **Temizlik** - Model açısından anlaşılır veriler
-  **Dengeli Dağılım** - Her sınıfta eşit sayıda örnek

---

## 3. UYGULANACAK YÖNTEM/ALGORİTMA SEÇİM GEREKÇESİ

### 3.1. Seçilen Mimari

Bu projede sınıflandırma için **CNN (Convolutional Neural Network)** mimarisi kullanılmıştır.

#### CNN Tercih Nedenleri

| Özellik | Açıklama |
|---------|----------|
| **Şeffaflık** | Eğitim sürecinin tamamen görünür olması |
| **Kontrol** | Tüm parametrelerin geliştirici tarafından yönetilmesi |
| **Özelleştirme** | Probleme özel tasarlanabilme imkanı |
| **Bağımsızlık** | Harici modellere bağımlılık olmaması |

### 3.2. Diğer Yöntemler ve Karşılaştırması

Piyasada farklı sınıflandırma yöntemleri bulunmaktadır:

#### Klasik Makine Öğrenmesi Yöntemleri

| Yöntem | Avantaj | Dezavantaj |
|--------|---------|------------|
| **SVM** | Hızlı eğitim | Özellik mühendisliği gerektirir |
| **KNN** | Basit uygulama | Büyük veri setlerinde yavaş |
| **Random Forest** | Yorumlanabilirlik | Görüntü verilerinde sınırlı performans |

#### Derin Öğrenme Yöntemleri

| Yöntem | Avantaj | Dezavantaj |
|--------|---------|------------|
| **Transfer Learning (ResNet, VGG)** | Yüksek doğruluk | Büyük model boyutu, sınırlı kontrol |
| **Özel CNN ** | Tam kontrol, küçük boyut | Daha fazla tasarım çabası |

#### Neden Özel CNN?

Transfer learning tabanlı modeller yüksek doğruluk oranları sunmaktadır. Fakat problemin boyutuna baktığımızda **kendi yazdığımız CNN'in de yüksek doğruluk oranları vermesi** sebebiyle bu yol tercih edilmiştir. CNN kullanımı **tam kontrol** ve **bağımsızlık** sağlaması sebebiyle olumlu olmuştur.

---

## 4. Model Eğitimi & Model Değerlendirilmesi

### 4.1. Model Eğitimi

#### Eğitim Parametreleri

| Parametre | Değer |
|-----------|-------|
| **Epoch Sayısı** | 15 |
| **Batch Size** | 64 |
| **Optimizer** | Adam |
| **Learning Rate** | 0.001 |
| **Loss Function** | CrossEntropyLoss |
| **Eğitim/Doğrulama Oranı** | 80% / 20% |

#### Eğitim Süreci

- Eğitim sırasında **en başarılı model** kaydedilmiştir
- Eğitimin sonunda model kullanılarak rastgele tahminlerde bulunulmuştur
- Hata oranı ve modelin skoru belirlenmiştir

### 4.2. Model Değerlendirmesi

#### Performans Metrikleri

| Metrik | Değer |
|--------|-------|
| **F1-Score** | **%99.87** |
| **Precision** | ~%99.9 |
| **Recall** | ~%99.9 |
| **Accuracy** | ~%99.9 |

#### Sonuç

Elde edilen sonuçlara göre model pirinçleri sınıflandırmada **yüksek başarı** göstermektedir. Model **bütün pirinç sınıflarında** ayrı olarak **tutarlı performans** göstermektedir.

---

##  Kullanım

### Google Colab'da Eğitim

1. `colab_train.ipynb` dosyasını Google Colab'a yükleyin
2. Runtime > Change runtime type > **GPU** seçin
3. Veri setini yükleyin
4. Tüm hücreleri sırasıyla çalıştırın
5. Eğitilen modeli indirin

### Gradio Arayüzü

```bash
# Gerekli kütüphaneleri yükleyin
pip install -r requirements.txt

# Arayüzü başlatın
python serve.py
```

---

##  Kaynaklar

| # | Kaynak |
|---|--------|
| [1] | Türkiye'de yapılan pirinç sınıflandırma araştırması |
| [2] | Uluslararası pirinç kalite ve büyüklük tespiti çalışması |
| [3] | [Rice Image Dataset - Kaggle](https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset) |

---

##  Lisans

Bu proje eğitim amaçlı hazırlanmıştır.

---

<div align="center">

** Pirinç Türü Sınıflandırma Projesi **

*CNN ile Görüntü Tabanlı Sınıflandırma*

</div>

