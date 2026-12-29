# Endüstriyel Anomali Tespit Sistemi

Fabrika makinelerinin normal çalışmasını öğrenen ve olası arızaları yakalayan, Autoencoder tabanlı bir derin öğrenme sistemi. Model yalnızca normal kayıtlarla eğitilir. Öğrendiği düzene uymayan bir kaydı iyi yeniden oluşturamaz; hata eşiği aşınca kayıt **anomali** sayılır.

## Çalıştırma

```bash
pip install -r requirements.txt
python veri_olustur.py        # factory_dataset.csv
python train.py               # eğitim, results.csv, grafikler, model
python sistem_testleri.py     # sistem doğrulama testleri
python predict.py             # eğitim yapmadan örnek tahmin
python predict.py --deger 95 0.8 3.5 1400 20 12
python predict.py --dogrula   # kaydetme öncesi / sonrası karşılaştırma
```

`--deger` sırası: Temperature, Vibration, Pressure, Motor_RPM, Current, Working_Hours. Python 3.13 ile denendi.

## Veri seti

Toplam 1.650 kayıt: 1.500 normal, 150 anomalili. Veri sentetiktir. Normal kayıtlarda sensörler birbiriyle ilişkilidir (yük artınca devir, akım, sıcaklık ve titreşim artar) ve her değer ödevde verilen aralıktadır.

| Arıza senaryosu | Kayıt | Belirtisi |
|---|---|---|
| Aşırı ısınma | 40 | Sıcaklık 68-105, akım 14-24 |
| Rulman arızası | 40 | Titreşim 1,6-4,5 ve ek ısınma |
| Basınç kaçağı | 35 | Basınç 0,2-1,8 |
| Motor zorlanması | 35 | Değerler tek tek normal aralıkta, ama düşük devirde yüksek akım var |

Bakım notları ve arşiv görevleri kayıtlara rastgele dağıtılmıştır. Senaryo adları `ariza_senaryolari.csv` dosyasındadır, modele verilmez.

## Ön işleme

| Küme | Kayıt | İçerik |
|---|---|---|
| Eğitim | 1.050 | Normallerin %70'i |
| Doğrulama | 150 | Normallerin %10'u |
| Test | 450 | Normallerin %20'si (300) + 150 anomali |

`StandardScaler` yalnızca eğitim verisine uydurulmuştur. Eğitimde girdi `(1050, 6)`, hedef de `(1050, 6)` boyutundadır; hedef girdinin kendisidir.

## Mimari

`6 → 64 → 32 → 16 → 3 → 16 → 32 → 64 → 6`

- **Giriş ve çıkış 6 nöron:** altı sensör var ve model aynı altı değeri geri üretiyor.
- **Ara katmanlar ReLU, bottleneck ve çıkış linear:** ölçeklenmiş değerler negatif olabilir ve 1'i aşabilir; ReLU, sigmoid veya softmax çıkış bunları üretemezdi.

Parametre sayısı = girdi × nöron + bias:

| Katman | Hesap | Parametre |
|---|---|---|
| Dense 64 | 6×64 + 64 | 448 |
| Dense 32 | 64×32 + 32 | 2.080 |
| Dense 16 | 32×16 + 16 | 528 |
| Bottleneck 3 | 16×3 + 3 | 51 |
| Dense 16 | 3×16 + 16 | 64 |
| Dense 32 | 16×32 + 32 | 544 |
| Dense 64 | 32×64 + 64 | 2.112 |
| Çıkış 6 | 64×6 + 6 | 390 |
| **Toplam** | | **6.217** |

`model.summary()` da 6.217 veriyor ([çıktı](outputs/model_summary.txt)).

## Deney sonuçları

Üç model aynı başlangıç ağırlıkları ve aynı veriyle eğitildi: Adam, öğrenme oranı 0,001, 20 epoch, batch 32. Huber için delta = 1,0.

| | Model A (MSE) | Model B (MAE) | Model C (Huber) |
|---|---|---|---|
| Accuracy | **0,9733** | 0,9622 | 0,9533 |
| Precision | **0,9423** | 0,9080 | 0,8909 |
| Recall | 0,9800 | **0,9867** | 0,9800 |
| F1-Score | **0,9608** | 0,9457 | 0,9333 |
| Test MSE | 1,3660 | 1,3704 | 1,3627 |
| Test MAE | 0,5307 | 0,5118 | 0,5249 |
| Doğrulama hatası (ortak MSE) | 0,0118 | 0,0115 | **0,0112** |
| Eşik (95. yüzdelik) | 0,0315 | 0,0298 | 0,0278 |
| Eğitim süresi (sn) | 2,80 | 2,77 | 2,95 |
| Son eğitim kaybı | 0,0106 | 0,0798 | 0,0052 |
| Son doğrulama kaybı | 0,0118 | 0,0810 | 0,0056 |

Son iki satır her modelin kendi kaybıdır, modeller arasında karşılaştırılmaz. Test MSE anomalileri de içerdiği için yüksektir; yalnızca normal test kayıtlarında yaklaşık 0,011'dir. Süreler bilgisayara göre değişir. Bütün sayılar [results.csv](results.csv) dosyasındadır.

![Kayıp eğrileri](grafikler/kayip_egrileri.png)
![Confusion matrix](grafikler/confusion_matrix.png)
![Model karşılaştırması](grafikler/model_karsilastirma.png)
![Hata dağılımı](grafikler/hata_dagilimi.png)

**Kayıp fonksiyonunun etkisi:** Üç model de ısınma, rulman ve motor zorlanması arızalarının tamamını yakaladı. Kaçanların hepsi basınç kaçağı: A ve C üç, B iki kayıt kaçırdı. Asıl fark yanlış alarmda: 300 normal kayıttan A 9, B 15, C 18 tanesine yanlış alarm verdi. Fark birkaç kayıttan geldiği ve tek bir tohumla çalışıldığı için "MSE her zaman daha iyidir" denemez.

## Sistem doğrulama testleri

| Test | Sonuç |
|---|---|
| Normal çalışma değerleri | NORMAL |
| Aşırı sıcaklık (95) | ANOMALİ |
| Yüksek titreşim (4,0) | ANOMALİ |
| Negatif motor devri | Hata: Motor_RPM negatif olamaz |
| Eksik sensör bilgisi | Hata: Eksik sensör bilgisi: Pressure |
| Sayısal alana metin | Hata: Temperature sayısal olmalı |
| Tüm sensörler sıfır | ANOMALİ + sensör bağlantısı uyarısı |
| Sensörleri aynı, notları farklı iki makine | İkisi de NORMAL, hata aynı (0,000384) |

Son testte fark yoktur, çünkü bakım ve arşiv metinleri modele hiç verilmez.

## Kaydetme ve yeniden yükleme

Seçim, doğrulama kümesindeki ortak yeniden oluşturma hatasına göre yapıldı: en düşük hata **Model C (Huber)**. Model, ölçekleyici ve eşik kaydedildi. Ayrı bir çalıştırmada yeniden yüklenen model, 450 test kaydının hepsinde aynı etiketi verdi; en büyük hata farkı 10⁻⁶'nın altındadır.

## Teknik sorular

**1. Bottleneck katmanının görevi nedir?**
Altı sensör değerini üç sayıya sıkıştırır. Model girdiyi olduğu gibi kopyalayamaz, sensörler arasındaki normal ilişkiyi öğrenmek zorunda kalır. Bu ilişkiye uymayan kayıtta hata büyür.

**2. MSE, MAE ve Huber Loss arasındaki fark nedir?**
MSE hatanın karesini alır, büyük hataları çok cezalandırır. MAE mutlak değerini alır, uç değerlere daha dayanıklıdır. Huber, hata delta'dan küçükken MSE gibi, büyükken MAE gibi davranır.

**3. Hangi kayıp fonksiyonu daha başarılı oldu?**
Ölçüte göre değişti. Doğrulama hatası en düşük olan Huber'di (0,0112) ve ödevin kuralına göre o kaydedildi. Testteki anomali yakalama başarısında ise MSE öndeydi (F1 0,9608; Huber 0,9333). Test sonucuna bakıp seçimi değiştirmedik, çünkü o zaman test verisi seçimde kullanılmış olurdu.

**4. Üç modelin toplam iterasyon sayısı kaçtır?**
1.050 / 32 = 32,8 → epoch başına 33 adım. 33 × 20 = 660, üç model için **1.980**. Optimizer sayaçları da aynı sayıyı gösterdi.

**5. Hangi sütunlar model dışında bırakıldı? Neden?**

| Sütun | Neden |
|---|---|
| Record_ID | Sıra numarası, makinenin durumunu anlatmaz |
| Machine_ID | Kimlik bilgisi; model arızayı değil makineyi ezberleyebilir |
| Is_Anomaly | Cevabın kendisi; yalnızca ayırma ve değerlendirmede kullanıldı |
| Maintenance_Note | Serbest metin, sensör ölçümü değil |
| Archived_Task | Başka projelerin eski kayıtları |

**6. Arşivdeki hangi teknik gereksinimler bu projeye uygun değil?**

| Kayıt | Neden uygun değil |
|---|---|
| A-102 | Yorum sınıflandıran üç sınıflı NLP modeli; burada metin değil sensör verisi var |
| A-104 | Personel takip arayüzü; başka bir yazılım |
| A-105 | İki nöron, Softmax, Categorical Crossentropy ve 100 epoch bir sınıflandırma ayarı; burada çıkış altı nöron ve 20 epoch |
| A-106 | Satış tahmini; müşteri verisi gerektirir |
| A-108 | Yemek menüsü; projeyle ilgisi yok |

A-101, A-103 ve A-107 makine durumuyla ilgili notlardır ama teknik gereksinim değildir; onlar da modele verilmedi.

**7. Eşik yükseltilirse ne olur?**
Yanlış alarm azalır, kaçan arıza artabilir. Kaydedilen modelde:

| Eşik yüzdeliği | Eşik | Yanlış alarm | Kaçan arıza |
|---|---|---|---|
| 80 | 0,0172 | 56 | 1 |
| 95 (kullanılan) | 0,0278 | 18 | 3 |
| 99 | 0,0398 | 3 | 4 |

Bu tablo yalnızca davranışı göstermek içindir, eşik seçiminde kullanılmadı.

## Sınırlılıklar

Veri sentetiktir, gerçek fabrikada başarı farklı olabilir. Eşiğin hemen altında kalan hafif basınç kaçakları kaçabiliyor.
