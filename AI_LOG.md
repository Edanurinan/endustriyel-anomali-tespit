# Yapay Zekâ Kullanım Kaydı

## Kullanılan araç ve kapsamı

Claude (Anthropic) kullanıldı. Veri üretimi, eğitim, tahmin ve test kodları ile README yapay zekâ yardımıyla hazırlandı. README'deki sayılar gerçek çalışma çıktılarıdır (`results.csv`, `outputs/`).

## Kapsamla ilgili kararlar

- Arşivdeki A-102, A-104, A-105, A-106 ve A-108 kayıtları başka projelere ait olduğu için uygulanmadı. Yalnızca veri setinde metin olarak yer alıyorlar.
- Model yalnızca altı sensör sütunuyla eğitildi. Kimlik, etiket ve metin sütunları modele verilmedi.

## Dikkat edilen sorunlar ve çözümleri

| Sorun | Çözüm |
|---|---|
| MSE, MAE ve Huber kayıpları farklı ölçeklerde, doğrudan karşılaştırılamaz | Üç modelde de ortak hata (kayıt başına MSE) kullanıldı |
| İlk eğitilen modelin süresi TensorFlow'un açılışı yüzünden uzun çıkabilir | Ölçümden önce kısa bir ısınma eğitimi yapıldı |
| Bütün sensörlerin sıfır olması sayısal olarak geçerli bir giriş | Anomali olarak işaretleniyor ve sensör bağlantısı uyarısı veriliyor |
| Doğrulamada Huber, testte ise MSE daha iyi sonuç verdi | Test verisi seçimde kullanılmasın diye doğrulamaya göre Huber kaydedildi |
| Bazı hafif basınç kaçakları yakalanamıyor | Sonucu iyileştirmek için eşik değiştirilmedi, README'de belirtildi |

## Doğrulama yöntemleri

- Elle hesaplanan 6.217 parametre `count_params()` ile, 1.980 iterasyon optimizer sayaçlarıyla karşılaştırıldı.
- Ölçekleyici yalnızca eğitim verisine uyduruldu; eşik ve model seçimi yalnızca doğrulama verisiyle yapıldı.
- Repodaki kodlar yapay zekâ aracı tarafından ayrı bir ortamda baştan çalıştırıldı; eğitim süreleri dışında `results.csv` ile aynı sonuçlar elde edildi.
- `sistem_testleri.py` içindeki bütün testler geçti.
- `predict.py --dogrula` ile 450 test kaydında kaydetme öncesi ve sonrası etiketlerin aynı olduğu görüldü; en büyük hata farkı 10⁻⁶'nın altında.

## Yaptığım düzenlemeler

Yapay zekânın ürettiği kodda elle bir değişiklik yapmadım. Kodlar repoda üretildiği haliyle duruyor.
