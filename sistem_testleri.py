"""Bölüm 9: sekiz sistem doğrulama testi. Beklenen sonuç çıkmazsa hata koduyla biter."""
import pandas as pd
from predict import AnomaliTespit, GecersizGirdi

s = AnomaliTespit()
N = dict(Temperature=50, Vibration=0.8, Pressure=3.5, Motor_RPM=1400, Current=10, Working_Hours=12)
eksik = {k: v for k, v in N.items() if k != "Pressure"}
TESTLER = [
    ("Normal çalışma değerleri", N, "NORMAL"),
    ("Aşırı sıcaklık", {**N, "Temperature": 95}, "ANOMALİ"),
    ("Yüksek titreşim", {**N, "Vibration": 4.0}, "ANOMALİ"),
    ("Negatif motor devri", {**N, "Motor_RPM": -500}, "GEÇERSİZ"),
    ("Eksik sensör bilgisi", eksik, "GEÇERSİZ"),
    ("Sayısal alana metin", {**N, "Temperature": "çok sıcak"}, "GEÇERSİZ"),
    ("Tüm sensörler sıfır", dict.fromkeys(N, 0), "ANOMALİ"),
    ("Aynı sensör, not A-103", {**N, "Machine_ID": "M-01", "Maintenance_Note": "A-103: Makine sıcaklığı normal.",
                                "Archived_Task": "A-102: NLP modeli"}, "NORMAL"),
    ("Aynı sensör, not A-107", {**N, "Machine_ID": "M-02", "Maintenance_Note": "A-107: Olağan dışı artış.",
                                "Archived_Task": "A-108: Yemek menüsü"}, "NORMAL"),
]
satir = []
for ad, k, beklenen in TESTLER:
    try:
        r = s.tahmin(k)
        durum, h, mesaj = r["durum"], round(r["hata"], 6), r.get("uyari", "")
    except GecersizGirdi as e:
        durum, h, mesaj = "GEÇERSİZ", None, str(e)
    satir.append(dict(Test=ad, Beklenen=beklenen, Sonuc=durum, Hata=h, Mesaj=mesaj, Gecti=durum == beklenen))
t = pd.DataFrame(satir)
t.to_csv("outputs/sistem_testleri.csv", index=False, encoding="utf-8-sig")
print(t.to_string())
assert t.Gecti.all(), "Beklenmeyen sonuç var"
assert t.Hata.iloc[-1] == t.Hata.iloc[-2], "Bakım notu tahmini etkiledi"
print("Bütün testler geçti; bakım/arşiv metni tahmini değiştirmedi.")
