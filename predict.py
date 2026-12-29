"""Bölüm 9-10: kaydedilmiş modeli yükler ve eğitim yapmadan tahmin üretir.

  python predict.py                      -> örnek tahminler
  python predict.py --csv dosya.csv      -> CSV'deki kayıtlar
  python predict.py --deger 50 0.8 3.5 1400 10 12
  python predict.py --dogrula            -> kaydetme öncesi tahminlerle karşılaştırır
"""
import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import joblib
import numpy as np
import pandas as pd

KLASOR = Path(__file__).resolve().parent


class GecersizGirdi(ValueError):
    """Sensör verisi modele verilemeyecek durumda."""


def girdi_dogrula(kayit, ozellikler):
    """Sensör değerlerini kontrol eder; metin/bakım alanlarını okumaz bile."""
    degerler = []
    for ad in ozellikler:
        v = kayit.get(ad)
        if v is None or (isinstance(v, str) and not v.strip()) or (isinstance(v, float) and math.isnan(v)):
            raise GecersizGirdi(f"Eksik sensör bilgisi: {ad}")
        try:
            if isinstance(v, (bool, np.bool_)):
                raise ValueError
            v = float(v)
        except (TypeError, ValueError):
            raise GecersizGirdi(f"{ad} sayısal olmalı, gelen değer: {v!r}") from None
        if not math.isfinite(v):
            raise GecersizGirdi(f"{ad} sonlu bir sayı olmalı")
        if v < 0 and ad != "Temperature":
            raise GecersizGirdi(f"{ad} negatif olamaz, gelen değer: {v:g}")
        degerler.append(v)
    return degerler


class AnomaliTespit:
    def __init__(self, klasor=KLASOR):
        import keras
        klasor = Path(klasor)
        self.ayar = json.loads((klasor / "config.json").read_text(encoding="utf-8"))
        self.ozellikler = self.ayar["features"]
        self.esik = self.ayar["threshold"]
        self.model = keras.models.load_model(klasor / "anomaly_model.keras")
        self.olcek = joblib.load(klasor / "scaler.pkl")

    def hatalar(self, X):
        """Her kayıt için yeniden oluşturma hatası (ölçekli özelliklerde MSE)."""
        Z = self.olcek.transform(np.asarray(X, dtype="float64")).astype("float32")
        return np.mean((Z - self.model.predict(Z, verbose=0, batch_size=256)) ** 2, axis=1)

    def tahmin(self, kayit):
        x = girdi_dogrula(kayit, self.ozellikler)
        hata = float(self.hatalar([x])[0])
        sonuc = {"durum": "ANOMALİ" if hata > self.esik else "NORMAL", "hata": hata, "esik": self.esik}
        if not any(x):
            sonuc["uyari"] = "Bütün sensörler sıfır: sensör bağlantısını kontrol edin."
        return sonuc


def dogrula(sistem):
    ref = pd.read_csv(KLASOR / "outputs" / "kaydetme_oncesi_tahminler.csv")
    df = pd.read_csv(KLASOR / "factory_dataset.csv").set_index("Record_ID").loc[ref.Record_ID]
    h = sistem.hatalar(df[sistem.ozellikler])
    fark = float(np.abs(h - ref.hata).max())
    ayni = bool(((h > sistem.esik).astype(int) == ref.tahmin.to_numpy()).all())
    print(f"{len(ref)} test kaydı | en büyük hata farkı: {fark:.2e} | etiketler aynı mı: {ayni}")
    return ayni and np.allclose(h, ref.hata, rtol=1e-4, atol=1e-5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv")
    p.add_argument("--deger", nargs=6)
    p.add_argument("--dogrula", action="store_true")
    a = p.parse_args()
    s = AnomaliTespit()
    if a.dogrula:
        ok = dogrula(s)
        print("EŞLEŞTİ" if ok else "EŞLEŞMEDİ")
        raise SystemExit(0 if ok else 1)
    if a.csv:
        kayitlar = pd.read_csv(a.csv).to_dict("records")
    elif a.deger:
        kayitlar = [dict(zip(s.ozellikler, a.deger))]
    else:
        kayitlar = [
            dict(zip(s.ozellikler, [50, 0.8, 3.5, 1400, 10, 12])),
            dict(zip(s.ozellikler, [95, 0.8, 3.5, 1400, 20, 12])),
        ]
    for i, k in enumerate(kayitlar, 1):
        try:
            r = s.tahmin(k)
            print(f"{i}: {r['durum']}  hata={r['hata']:.4f}  eşik={r['esik']:.4f}  {r.get('uyari', '')}")
        except GecersizGirdi as e:
            print(f"{i}: GEÇERSİZ GİRDİ - {e}")


if __name__ == "__main__":
    main()
