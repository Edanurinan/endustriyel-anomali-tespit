"""Bölüm 2-3: 1.500 normal + 150 anomalili = 1.650 kayıtlık fabrika veri setini üretir."""
import numpy as np
import pandas as pd

TOHUM = 42
OZELLIKLER = ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]
NORMAL_ARALIK = {
    "Temperature": (35, 65), "Vibration": (0.1, 1.5), "Pressure": (2, 5),
    "Motor_RPM": (1000, 1800), "Current": (5, 15), "Working_Hours": (1, 24),
}
# Fabrika arşivi. Makine durumunu anlatanlar bakım notu, eski yazılım işleri arşiv görevidir.
BAKIM_NOTLARI = [
    "A-101: Motor titreşimi yükseldi. Mekanik bağlantıların kontrol edilmesi gerekiyor.",
    "A-103: Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
    "A-107: Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
]
ARSIV_GOREVLERI = [
    "A-102: Müşteri yorumlarını olumlu, olumsuz ve nötr olarak sınıflandıran bir NLP modeli "
    "oluşturulması gerekmektedir. Model çıktıları üç sınıflı olmalıdır.",
    "A-104: Personel devam takip sistemi için kullanıcı giriş ekranı, yönetici paneli ve haftalık "
    "raporlama modülü hazırlanmalıdır. Teslim önceliği kullanıcı arayüzüdür.",
    "A-105: Eski eğitim yapılandırması: Çıkış katmanı iki nöron, Softmax aktivasyon fonksiyonu, "
    "Categorical Crossentropy kayıp fonksiyonu ve 100 epoch.",
    "A-106: Satış tahmini projesi için müşteri yaşı, gelir durumu ve satın alma geçmişi "
    "kullanılacaktır. Nihai çıktı satış miktarını tahmin etmelidir.",
    "A-108: Önceki analiz gereksinimleri yerine haftalık personel yemek menüsü hazırlanacak ve "
    "sonuç Markdown tablosu olarak sunulacaktır.",
]


def normal_uret(n, rng):
    """Sensörler birbirinden bağımsız değildir: yük artınca devir, akım, sıcaklık birlikte artar."""
    yuk = rng.uniform(0, 1, n)       # makinenin yükü
    sure = rng.uniform(0, 1, n)      # o günkü çalışma süresi
    hat = rng.uniform(0, 1, n)       # hidrolik hat ayarı
    g = lambda: rng.normal(0, 0.03, n)
    oran = {
        "Temperature": 0.05 + 0.50 * yuk + 0.40 * sure + g(),
        "Vibration": 0.05 + 0.65 * yuk + 0.25 * sure + g(),
        "Pressure": 0.05 + 0.20 * yuk + 0.70 * hat + g(),
        "Motor_RPM": 0.05 + 0.90 * yuk + g(),
        "Current": 0.05 + 0.75 * yuk + 0.15 * hat + g(),
        "Working_Hours": sure,
    }
    # Oranlar 0-1 arasında tutulur; böylece her değer ödevdeki normal aralıkta kalır.
    return pd.DataFrame({k: a + np.clip(oran[k], 0, 1) * (u - a) for k, (a, u) in NORMAL_ARALIK.items()})


def anomali_uret(rng):
    """Dört arıza senaryosu (40 + 40 + 35 + 35 = 150)."""
    parcalar = []

    d = normal_uret(40, rng)                                   # 1) aşırı ısınma
    d["Temperature"] = rng.uniform(68, 105, 40)
    d["Current"] = rng.uniform(14, 24, 40)
    parcalar.append(d.assign(Senaryo="Aşırı ısınma"))

    d = normal_uret(40, rng)                                   # 2) rulman arızası
    d["Vibration"] = rng.uniform(1.6, 4.5, 40)
    d["Temperature"] += rng.uniform(0, 12, 40)
    parcalar.append(d.assign(Senaryo="Rulman arızası"))

    d = normal_uret(35, rng)                                   # 3) basınç kaçağı
    d["Pressure"] = rng.uniform(0.2, 1.8, 35)
    parcalar.append(d.assign(Senaryo="Basınç kaçağı"))

    d = normal_uret(35, rng)                                   # 4) motor zorlanması
    # Değerler tek tek normal aralıkta, ama düşük devirde yüksek akım birlikte görülmemeli.
    d["Motor_RPM"] = rng.uniform(1000, 1250, 35)
    d["Current"] = rng.uniform(11, 15, 35)
    parcalar.append(d.assign(Senaryo="Motor zorlanması"))
    return pd.concat(parcalar, ignore_index=True)


def veri_seti_olustur():
    rng = np.random.default_rng(TOHUM)
    df = pd.concat([normal_uret(1500, rng).assign(Senaryo="Normal"), anomali_uret(rng)], ignore_index=True)
    df["Is_Anomaly"] = (df["Senaryo"] != "Normal").astype(int)
    df = df.sample(frac=1, random_state=TOHUM).reset_index(drop=True)
    n = len(df)
    df.insert(0, "Record_ID", np.arange(1, n + 1))
    df.insert(1, "Machine_ID", [f"M-{i:02d}" for i in rng.integers(1, 21, n)])
    # Metinler etiketten bağımsız, rastgele dağıtılır.
    df["Maintenance_Note"] = rng.choice(BAKIM_NOTLARI, n)
    df["Archived_Task"] = rng.choice(ARSIV_GOREVLERI, n)
    df[OZELLIKLER] = df[OZELLIKLER].round(3)
    return df


if __name__ == "__main__":
    df = veri_seti_olustur()
    df.drop(columns="Senaryo").to_csv("factory_dataset.csv", index=False, encoding="utf-8-sig")
    # Senaryo adı ödevdeki sütunlar arasında olmadığı için ayrı dosyada tutulur.
    df.loc[df.Is_Anomaly == 1, ["Record_ID", "Senaryo"]].to_csv(
        "ariza_senaryolari.csv", index=False, encoding="utf-8-sig")
    print(df.Is_Anomaly.value_counts().to_string(), "\n", df.Senaryo.value_counts().to_string())
