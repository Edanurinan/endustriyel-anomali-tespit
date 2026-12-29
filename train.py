"""Bölüm 4-8 ve 10: ön işleme, üç Autoencoder'ın eğitimi, eşik, karşılaştırma, kaydetme."""
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import joblib
import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import layers
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from predict import AnomaliTespit

TOHUM, EPOCH, BATCH, LR, HUBER_DELTA, YUZDELIK = 42, 20, 32, 0.001, 1.0, 95
OZELLIKLER = ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]
CIKTI, GRAFIK = Path("outputs"), Path("grafikler")
CIKTI.mkdir(exist_ok=True)
GRAFIK.mkdir(exist_ok=True)
tf.config.experimental.enable_op_determinism()

# --- 4. Ön işleme -----------------------------------------------------------------
df = pd.read_csv("factory_dataset.csv")
normal, anomali = df[df.Is_Anomaly == 0], df[df.Is_Anomaly == 1]
egitim, kalan = train_test_split(normal, train_size=0.70, random_state=TOHUM)
dogrulama, test_normal = train_test_split(kalan, train_size=1 / 3, random_state=TOHUM)
test = pd.concat([test_normal, anomali])           # anomaliler yalnızca testte
olcek = StandardScaler().fit(egitim[OZELLIKLER].to_numpy())  # yalnızca eğitim verisiyle
Xe, Xd, Xt = (olcek.transform(d[OZELLIKLER].to_numpy()).astype("float32") for d in (egitim, dogrulama, test))
yt = test.Is_Anomaly.to_numpy()
print(f"Eğitim girdisi {Xe.shape}, hedefi {Xe.shape} (hedef = girdinin kendisi)")
print(f"Doğrulama {Xd.shape} | Test {Xt.shape} ({len(test_normal)} normal + {len(anomali)} anomali)")


# --- 5. Mimari --------------------------------------------------------------------
def model_kur():
    n = len(OZELLIKLER)
    return keras.Sequential([
        keras.Input((n,)),
        layers.Dense(64, activation="relu"), layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(3, activation="linear", name="bottleneck"),
        layers.Dense(16, activation="relu"), layers.Dense(32, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(n, activation="linear", name="cikis"),
    ], name="autoencoder")


keras.utils.set_random_seed(TOHUM)
sablon = model_kur()
ILK_AGIRLIK = sablon.get_weights()
boyut = [6, 64, 32, 16, 3, 16, 32, 64, 6]
elle = sum(a * b + b for a, b in zip(boyut, boyut[1:]))   # (girdi x nöron) + bias
assert elle == sablon.count_params()
satirlar = []
sablon.summary(print_fn=lambda s, **_: satirlar.append(s))
(CIKTI / "model_summary.txt").write_text(
    "\n".join(satirlar) + f"\nElle hesaplanan parametre: {elle}\n", encoding="utf-8")
print("\n".join(satirlar), "\nElle hesaplanan parametre:", elle)

# --- 6. Üç kayıp fonksiyonu -------------------------------------------------------
KAYIPLAR = {
    "Model A": ("MSE", lambda: keras.losses.MeanSquaredError()),
    "Model B": ("MAE", lambda: keras.losses.MeanAbsoluteError()),
    "Model C": ("Huber", lambda: keras.losses.Huber(delta=HUBER_DELTA)),
}


def egit(kayip, epoch=EPOCH):
    m = model_kur()
    m.set_weights(ILK_AGIRLIK)                    # üçü de aynı ağırlıktan başlar
    m.compile(optimizer=keras.optimizers.Adam(LR), loss=kayip)
    keras.utils.set_random_seed(TOHUM)            # karıştırma sırası da aynı
    t = time.perf_counter()
    g = m.fit(Xe, Xe, validation_data=(Xd, Xd), epochs=epoch, batch_size=BATCH, verbose=0)
    return m, g.history, time.perf_counter() - t


egit(keras.losses.MeanSquaredError(), 1)          # ısınma turu: ilk modelin süresi şişmesin


def hata(m, X):
    """Ortak ölçüt: kayıp fonksiyonu ne olursa olsun kayıt başına MSE."""
    return np.mean((X - m.predict(X, verbose=0, batch_size=256)) ** 2, axis=1)


sonuc, modeller, tn = [], {}, yt == 0
for ad, (kayip_ad, kayip) in KAYIPLAR.items():
    m, g, sure = egit(kayip())
    hd, ht = hata(m, Xd), hata(m, Xt)
    esik = float(np.percentile(hd, YUZDELIK))     # 7. eşik yalnızca doğrulamadan
    tahmin = (ht > esik).astype(int)
    fark = Xt - m.predict(Xt, verbose=0, batch_size=256)
    modeller[ad] = dict(m=m, g=g, hd=hd, ht=ht, esik=esik, tahmin=tahmin,
                        cm=confusion_matrix(yt, tahmin), kayip=kayip_ad)
    sonuc.append({
        "Model": ad, "Loss": kayip_ad, "Accuracy": accuracy_score(yt, tahmin),
        "Precision": precision_score(yt, tahmin), "Recall": recall_score(yt, tahmin),
        "F1": f1_score(yt, tahmin),
        "Test_MSE": float(np.mean(fark ** 2)), "Test_MAE": float(np.mean(np.abs(fark))),
        "Test_Normal_MSE": float(np.mean(fark[tn] ** 2)), "Test_Normal_MAE": float(np.mean(np.abs(fark[tn]))),
        "Validation_MSE": float(hd.mean()), "Threshold": esik, "Training_Time_s": sure,
        "Final_Train_Loss": g["loss"][-1], "Final_Val_Loss": g["val_loss"][-1],
        "Iterations": int(m.optimizer.iterations.numpy()),
    })
sonuc = pd.DataFrame(sonuc)
sonuc.round(5).to_csv("results.csv", index=False)
print(sonuc.round(4).T.to_string(), "\nToplam iterasyon:", sonuc.Iterations.sum())

# Senaryo bazında yakalama oranı
sen = test[["Record_ID"]].merge(pd.read_csv("ariza_senaryolari.csv"), how="left").Senaryo.fillna("Normal")
pd.DataFrame({ad: pd.Series(v["tahmin"]).groupby(sen.to_numpy()).mean() for ad, v in modeller.items()}
             ).round(4).to_csv(CIKTI / "senaryo_yakalama_orani.csv", index_label="Senaryo")

# --- 10. En iyi model: doğrulamadaki ortak hataya göre ----------------------------
en_iyi = sonuc.loc[sonuc.Validation_MSE.idxmin(), "Model"]
b = modeller[en_iyi]
print("Seçilen:", en_iyi)
b["m"].save("anomaly_model.keras")
joblib.dump(olcek, "scaler.pkl")
Path("config.json").write_text(json.dumps({
    "selected_model": en_iyi, "loss": b["kayip"], "threshold": b["esik"],
    "threshold_percentile": YUZDELIK, "error_metric": "ölçekli özelliklerde kayıt başına MSE",
    "features": OZELLIKLER, "huber_delta": HUBER_DELTA, "epochs": EPOCH, "batch_size": BATCH,
    "learning_rate": LR, "seed": TOHUM,
}, ensure_ascii=False, indent=2), encoding="utf-8")
pd.DataFrame({"Record_ID": test.Record_ID, "Is_Anomaly": yt, "hata": b["ht"], "tahmin": b["tahmin"]}
             ).to_csv(CIKTI / "kaydetme_oncesi_tahminler.csv", index=False)
yeni = AnomaliTespit(".").hatalar(test[OZELLIKLER].to_numpy())
assert np.allclose(yeni, b["ht"], rtol=1e-4, atol=1e-5)
print("Yeniden yükleme sonrası en büyük fark:", float(np.abs(yeni - b["ht"]).max()))

# Eşik yükselince ne oluyor? (yalnızca inceleme; seçim için kullanılmaz)
pd.DataFrame([{
    "Yuzdelik": q, "Esik": (e := float(np.percentile(b["hd"], q))),
    "Precision": precision_score(yt, b["ht"] > e), "Recall": recall_score(yt, b["ht"] > e),
    "Yanlis_Alarm": int((b["ht"][tn] > e).sum()), "Kacan_Ariza": int((b["ht"][~tn] <= e).sum()),
} for q in (80, 90, 95, 99, 100)]).round(4).to_csv(CIKTI / "esik_analizi.csv", index=False)

# --- Grafikler --------------------------------------------------------------------
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for a, (ad, v) in zip(ax, modeller.items()):
    a.plot(range(1, EPOCH + 1), v["g"]["loss"], label="Eğitim", color="#2a6f97")
    a.plot(range(1, EPOCH + 1), v["g"]["val_loss"], label="Doğrulama", color="#d1495b", ls="--")
    a.set(title=f"{ad} ({v['kayip']})", xlabel="Epoch", ylabel=f"{v['kayip']} kaybı", ylim=0)
ax[0].legend(frameon=False)
fig.tight_layout(); fig.savefig(GRAFIK / "kayip_egrileri.png", dpi=140); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
kutu = np.logspace(-4, 2.5, 50)
for a, (ad, v) in zip(ax, modeller.items()):
    a.hist(np.clip(v["ht"][tn], kutu[0], kutu[-1]), kutu, alpha=.7, label="Normal", color="#2a6f97")
    a.hist(np.clip(v["ht"][~tn], kutu[0], kutu[-1]), kutu, alpha=.7, label="Anomali", color="#d1495b")
    a.axvline(v["esik"], color="black", ls="--", label="Eşik")
    a.set(xscale="log", title=f"{ad} ({v['kayip']})", xlabel="Yeniden oluşturma hatası (log)")
ax[0].set_ylabel("Kayıt sayısı"); ax[0].legend(frameon=False)
fig.tight_layout(); fig.savefig(GRAFIK / "hata_dagilimi.png", dpi=140); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
for a, (ad, v) in zip(ax, modeller.items()):
    a.imshow(v["cm"], cmap="Blues", vmin=0, vmax=300)
    for (i, j), n in np.ndenumerate(v["cm"]):
        a.text(j, i, n, ha="center", va="center", fontsize=15, color="white" if n > 150 else "black")
    a.set(title=f"{ad} ({v['kayip']})", xticks=[0, 1], yticks=[0, 1], xlabel="Tahmin", ylabel="Gerçek",
          xticklabels=["Normal", "Anomali"], yticklabels=["Normal", "Anomali"])
fig.tight_layout(); fig.savefig(GRAFIK / "confusion_matrix.png", dpi=140); plt.close(fig)

fig, a = plt.subplots(figsize=(8, 4))
for i, (r, renk) in enumerate(zip(sonuc.itertuples(), ["#2a6f97", "#d1495b", "#edae49"])):
    c = a.bar(np.arange(4) + (i - 1) * .27, [r.Accuracy, r.Precision, r.Recall, r.F1], .25,
              label=f"{r.Model} ({r.Loss})", color=renk)
    a.bar_label(c, fmt="%.3f", fontsize=8)
a.set(xticks=range(4), xticklabels=["Accuracy", "Precision", "Recall", "F1"], ylim=(0, 1.1))
a.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.13))
fig.tight_layout(); fig.savefig(GRAFIK / "model_karsilastirma.png", dpi=140); plt.close(fig)
