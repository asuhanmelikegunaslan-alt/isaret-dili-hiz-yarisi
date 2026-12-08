# -*- coding: utf-8 -*-
"""
ADIM 2 - MODEL EĞİTİMİ
veri.csv'deki örneklerle iki model eğitir (KNN ve MLP), karşılaştırır,
daha başarılı olanı harf_modeli.joblib olarak kaydeder.
Kamera gerekmez. Spyder'da çalıştırıp sonuçları konsolda okuyun.
"""
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ortak import VERI_DOSYASI, SINIFLANDIRICI


def main():
    veri = pd.read_csv(VERI_DOSYASI, header=None)
    y = veri.iloc[:, 0].astype(str)          # 1. sütun: harf (etiket)
    X = veri.iloc[:, 1:].values              # kalan 126 sütun: öznitelikler

    print("Harf başına örnek sayısı:")
    print(y.value_counts().sort_index().to_string(), "\n")
    if y.nunique() < 2:
        raise SystemExit("En az 2 farklı harf için veri toplamalısınız (Adım 1).")

    # Verinin %80'i ile eğit, %20'si ile sına
    X_egitim, X_test, y_egitim, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    modeller = {
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "MLP (sinir agi)": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1000,
                          early_stopping=True, random_state=42)),
    }

    en_iyi_ad, en_iyi_model, en_iyi_skor = None, None, -1
    for ad, model in modeller.items():
        model.fit(X_egitim, y_egitim)
        skor = accuracy_score(y_test, model.predict(X_test))
        print(f"{ad:18s} doğruluk: %{skor * 100:.1f}")
        if skor > en_iyi_skor:
            en_iyi_ad, en_iyi_model, en_iyi_skor = ad, model, skor

    print(f"\nSeçilen model: {en_iyi_ad}\n")
    tahmin = en_iyi_model.predict(X_test)
    print(classification_report(y_test, tahmin, zero_division=0))

    etiketler = sorted(y.unique())
    print("Karışıklık matrisi (satır = gerçek, sütun = tahmin):")
    print(pd.DataFrame(confusion_matrix(y_test, tahmin, labels=etiketler),
                       index=etiketler, columns=etiketler).to_string())

    # Son model tüm veriyle yeniden eğitilir ve kaydedilir
    en_iyi_model.fit(X, y)
    joblib.dump(en_iyi_model, SINIFLANDIRICI)
    print("\nModel kaydedildi:", SINIFLANDIRICI)


if __name__ == "__main__":
    main()
