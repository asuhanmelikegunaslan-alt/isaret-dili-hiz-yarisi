# -*- coding: utf-8 -*-
"""
ADIM 1 - VERİ TOPLAMA
Her harf için kameraya işaret yapıp örnek kaydedersiniz.

Kullanım:
  - Klavyede bir harfe basın (örn. a)  -> 2 sn hazırlık, sonra 150 örnek kaydedilir
  - Kayıt sırasında elinizi hafifçe oynatın, yaklaştırıp uzaklaştırın
  - ESC  -> çıkış
Veriler veri.csv dosyasına EKLENİR (eskiler silinmez).
"""
import csv
import os
import time
from collections import Counter

import cv2

from ortak import (ElTakipci, ozellik_cikar, ciz, yazi, kamera_ac, VERI_DOSYASI)

ORNEK_SAYISI = 150      # her basışta kaç örnek kaydedilsin
HAZIRLIK_SURESI = 2.0   # kayıttan önce kaç saniye beklensin


def mevcut_sayilar():
    sayac = Counter()
    if os.path.exists(VERI_DOSYASI):
        with open(VERI_DOSYASI, newline="") as f:
            for satir in csv.reader(f):
                if satir:
                    sayac[satir[0]] += 1
    return sayac


def main():
    sayac = mevcut_sayilar()
    kamera = kamera_ac()
    takipci = ElTakipci()
    dosya = open(VERI_DOSYASI, "a", newline="")
    yazici = csv.writer(dosya)

    aktif_harf, kalan, baslama_zamani = None, 0, 0.0
    try:
        while True:
            ok, kare = kamera.read()
            if not ok:
                break
            kare = cv2.flip(kare, 1)            # ayna görüntüsü
            eller = takipci.bul(kare)
            ciz(kare, eller)

            if aktif_harf:
                bekleme = baslama_zamani - time.time()
                if bekleme > 0:
                    yazi(kare, f"{aktif_harf} hazirlan: {bekleme:.1f}", (20, 80), 1.5, (0, 255, 255), 3)
                elif eller:
                    satir = [aktif_harf] + [f"{v:.5f}" for v in ozellik_cikar(eller)]
                    yazici.writerow(satir)
                    sayac[aktif_harf] += 1
                    kalan -= 1
                    yazi(kare, f"KAYIT {aktif_harf}: kalan {kalan}", (20, 80), 1.2, (0, 0, 255), 3)
                    if kalan <= 0:
                        aktif_harf = None
                        dosya.flush()
                else:
                    yazi(kare, "El gorunmuyor!", (20, 80), 1.2, (0, 0, 255), 3)
            else:
                yazi(kare, "Harfe bas = kaydet | ESC = cikis", (20, 40), 0.8)

            ozet = "  ".join(f"{h}:{n}" for h, n in sorted(sayac.items()))
            yazi(kare, ozet[:70], (20, kare.shape[0] - 20), 0.6, (200, 255, 200), 1)

            cv2.imshow("Adim 1 - Veri Toplama", kare)
            tus = cv2.waitKey(1) & 0xFF
            if tus == 27:                       # ESC
                break
            if aktif_harf is None and ord("a") <= tus <= ord("z"):
                aktif_harf = chr(tus).upper()
                kalan = ORNEK_SAYISI
                baslama_zamani = time.time() + HAZIRLIK_SURESI
    finally:
        # Spyder'da kamera kilitli kalmasın diye her durumda kapatıyoruz
        dosya.close()
        takipci.kapat()
        kamera.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    print("Toplam örnek sayıları:", dict(sorted(sayac.items())))


if __name__ == "__main__":
    main()
