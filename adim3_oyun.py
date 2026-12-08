# -*- coding: utf-8 -*-
"""
ADIM 3 - OYUN: Parmak Alfabesi Hız Yarışı
Ekranda bir harf çıkar. Süre bitmeden o harfin işaretini yapıp
0.5 saniye sabit tutarsanız puan kazanırsınız.

Tuşlar:  BOŞLUK = başla / yeniden başla   ESC = çıkış
"""
import os
import random
import time

import cv2
import joblib
import numpy as np

from ortak import (ElTakipci, ozellik_cikar, ciz, yazi, kamera_ac,
                   SINIFLANDIRICI, KLASOR)

TUR_SURESI = 60        # bir oyun kaç saniye
HARF_SURESI = 6        # her harf için süre
TUTMA_SURESI = 0.5     # doğru işaret kaç saniye sabit tutulmalı
GUVEN_ESIGI = 0.6      # model en az %60 emin olmalı
REKOR_DOSYASI = os.path.join(KLASOR, "rekor.txt")


def rekor_oku():
    try:
        with open(REKOR_DOSYASI) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return 0


def rekor_yaz(puan):
    with open(REKOR_DOSYASI, "w") as f:
        f.write(str(puan))


def cubuk(kare, x, y, genislik, oran, renk):
    """İlerleme çubuğu çizer (oran 0..1)."""
    oran = float(np.clip(oran, 0, 1))
    cv2.rectangle(kare, (x, y), (x + genislik, y + 20), (60, 60, 60), -1)
    cv2.rectangle(kare, (x, y), (x + int(genislik * oran), y + 20), renk, -1)
    cv2.rectangle(kare, (x, y), (x + genislik, y + 20), (255, 255, 255), 1)


def main():
    model = joblib.load(SINIFLANDIRICI)
    harfler = list(model.classes_)
    print("Oyundaki harfler:", harfler)

    kamera = kamera_ac()
    takipci = ElTakipci()
    rekor = rekor_oku()

    durum = "bekle"            # bekle -> oyun -> bitti
    puan, dogru, kacan = 0, 0, 0
    hedef, onceki = None, None
    tur_bas = harf_bas = 0.0
    tutma_bas = None
    bildirim, bildirim_bitis = "", 0.0

    def yeni_harf():
        nonlocal hedef, onceki, harf_bas, tutma_bas
        secenek = [h for h in harfler if h != onceki] or harfler
        hedef = random.choice(secenek)
        onceki = hedef
        harf_bas = time.time()
        tutma_bas = None

    try:
        while True:
            ok, kare = kamera.read()
            if not ok:
                break
            kare = cv2.flip(kare, 1)
            h, w = kare.shape[:2]
            simdi = time.time()

            # --- Görüntü işleme + sınıflandırma ---
            eller = takipci.bul(kare)
            ciz(kare, eller)
            tahmin, guven = "-", 0.0
            if eller:
                olasiliklar = model.predict_proba([ozellik_cikar(eller)])[0]
                i = int(np.argmax(olasiliklar))
                tahmin, guven = model.classes_[i], float(olasiliklar[i])

            # --- Oyun mantığı ---
            if durum == "oyun":
                if tahmin == hedef and guven >= GUVEN_ESIGI:
                    if tutma_bas is None:
                        tutma_bas = simdi
                    elif simdi - tutma_bas >= TUTMA_SURESI:
                        kalan_sure = HARF_SURESI - (simdi - harf_bas)
                        kazanc = 10 + int(kalan_sure * 2)      # hızlıya bonus
                        puan += kazanc
                        dogru += 1
                        bildirim, bildirim_bitis = f"+{kazanc}", simdi + 0.8
                        yeni_harf()
                else:
                    tutma_bas = None

                if simdi - harf_bas > HARF_SURESI:
                    kacan += 1
                    bildirim, bildirim_bitis = "Sure doldu!", simdi + 0.8
                    yeni_harf()

                if simdi - tur_bas >= TUR_SURESI:
                    durum = "bitti"
                    if puan > rekor:
                        rekor = puan
                        rekor_yaz(rekor)

            # --- Ekran ---
            if durum == "bekle":
                yazi(kare, "PARMAK ALFABESI HIZ YARISI", (20, 60), 1.1, (0, 255, 255), 3)
                yazi(kare, "BOSLUK = basla   ESC = cikis", (20, 110), 0.9)
                yazi(kare, f"Rekor: {rekor}", (20, 160), 0.9, (200, 255, 200))
            elif durum == "oyun":
                # Hedef harf: büyük ve yüksek kontrastlı (erişilebilirlik)
                cv2.rectangle(kare, (w - 190, 10), (w - 10, 190), (0, 0, 0), -1)
                yazi(kare, hedef, (w - 160, 160), 5, (0, 255, 255), 10)
                yazi(kare, f"Puan: {puan}", (20, 40), 1.0)
                yazi(kare, f"Tahmin: {tahmin} (%{guven * 100:.0f})", (20, 80), 0.8,
                     (0, 255, 0) if tahmin == hedef else (200, 200, 200))
                yazi(kare, "Tur", (20, h - 75), 0.6)
                cubuk(kare, 70, h - 92, w - 100, 1 - (simdi - tur_bas) / TUR_SURESI, (255, 150, 0))
                yazi(kare, "Harf", (20, h - 40), 0.6)
                cubuk(kare, 70, h - 57, w - 100, 1 - (simdi - harf_bas) / HARF_SURESI, (0, 165, 255))
                if tutma_bas is not None:
                    yazi(kare, "Tut!", (20, 130), 0.8, (0, 255, 0))
                    cubuk(kare, 90, 112, 200, (simdi - tutma_bas) / TUTMA_SURESI, (0, 255, 0))
                if simdi < bildirim_bitis:
                    yazi(kare, bildirim, (w // 2 - 100, h // 2), 2, (0, 255, 0), 4)
            else:  # bitti
                yazi(kare, "OYUN BITTI", (20, 70), 1.6, (0, 255, 255), 4)
                yazi(kare, f"Puan: {puan}   Dogru: {dogru}   Kacan: {kacan}", (20, 130), 0.9)
                yazi(kare, f"Rekor: {rekor}", (20, 180), 0.9, (200, 255, 200))
                yazi(kare, "BOSLUK = tekrar   ESC = cikis", (20, 230), 0.9)

            cv2.imshow("Adim 3 - Isaret Dili Hiz Yarisi", kare)
            tus = cv2.waitKey(1) & 0xFF
            if tus == 27:
                break
            if tus == 32 and durum != "oyun":      # BOŞLUK
                durum = "oyun"
                puan, dogru, kacan = 0, 0, 0
                onceki = None
                tur_bas = simdi
                yeni_harf()
    finally:
        takipci.kapat()
        kamera.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)


if __name__ == "__main__":
    main()
