# -*- coding: utf-8 -*-
"""
ortak.py  -  Diğer üç dosyanın kullandığı ortak araçlar.
Bu dosyayı doğrudan çalıştırmanıza gerek yok.

İçindekiler:
  - ElTakipci   : Kameradaki elleri bulur, 21 eklem noktasını döndürür (MediaPipe)
  - ozellik_cikar: 21 noktayı bileğe göre normalize edip sayı vektörüne çevirir
  - ciz          : Eklem noktalarını ve kemikleri görüntüye çizer
"""
import os
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Tüm dosyalar bu klasörde tutulur (Spyder çalışma klasörü farklı olsa bile)
KLASOR = os.path.dirname(os.path.abspath(__file__))
EL_MODELI = os.path.join(KLASOR, "hand_landmarker.task")
EL_MODELI_URL = ("https://storage.googleapis.com/mediapipe-models/"
                 "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")
VERI_DOSYASI = os.path.join(KLASOR, "veri.csv")
SINIFLANDIRICI = os.path.join(KLASOR, "harf_modeli.joblib")

EL_SAYISI = 2                       # TİD alfabesinde birçok harf iki elle yapılır
NOKTA_SAYISI = 21
OZELLIK_BOYUTU = EL_SAYISI * NOKTA_SAYISI * 3   # 2 el x 21 nokta x (x,y,z) = 126

# Hangi eklem hangisine bağlı (çizim için)
BAGLANTILAR = [(0, 1), (1, 2), (2, 3), (3, 4),          # başparmak
               (0, 5), (5, 6), (6, 7), (7, 8),          # işaret
               (5, 9), (9, 10), (10, 11), (11, 12),     # orta
               (9, 13), (13, 14), (14, 15), (15, 16),   # yüzük
               (13, 17), (17, 18), (18, 19), (19, 20),  # serçe
               (0, 17)]


def el_modelini_indir():
    """MediaPipe'ın hazır el modelini ilk çalıştırmada bir kez indirir (~8 MB)."""
    if not os.path.exists(EL_MODELI):
        print("El modeli indiriliyor, bir kez yapılır...")
        gecici = EL_MODELI + ".indiriliyor"
        try:
            urllib.request.urlretrieve(EL_MODELI_URL, gecici)
            os.replace(gecici, EL_MODELI)
        except Exception as hata:
            if os.path.exists(gecici):
                os.remove(gecici)
            raise RuntimeError(
                "El modeli indirilemedi. İnternet bağlantınızı kontrol edin ya da şu adresten "
                "elle indirip bu klasöre 'hand_landmarker.task' adıyla koyun:\n"
                + EL_MODELI_URL) from hata
        print("İndirildi:", EL_MODELI)


class ElTakipci:
    """Bir kamera karesi verirsiniz, ellerin 21 noktasını geri verir."""

    def __init__(self, el_sayisi=EL_SAYISI):
        el_modelini_indir()
        secenekler = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=EL_MODELI),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=el_sayisi,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(secenekler)
        self.son_zaman = -1

    def bul(self, kare_bgr):
        """Döndürür: her el için (21, 3) boyutlu numpy dizisi içeren liste.
        Eller ekranda soldan sağa sıralıdır."""
        rgb = cv2.cvtColor(kare_bgr, cv2.COLOR_BGR2RGB)
        goruntu = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # VIDEO modunda zaman damgası her karede artmalı
        zaman = max(self.son_zaman + 1, int(time.monotonic() * 1000))
        self.son_zaman = zaman
        sonuc = self.landmarker.detect_for_video(goruntu, zaman)

        eller = [np.array([[n.x, n.y, n.z] for n in el], dtype=np.float32)
                 for el in sonuc.hand_landmarks]
        eller.sort(key=lambda el: el[0, 0])   # bilek x'ine göre soldan sağa
        return eller

    def kapat(self):
        self.landmarker.close()


def tek_eli_normalize_et(el):
    """
    MATEMATİK KISMI:
    1) Öteleme: Her noktadan bilek noktası (LANDMARK 0) çıkarılır.
       -> El ekranın neresinde olursa olsun aynı sayılar çıkar.
    2) Ölçekleme: Bileğe en uzak noktanın uzaklığına bölünür.
       -> El kameraya yakın da olsa uzak da olsa aynı sayılar çıkar.
    Sonuç: 21 x 3 = 63 sayı.
    """
    goreli = el - el[0]
    olcek = np.max(np.linalg.norm(goreli[:, :2], axis=1))
    if olcek < 1e-6:
        olcek = 1.0
    return (goreli / olcek).flatten()


def ozellik_cikar(eller):
    """İki elin 63'er sayısını yan yana koyar -> 126 sayılık öznitelik vektörü.
    Tek el varsa ikinci elin yeri sıfırla doldurulur."""
    vektor = np.zeros(OZELLIK_BOYUTU, dtype=np.float32)
    parca = NOKTA_SAYISI * 3
    for i, el in enumerate(eller[:EL_SAYISI]):
        vektor[i * parca:(i + 1) * parca] = tek_eli_normalize_et(el)
    return vektor


def ciz(kare, eller):
    """Eklem noktalarını ve aralarındaki çizgileri kareye çizer."""
    h, w = kare.shape[:2]
    for el in eller:
        pikseller = [(int(x * w), int(y * h)) for x, y, _ in el]
        for a, b in BAGLANTILAR:
            cv2.line(kare, pikseller[a], pikseller[b], (255, 255, 255), 2)
        for i, p in enumerate(pikseller):
            renk = (0, 0, 255) if i == 0 else (0, 200, 0)   # bilek kırmızı
            cv2.circle(kare, p, 5, renk, -1)


def yazi(kare, metin, konum, boyut=1.0, renk=(255, 255, 255), kalinlik=2):
    """Okunaklı yazı: önce siyah gölge, sonra renkli metin.
    Not: OpenCV Türkçe karakter (ş, ğ, ı...) çizemez, bu yüzden ekranda ASCII kullanıyoruz."""
    cv2.putText(kare, metin, konum, cv2.FONT_HERSHEY_SIMPLEX, boyut,
                (0, 0, 0), kalinlik + 3, cv2.LINE_AA)
    cv2.putText(kare, metin, konum, cv2.FONT_HERSHEY_SIMPLEX, boyut,
                renk, kalinlik, cv2.LINE_AA)


def kamera_ac(numara=0):
    kamera = cv2.VideoCapture(numara)
    if not kamera.isOpened():
        raise RuntimeError("Kamera açılamadı. Başka bir program (Zoom, Teams...) "
                           "kamerayı kullanıyor olabilir ya da numarayı 1 yapmayı deneyin.")
    return kamera
