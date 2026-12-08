# İşaret Dili ve Parmak Alfabesi Hız Yarışı

Kamera karşısında Türk İşaret Dili (TİD) parmak alfabesi harflerini tanıyan, süreye karşı oynanan bir oyun.
Ekranda bir harf belirir; oyuncu süre dolmadan o harfin işaretini kameraya gösterir ve 0.5 saniye sabit tutarsa puan kazanır.

## Nasıl çalışır?

1. **El takibi:** MediaPipe Hand Landmarker her karede elin 21 eklem noktasını (x, y, z) bulur. İki el desteklenir.
2. **Öznitelik çıkarımı (normalizasyon):**
   - *Öteleme:* Her noktadan bilek noktası (LANDMARK 0) çıkarılır → konumdan bağımsız.
   - *Ölçekleme:* Bileğe en uzak noktanın uzaklığına bölünür → kameraya uzaklıktan bağımsız.
   - Her el 21 × 3 = 63 sayı, iki el toplam **126 boyutlu** vektör (eksik el sıfırla doldurulur).
3. **Sınıflandırma:** K-En Yakın Komşu (KNN) ve Yapay Sinir Ağı (MLP) eğitilir, daha başarılı olan seçilir.

## Dosyalar

| Dosya | Görevi |
|---|---|
| `ortak.py` | El takibi, normalizasyon ve çizim fonksiyonları |
| `adim1_veri_topla.py` | Her harf için kameradan örnek kaydeder → `veri.csv` |
| `adim2_model_egit.py` | KNN ve MLP'yi eğitir, karşılaştırır → `harf_modeli.joblib` |
| `adim3_oyun.py` | Oyun |

## Kurulum

```
python -m pip install -r requirements.txt
```

İlk çalıştırmada MediaPipe el modeli (`hand_landmarker.task`, ~8 MB) otomatik indirilir.

## Kullanım

1. `adim1_veri_topla.py` → kamera penceresine tıklayın, harf tuşuna basın (örn. `a`), işareti tutun. 150 örnek kaydedilir. ESC ile çıkış.
2. `adim2_model_egit.py` → model eğitilir, doğruluk ve karışıklık matrisi konsola yazılır.
3. `adim3_oyun.py` → BOŞLUK ile başlayın, ESC ile çıkın.

Zorluk `adim3_oyun.py` başındaki `HARF_SURESI`, `TUTMA_SURESI`, `GUVEN_ESIGI` değerleriyle ayarlanır.

## Kazanımlar

Görüntü işlemeden makine öğrenmesine geçiş, öznitelik çıkarımı (feature extraction) ve erişilebilirlik odaklı yazılım tasarımı.
