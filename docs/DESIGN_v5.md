# aircraft_1cls_v5 — tasarım (2026-12-06)

## Neden
v4_mix eğitimleri (YOLO26n RUN-05, RF-DETR Femto RUN-06) test'te iyi (mAP50 ~0.94) ama:
- hard_test recall ~0.65. Sebep: küçük hedef açığı. 640 ölçeğinde uzun kenar <16 px olan kutu oranı:
  train %7, test %6, **hard_test %30**.
- Simetrik/insan yapımı şekillere uçak diyor (pist + X işareti `negatifeklenecek.png`, eğik açıdan ev/araba,
  ikonlar). Videoda kısa süreli yanlış kutular ve kopmalar (takip ile büyük ölçüde kapandı, ama veri tarafı da düzelmeli).

## Hedef
v4_mix'in üstüne **+1200 görsel** (kullanıcı kararı), valid/test aynı kalır (karşılaştırılabilirlik için),
hard_test aynı kalır. Çıktı: `final_datasetler/aircraft_1cls_v5/`, aynı format (YOLO txt + COCO json, data.yaml, data_hard.yaml).

## Eklemeler (train'e)
| Kod | İçerik | Adet |
|---|---|---|
| M1 | Modelin kendi hatalarından negatif (hard negative mining): v4 YOLO + RF-DETR, kullanılmamış havuzlarda conf≥0.3 tespit veren, uçak içermeyen kareler | 350 |
| M2 | Simetrik/insan yapımı şekil negatifleri (kullanıcı özellikle istedi): pist/heliport işaretleri, X/artı, tabela/ikon/logo, uçurtma, kuş, rüzgâr türbini, elektrik direği, eğik açıdan ev/araba/yol | 300 |
| M3 | Çeldiricili pozitif: gerçek uçak (etiketli) + yanında pist/işaret/yapı. `negatifeklenecek.png` dahil (pembe uçak etiketlenecek) | 150 |
| M4 | Küçük hedef: gerçek uçak kırpıntılarını (maske/yumuşak kenar) gökyüzü-arazi arka planlarına 6–24 px boyda yapıştırma + mevcut pozitifleri uzaklaştırma (zoom-out, tuvale küçültme) | 400 |

Negatif oranı: v4 %20 → v5 ~%25. Abartı sayılmaz.

## Kalite adımları (sayıya dahil değil)
- **SigLIP2 (google/siglip2-so400m-patch14-384, DatasetOptimizer reposundaki yöntem)**:
  - Negatif adaylarında "uçak var" zero-shot olasılığı ≥0.35 olanları at (etiketsiz uçak riski).
  - Cosine ≥0.94 train↔valid/test/hard_test sızıntı kontrolü (dHash kontrolüne ek).
  - Seçim içinde çeşitlilik: cosine embedding üzerinde farthest-point sampling, aday kümesinden en farklı N'yi al;
    mevcut train'e cosine ≥0.94 olan adayı alma.
- **Etiket denetimi**: train'de v4 modellerinin conf≥0.6 gördüğü ama GT'nin olmadığı kutular ve IoU<0.3 tutarsızlıklar
  → liste + kontakt sayfası; açık hatalar düzeltilir/atılır, belirsizler kullanıcıya gösterilir.
- Önceki kurallar aynen: dHash ≤5 sızıntı = valid/test'ten değil, yeni adaydan düşür; grup bazlı ayrım; verify.py.

## Kaynaklar
- M1: COCO train2017 (henüz kullanılmayan, airplane etiketi olmayan), AID (Airport hariç, kullanılmayanlar), v4 bg render
  kullanılmayanlar, ul_14k/rf_* negatif/boş kareler, Roboflow Universe arama (runway, helipad, road sign, kite, bird...).
- M2: COCO caption/kategori (kite, bird, stop sign, umbrella, clock, traffic light, logo/sign), Roboflow Universe runway/helipad/
  aerial building setleri (uçak içerenler SigLIP + v4 modelleri ile elenir), AID uygun sınıflar.
- M3: Mevcut pozitif havuzlardan kullanılmamış, SigLIP "runway/airfield/markings/buildings" skoru yüksek ve etiketli kareler.
- M4: Kırpıntı kaynağı train pozitifleri (sadece train, sızıntı yok); arka plan M1/M2 dışı negatif havuzu.

## Eğitim (dataset dışı, aynı notebook'lar)
- 100 epoch, aynı split. YOLO çözünürlüğü: kullanıcıya soruldu (640 kalsın / 960).
- Augment: degrees 10→25 (gerçek yatış açıları), hafif blur.

## Yapılmayacak
- rpi kamera stili simülasyonu (kullanıcı: gerek yok).
- valid/test/hard_test değişmez.

## Uygulanan son hal (araştırma sonrası, kullanıcı onaylı)
- Ultralytics 0–10% arka plan önerisi + fazla negatifin recall'u düşürme riski nedeniyle: +650 zor negatif eklendi, 400 kolay
  v4 negatifi (iki model <0.05, SigLIP2'ye göre en tekrarlı; AID≤250, iç mekân≤100) çıkarıldı. Train negatif oranı %20.8.
- Küçük hedef: nano modelde copy-paste artefaktı riski (arXiv 2604.19999) → 150 yapıştırma + 257 mozaik (bağlam korunur).
- M3: ul_14k pol/kuy/talon_707, rf_savas misc ve rf_harun hariç (etiket güveni düşük) → 143.
- Kart: T3 Gemstone O1 (TI AM67A, 2x2 TOPS C7x/MMA, A53). Uçak modeli YOLO26n 640; RF-DETR (deformable attn/grid_sample TIDL
  desteği belirsiz) öğretmen/karşılaştırma. Eğitim augment: degrees 20, scale 0.6.
- Sonuç: aircraft_1cls_v5 train 12268 (kutu 13047), valid/test/hard_test v4 ile aynı. Kaggle: <kaggle-user>/aircraft-1cls-v5,
  kernel'lar <kaggle-user>/yolo26n-v5, <kaggle-user>/rfdetr-femto-v5 (`kaggle_kernels_v5/`).
