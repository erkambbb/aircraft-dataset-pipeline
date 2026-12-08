# aircraft_1cls_v4_mix — Tasarım (onaylandı 2026-12-06)

## Amaç
Tek sınıflı (`aircraft`) İHA tespit dataseti.
Kaggle'da paralel eğitilecek iki model: **YOLO26n (imgsz=640)** ve **RF-DETR Femto (res=384, varsayılan)**, ikisi de 100 epoch.
Mevcut model P/R çok yüksek (229 görsellik val_internal küçük ve kolay). Hedef: daha zorlayıcı, daha çeşitli eğitim + daha anlamlı ölçüm.

## Kararlar (kullanıcı)
- Temel gerçek veri: Kaggle `arda9512/ar-kovan-uav-dataset` → `aircraft_1cls_v3_core`.
- Yaklaşım A: tek dataset, aynı split'ler, iki etiket formatı (YOLO txt + COCO json).
- Valid/test sadece gerçek veri; ayrıca ayrı `hard_test`.
- Talon kaynakları (seçerek, karma):
  - Ultralytics `dogukanozek/talon-ucus-yolo-pose-veriseti-v2` (net görüntüler, biraz)
  - Ultralytics `dogukanozek/talon-karisik-tespit-14k` (çok benzer kareler, az ve seçerek)
  - Roboflow `alper-aslan/talontespit` (iyi; Talon + diğer İHA, bolca)
  - Roboflow `harun-uzay-q24vv/fixed-wing-uav-dataset` (karmaşık arka planlar için seçerek)
  - Roboflow `kfluav/savasaniha2025-gzjzq` (seçerek)
- Negatifler: COCO (uçaksız, genel + iç mekan + çatı), çatı ve ince uzun gölet benzeri karıştırıcılar; detaylı, zorlayıcı arka planlar ağırlıklı.
- Sentetik: `uav_fleet_v4_cam` (X-Plane render) — az miktar, uçak tipi çeşitliliği için.
- Çıktı Kaggle'a **private** yüklenecek.

## Yaklaşımlar
- **A (seçildi)**: tek görsel havuzu, aynı split, YOLO + COCO etiketleri yan yana. Tek yükleme, iki model aynı val/test'te kıyaslanabilir.
- B: modele özel iki dataset — kıyaslanabilirlik kaybı, iki kat yükleme.
- C: ortak havuz + modele özel train listeleri — gereksiz karmaşık.

## Yapı
```
aircraft_1cls_v4_mix/
  data.yaml                      # YOLO: train/valid/test (+ hard_test için data_hard.yaml)
  train|valid|test|hard_test/
    images/*.jpg                 # uzun kenar <= 1280
    labels/*.txt                 # YOLO, class 0
    _annotations.coco.json       # RF-DETR; file_name = "images/<ad>.jpg", tek kategori id 0 "aircraft"
  manifest.csv                   # her görsel: kaynak, split, grup, tip, kutu sayısı/boyu, sha/phash
  README.md
```
RF-DETR `train/_annotations.coco.json` varsa COCO formatını seçer (rfdetr 1.13 `detect_dataset_format`); Ultralytics `train/images` → `train/labels` eşler.

## Dağılım (hedef)
| Kaynak | Train | Valid | Test |
|---|---|---|---|
| v3_core gerçek (group_id bazlı bölme) | ~7.0k (~900 neg) | ~600 (229 mevcut + ~370) | ~650 |
| İnternet Talon/İHA (5 kaynak) | ~1.1k | ~150 | ~250 |
| v4 sentetik (kutu >= 20 px @1280; model başına ~7, +Talon u166 ~250, +çoklu ~150) | ~1.5k | – | – |
| Yeni negatif (COCO genel/iç mekan/çatı ~600, AID havadan çatı/gölet/nehir ~400, v4 bg ~200) | ~1.2k | – | – |

- Train ~12.5k (Kaggle T4'te 100 epoch / 12 saat sınırı, RF-DETR Femto için kritik).
- Negatif payı ~%16.
- `hard_test` (~600): v4 valid'den tutulmuş u166 renderları, v4'te train'e girmeyen modeller, train'e girmeyen çatı/gölet/kuş/iç mekan negatifleri.

## Seçim kuralları
- Sızıntı önleme: video/sekans grupları (v3 `group_id`, Roboflow/Ultralytics dosya adı kare numaraları, v4 `model_lokasyon` grubu) tek split'e gider.
- Tekrar: pHash ile kaynak içi (14k sette agresif) ve kaynaklar arası dedup.
- savasaniha2025 içindeki harun-uzay kopyaları ve `UAV aircraft diagram` sınıfı görselleri dışarıda.
- COCO: `airplane` içeren görseller dışarıda; `kite`/`bird` sert negatif olarak kalabilir.
- AID: `Airport` sınıfı dışarıda; Pond/River/Residential/Industrial/Church/Park vb. kullanılır.
- Sentetik/küçük kutu eşiği: Femto 384'te 1280'lik kare ~0.3x; 20 px altı sentetik kutular eğitime alınmaz.
- Seçimler kontakt sayfalarıyla görsel olarak doğrulanır.

## Builder'a kalan
- Kesin sayılar kaynak kalitesine göre ±%20 oynayabilir; README'de nihai dağılım raporlanır.
- İki Kaggle notebook taslağı (YOLO26n 640 / RF-DETR Femto 384, 100 epoch) `notebooks/` altında.
