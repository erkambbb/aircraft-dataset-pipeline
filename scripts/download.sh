#!/bin/bash
# Ham kaynakları indirir. Her kaynak kendi klasörüne.
R=${ARIKOVANI_ROOT:-.}/dataset_v4_build/raw
RK=$(cat ~/.config/roboflow_key)
UK=$(python3 -c "import json;print(json.load(open('$HOME/.config/Ultralytics/settings.json'))['api_key'])")
set -x
# Roboflow (yolov8 format)
dl_rf(){ url=$(curl -s "https://api.roboflow.com/$1/$2/yolov8?api_key=$RK" | python3 -c "import json,sys;print(json.load(sys.stdin)['export']['link'])"); curl -sL -o "$3/ds.zip" "$url" && (cd "$3" && unzip -qo ds.zip && rm ds.zip); }
dl_rf alper-aslan/talontespit 3 $R/rf_talontespit &
dl_rf harun-uzay-q24vv/fixed-wing-uav-dataset 1 $R/rf_harun &
dl_rf kfluav/savasaniha2025-gzjzq 1 $R/rf_savas &
# Ultralytics ndjson manifestler
for d in talon-ucus-yolo-pose-veriseti-v2:ul_pose talon-karisik-tespit-14k:ul_14k; do
  n=${d%%:*}; o=${d##*:}
  u=$(curl -s -H "Authorization: Bearer $UK" "https://platform.ultralytics.com/api/datasets/dogukanozek/$n/export" | python3 -c "import json,sys;print(json.load(sys.stdin)['downloadUrl'])")
  curl -sL -o $R/$o/manifest.ndjson "$u"
done
# COCO annotations
(cd $R/coco && curl -sLO http://images.cocodataset.org/annotations/annotations_trainval2017.zip && unzip -qo annotations_trainval2017.zip && curl -sLO http://images.cocodataset.org/annotations/stuff_annotations_trainval2017.zip && unzip -qo stuff_annotations_trainval2017.zip) &
# AID
(cd $R/aerial && kaggle datasets download jiayuanchengala/aid-scene-classification-datasets -q && unzip -qo aid-scene-classification-datasets.zip && rm aid-scene-classification-datasets.zip) &
# Kaggle v3_core (tüm dataset zip; sonra sadece v3_core açılır)
(cd $R/v3_core && kaggle datasets download arda9512/ar-kovan-uav-dataset -q && unzip -qo ar-kovan-uav-dataset.zip 'aircraft_1cls_v3_core/*' && rm ar-kovan-uav-dataset.zip) &
wait
echo ALL_DONE
