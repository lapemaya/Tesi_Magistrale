#!/bin/bash
set -e

echo "=== Testing FGSM script with dragon_Regular_train_SD_1.5.json ==="
echo ""

#cd /home/lapemaya/PycharmProjects/Progetto_Tesi/De-Fake
# #Test with JSON manifest
# python Script_analisi/test_fgsm_iterative.py \
#   --input_json Json_folder/dragon_Regular_train_SD_1.5.json \
#   --json_image_field png \
#   --no_streaming \
#   --max_samples 1000 \
#   --epsilon_start 0.00 --epsilon_end 0.007 --epsilon_steps 8 \
#   --no_blip \
#   --force_label 1 \
#   --output_dir plots/SD_1.5 \

echo "=== Testing FGSM script with dragon_Regular_train_SD_3.json ==="
echo ""

python Script_analisi/test_fgsm_iterative.py \
  --input_json Json_folder/dragon_Regular_train_SD_3.json \
  --json_image_field png \
  --no_streaming \
  --max_samples 1000 \
  --epsilon_start 0.00 --epsilon_end 0.007 --epsilon_steps 8 \
  --no_blip \
  --force_label 1 \
  --output_dir plots/SD_3 \
  
echo "=== Testing FGSM script with dragon_Regular_train_IF.json ==="
echo ""

  python Script_analisi/test_fgsm_iterative.py \
  --input_json Json_folder/dragon_Regular_train_IF.json \
  --json_image_field png \
  --no_streaming \
  --max_samples 1000 \
  --epsilon_start 0.00 --epsilon_end 0.007 --epsilon_steps 8 \
  --no_blip \
  --force_label 1 \
  --output_dir plots/IF \
