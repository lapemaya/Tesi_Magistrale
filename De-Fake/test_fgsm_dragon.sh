#!/bin/bash
set -e

echo "=== Testing FGSM script with dragon_Regular_train_SD_1.5.json ==="
echo ""

#cd /home/lapemaya/PycharmProjects/Progetto_Tesi/De-Fake
# Test with JSON manifest
# python Script_analisi/fgsm_perturbation_fft_average.py \
#   --input_json Json_folder/dragon_Regular_train_SD_1.5.json \
#   --dataset lesc-unifi/dragon \
#   --json_hf_config Regular \
#   --json_image_field png \
#   --json_no_streaming \
#   --subset 1000 \
#   --epsilon_start 0.001 --epsilon_end 0.007 --epsilon_steps 7 \
#   --output_dir results \
#   --tag dragon_SD_1.5\
#   --no_blip \
#   --force_label 1
echo "=== Testing FGSM script with dragon_Regular_train_SD_3.json ==="
echo ""
  python Script_analisi/fgsm_perturbation_fft_average.py \
  --input_json Json_folder/dragon_Regular_train_SD_3.json \
  --dataset lesc-unifi/dragon \
  --json_hf_config Regular \
  --json_image_field png \
  --json_no_streaming \
  --subset 1000 \
  --epsilon_start 0.001 --epsilon_end 0.007 --epsilon_steps 7 \
  --output_dir results \
  --tag dragon_SD_3\
  --no_blip \
  --force_label 1
echo "=== Testing FGSM script with dragon_Regular_train_IF.json ==="
echo ""
  python Script_analisi/fgsm_perturbation_fft_average.py \
  --input_json Json_folder/dragon_Regular_train_IF.json \
  --dataset lesc-unifi/dragon \
  --json_hf_config Regular \
  --json_image_field png \
  --json_no_streaming \
  --subset 1000 \
  --epsilon_start 0.001 --epsilon_end 0.007 --epsilon_steps 7 \
  --output_dir results \
  --tag dragon_IF\
  --no_blip \
  --force_label 1

echo ""
echo "=== Test complete ==="
echo "Check results/ for output files"



