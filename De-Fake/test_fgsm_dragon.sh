#!/bin/bash
set -e

echo "=== Testing FGSM script with dragon_Regular_train_SD_3.json ==="
echo ""

cd /home/lapemaya/PycharmProjects/ProgettoTesi/De-Fake
echo "0.001"
# Test with JSON manifest
python Script_analisi/fgsm_perturbation_fft_average.py \
  --input_json dragon_Regular_train_SD_3.json \
  --dataset lesc-unifi/dragon \
  --json_hf_config Regular \
  --json_image_field png \
  --json_no_streaming \
  --subset 1000 \
  --epsilon 0.001 \
  --output_dir results \
  --tag dragon_sd3
echo "0.002"
python Script_analisi/fgsm_perturbation_fft_average.py \
  --input_json dragon_Regular_train_SD_3.json \
  --dataset lesc-unifi/dragon \
  --json_hf_config Regular \
  --json_image_field png \
  --json_no_streaming \
  --subset 1000 \
  --epsilon 0.002 \
  --output_dir results \
  --tag dragon_sd3
echo "0.003"
  python Script_analisi/fgsm_perturbation_fft_average.py \
  --input_json dragon_Regular_train_SD_3.json \
  --dataset lesc-unifi/dragon \
  --json_hf_config Regular \
  --json_image_field png \
  --json_no_streaming \
  --subset 1000 \
  --epsilon 0.003 \
  --output_dir results \
  --tag dragon_sd3
echo "0.004"
  python Script_analisi/fgsm_perturbation_fft_average.py \
  --input_json dragon_Regular_train_SD_3.json \
  --dataset lesc-unifi/dragon \
  --json_hf_config Regular \
  --json_image_field png \
  --json_no_streaming \
  --subset 1000 \
  --epsilon 0.004 \
  --output_dir results \
  --tag dragon_sd3
echo "0.005"
  python Script_analisi/fgsm_perturbation_fft_average.py \
  --input_json dragon_Regular_train_SD_3.json \
  --dataset lesc-unifi/dragon \
  --json_hf_config Regular \
  --json_image_field png \
  --json_no_streaming \
  --subset 1000 \
  --epsilon 0.005 \
  --output_dir results \
  --tag dragon_sd3
echo "0.006"
  python Script_analisi/fgsm_perturbation_fft_average.py \
  --input_json dragon_Regular_train_SD_3.json \
  --dataset lesc-unifi/dragon \
  --json_hf_config Regular \
  --json_image_field png \
  --json_no_streaming \
  --subset 1000 \
  --epsilon 0.006 \
  --output_dir results \
  --tag dragon_sd3
echo "0.007"
echo "0.007"

  python Script_analisi/fgsm_perturbation_fft_average.py \
  --input_json dragon_Regular_train_SD_3.json \
  --dataset lesc-unifi/dragon \
  --json_hf_config Regular \
  --json_image_field png \
  --json_no_streaming \
  --subset 1000 \
  --epsilon 0.007 \
  --output_dir results \
  --tag dragon_sd3
echo ""
echo "=== Test complete ==="
echo "Check results/ for output files"

