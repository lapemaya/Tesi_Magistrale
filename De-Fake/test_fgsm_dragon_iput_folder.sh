#!/bin/bash
set -e

echo "=== Testing FGSM script with dragon_Regular_train_SD_1.5.json ==="
echo ""

#cd /home/lapemaya/PycharmProjects/Progetto_Tesi/De-Fake
# Test with JSON manifest
python Script_analisi/fgsm_perturbation_fft_average.py \
  --folder faces/rvf10k/train/real \
  --subset 1000 \
  --epsilon_start 0.001 --epsilon_end 0.007 --epsilon_steps 7 \
  --output_dir results \
  --force_label 0 \
  --tag real_faces \

echo ""
echo "=== Test complete ==="
echo "Check results/ for output files"

  python Script_analisi/test_fgsm_iterative.py \
  --folder faces/rvf10k/train/real \
  --max_samples 1000 \
  --epsilon_start 0.00 --epsilon_end 0.007 --epsilon_steps 8 \
  --force_label 0 \
  --output_dir plots/Real \


