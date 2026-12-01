#!/bin/bash
set -e

# Run from the repository root after restoring the external inputs in README.md.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# CIFAR: independent residuals + student gradient feedback.
# Both entries also support --ipc 50. Use --check to inspect required inputs.
python ufc_generation/mpfc-dpc_cifar10.py --ipc 10 --seed 9701
python ufc_generation/mpfc-dpc_cifar100.py --ipc 10 --seed 9701

# Tiny-ImageNet
python ufc_generation/mpfc-dpc_tiny.py \
    --iteration 1500 \
    --r-bn 1 \
    --batch-size 100 \
    --lr 0.25 \
    --ipc 10 \
    --exp-name generated_results \
    --wandb-name tiny-ipc10 \
    --store-best-images \
    --syn-data-path syn/ \
    --init_path init_images/tiny/ \
    --dataset tiny \
    --easy2hard-mode step \
    --milestone 0.65 \
    --rfdc 1.0 \
    --rfda 1.0 \
    --rfgp 0.5

# ImageNet-100
python ufc_generation/mpfc-dpc_imagenet100.py \
    --iteration 1500 \
    --r-bn 1 \
    --batch-size 20 \
    --lr 0.1 \
    --ipc 10 \
    --exp-name generated_results \
    --wandb-name imagenet100-ipc10 \
    --store-best-images \
    --syn-data-path syn/ \
    --init_path init_images/tiny/ \
    --class-list data/wnids.txt \
    --dataset imagenet100 \
    --num-class 100 \
    --easy2hard-mode step \
    --milestone 0.65 \
    --rfdc 1.0 \
    --rfda 1.0 \
    --rfgp 0.5

# ImageNette and ImageWoof: prepared initialization images organized by WNID.
python ufc_generation/mpfc-dpc_imagenette.py \
    --ipc 10 --init_path init_images/imagenette/ \
    --class-list data/imagenette_wnids.txt --store-best-images \
    --rfdc 1.0 --rfda 1.0 --rfgp 0.5

python ufc_generation/mpfc-dpc_imagewoof.py \
    --ipc 10 --init_path init_images/imagewoof/ \
    --class-list data/imagewoof_wnids.txt --store-best-images \
    --rfdc 1.0 --rfda 1.0 --rfgp 0.5
