# MPFC-DPC Experiment Code

MPFC-DPC六个数据集实验代码，包含CIFAR-10、CIFAR-100、Tiny-ImageNet、ImageNette、ImageWoof和ImageNet-100数据集。

## Generation modules

| Dataset | Entry point | Method |
| --- | --- | --- |
| CIFAR-10 | `ufc_generation/mpfc-dpc_cifar10.py` | Independent residuals + student gradient feedback (`D_independent`) |
| CIFAR-100 | `ufc_generation/mpfc-dpc_cifar100.py` | Independent residuals + student gradient feedback (`D_independent`) |
| Tiny-ImageNet | `ufc_generation/mpfc-dpc_tiny.py` | MPFC-DPC |
| ImageNette | `ufc_generation/mpfc-dpc_imagenette.py` | MPFC-DPC with ImageNet pretrained teachers |
| ImageWoof | `ufc_generation/mpfc-dpc_imagewoof.py` | MPFC-DPC with ImageNet pretrained teachers |
| ImageNet-100 | `ufc_generation/mpfc-dpc_imagenet100.py` | MPFC-DPC with ImageNet pretrained teachers |

The loss modules use **FDC**, **FDA**, and **FGP**. The four non-CIFAR entry points expose `fdc_loss`, `fda_loss`, `fgp_loss` and the weights `--rfdc`, `--rfda`, `--rfgp`. CIFAR uses `mpfc_losses()` in `cifar_feedback_support.py`, returning the three terms in that order with the existing weights. The rename preserves the calculations; no legacy aliases are provided.

Run generation from the repository root in a Linux/PyTorch CUDA environment. `requirements.txt` is the original server environment export and includes machine-specific package paths; it is not a portable lockfile.

## CIFAR student gradient feedback

Both CIFAR datasets support nominal IPC 10 and 50. The entry points share:

- `cifar_feedback_entry.py`: arguments, input checks and output configuration.
- `cifar_feedback_core.py`: generation and student gradient matching.
- `cifar_feedback_support.py`: teachers, losses and image utilities.

The fixed protocol uses 1,000 generation steps, feedback starting at step index 100 and every 5 steps, and an initial gradient-norm ratio of 0.25. It reuses ResNet18 proxy checkpoints at epochs 0, 1 and 5. The selected variant uses independent residuals; it is not a claim of highest accuracy in every setting.

Restore these external inputs before generation:

- CIFAR training data under `data/cifar-10-batches-py/` or `data/cifar-100-python/`.
- Initialization tensors `init_images/c10/tensor_<k>.pt` or `init_images/c100/tensor_<k>.pt`.
- Four teacher checkpoints under `pretrained/cifar-10/` or `pretrained/cifar-100/`, in `{resnet18,mobilenetV2,efficientnet,shufflenet}_E200/ckpt.pth`.
- Student checkpoints `student_feedback_20260909/proxy_pool/<dataset>/epoch{0,1,5}.pt`, matching the saved training splits in `student_feedback_20260909/splits/`.

```bash
python ufc_generation/mpfc-dpc_cifar10.py --ipc 10 --check
python ufc_generation/mpfc-dpc_cifar100.py --ipc 50 --check
python ufc_generation/mpfc-dpc_cifar10.py --ipc 10 --seed 9701 --device 0
python ufc_generation/mpfc-dpc_cifar100.py --ipc 50 --seed 9701 --device 0
```

`--check` reports missing inputs and exits without starting generation. `--output-dir` selects a separate experiment directory; the default is `outputs/cifar_feedback/<dataset>/ipc<ipc>/`. Images are saved under `synthetic/<dataset>/g<seed>/D_independent/` within that directory. CIFAR-10 exports 35/175 images per class at nominal IPC 10/50; CIFAR-100 exports 45/240. Exported image count and compressed parameter budget are different quantities.

These entries generate images only. Their fixed feedback protocol replaces the previous CIFAR command line; use `--help` for supported arguments.

## Other datasets

`sh/ufc_cifar.sh` contains updated examples for all six datasets. Prepare the initialization images/tensors and teacher checkpoints required by the corresponding entry point. Class lists and ImageNet class-index metadata are included under `data/`. ImageNet-100 uses the first 100 entries of `data/wnids.txt`; ImageNette and ImageWoof use their own 10-class lists.

For the four non-CIFAR datasets, loss weights can be set with:

```text
--rfdc 1.0 --rfda 1.0 --rfgp 0.5
```

## Supporting code and artifacts

`models/` contains teacher architectures; `ufc_generation/utils.py` provides shared image and BN utilities. `ufc_validation/` retains the existing evaluation scripts.

Datasets, initialization images, pretrained/student checkpoints, generated images, logs and caches are not included. Full generation/training and resulting accuracy were not rerun for this source update.
