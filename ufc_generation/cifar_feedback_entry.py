"""CIFAR MPFC-DPC entry points: independent residuals + student feedback."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main(dataset):
    p = argparse.ArgumentParser(description=f"{dataset}: MPFC-DPC D_independent student-gradient feedback")
    p.add_argument("--dataset", choices=[dataset], default=dataset)
    p.add_argument("--ipc", type=int, choices=[10, 50], default=10)
    p.add_argument("--seed", type=int, default=9701)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--device", help="CUDA_VISIBLE_DEVICES value; otherwise preserve environment, default 0")
    p.add_argument("--check", action="store_true", help="Check inputs and show configuration without generating images")
    args = p.parse_args()
    c = 10 if dataset == "cifar10" else 100
    short = "c10" if c == 10 else "c100"
    folder = "cifar-10" if c == 10 else "cifar-100"
    count = int(args.ipc / (4 / c + 1))
    proxy = ROOT / "student_feedback_20260909"
    output = (args.output_dir or ROOT / "outputs" / "cifar_feedback" / dataset / f"ipc{args.ipc}").resolve()
    required = [ROOT / "init_images" / short / f"tensor_{k}.pt" for k in range(count)]
    required += [ROOT / "pretrained" / folder / f"{name}_E200/ckpt.pth"
                 for name in ("resnet18", "mobilenetV2", "efficientnet", "shufflenet")]
    required += [proxy / "proxy_pool" / dataset / f"epoch{ep}.pt" for ep in (0, 1, 5)]
    required += [proxy / "splits" / f"{dataset}.json"]
    required += ([ROOT / "data/cifar-10-batches-py" / f"data_batch_{i}" for i in range(1, 6)]
                 if c == 10 else [ROOT / "data/cifar-100-python/train"])
    missing = [str(path) for path in required if not path.exists()]
    config = dict(dataset=dataset, ipc=args.ipc, arm="D_independent",
                  seed=args.seed, steps=1000, gm_start=100, gm_every=5,
                  gm_ratio=0.25, exported_images_per_class=5 * count,
                  output_dir=str(output), proxy_source=str(proxy),
                  implementation_sha256={name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                    for name in ("cifar_feedback_core.py", "cifar_feedback_support.py")})
    print(json.dumps(dict(config, missing_inputs=missing), indent=2))
    if missing:
        raise SystemExit("Missing inputs; no generation was started.")
    if args.check:
        return
    if args.device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    import fcntl
    import shutil
    import cifar_feedback_core as core
    if not core.torch.cuda.is_available():
        raise SystemExit("CUDA GPU unavailable; no generation was started.")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output / f"config_g{args.seed}.json"
        if manifest.exists() and json.loads(manifest.read_text()) != config:
            raise SystemExit("Existing output configuration differs; use a new --output-dir.")
        if not manifest.exists() and any((output / name).exists() for name in ("synthetic", "generation_done", "trajectories")):
            known = list(output.glob("config_g*.json"))
            if not known:
                raise SystemExit("Untracked generation outputs exist; use a new --output-dir.")
        (output / "splits").mkdir(exist_ok=True)
        split = output / "splits" / f"{dataset}.json"
        source_split = proxy / "splits" / f"{dataset}.json"
        if split.exists() and split.read_bytes() != source_split.read_bytes():
            raise SystemExit("Existing training split differs; use a new --output-dir.")
        if not split.exists():
            shutil.copy2(source_split, split)
        pool = output / "proxy_pool"
        if pool.exists() or pool.is_symlink():
            if pool.resolve() != (proxy / "proxy_pool").resolve():
                raise SystemExit("Existing proxy pool differs; use a new --output-dir.")
        else:
            pool.symlink_to(proxy / "proxy_pool", target_is_directory=True)
        core.ROOT = ROOT
        core.U.ROOT = ROOT
        core.OUT = output
        core.U.OUT = output
        core.torch.set_num_threads(4)
        manifest.write_text(json.dumps(config, indent=2) + "\n")
        result = core.generate(dataset, "D_independent", args.seed, ipc=args.ipc)
        print("Generated:", result)
