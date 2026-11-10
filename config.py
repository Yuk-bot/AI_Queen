"""
Central configuration for the QUEEN reimplementation.

Everything a script needs to know about paths and hyperparameters lives here.
Values can be overridden from the environment so that sweeps (t, r, query
budgets) never require editing code:

    $env:QUEEN_T = "0.3"
    $env:QUEEN_R = "0.01"

Profiles (`QUEEN_PROFILE`) pick a consistent set of defaults:

    full   ResNet-18, 200 epochs, 10 shadow models   (GPU; final numbers)
    cpu    SmallConvNet, 20 epochs, 3 shadows        (this machine; development)
    smoke  one epoch, 2 shadows                      (plumbing only)

Individual values still win over the profile, so `QUEEN_PROFILE=cpu
QUEEN_VICTIM_EPOCHS=40` works.

This file is a reconstruction: the original was not committed. Attribute names
match what defense/sensitivity.py and defense/shadow.py already import.
"""

import os


ROOT = os.path.dirname(os.path.abspath(__file__))

PROFILE = os.environ.get("QUEEN_PROFILE", "full").lower()

_PROFILES = {
    "full": dict(
        victim_arch="resnet18", victim_epochs=200, victim_batch=64,
        map_epochs=100, num_shadows=10, shadow_epochs=5,
        knockoff_budget=50_000, num_workers=2,
    ),
    "cpu": dict(
        victim_arch="small_cnn", victim_epochs=20, victim_batch=128,
        map_epochs=30, num_shadows=3, shadow_epochs=2,
        knockoff_budget=10_000, num_workers=2,
    ),
    "smoke": dict(
        victim_arch="small_cnn", victim_epochs=1, victim_batch=128,
        map_epochs=3, num_shadows=2, shadow_epochs=1,
        knockoff_budget=500, num_workers=0,
    ),
}
P = _PROFILES.get(PROFILE, _PROFILES["full"])

# width of the victim's penultimate feature vector
FEATURE_DIMS = {"resnet18": 512, "small_cnn": 128}


def _env_str(name, default):
    return os.environ.get(name, default)


def _env_int(name, default):
    return int(os.environ.get(name, default))


def _env_float(name, default):
    return float(os.environ.get(name, default))


def _importable_cuda():
    """Avoid importing torch at module load time (config is imported everywhere)."""
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


class _Config:
    # ------------------------------------------------------------ paths
    ROOT = ROOT
    DATA_DIR = os.path.join(ROOT, "data")
    CKPT_DIR = os.path.join(ROOT, "checkpoints")
    SHADOW_DIR = os.path.join(CKPT_DIR, "shadows")
    LOG_DIR = os.path.join(ROOT, "logs")

    VICTIM_CKPT = os.path.join(CKPT_DIR, "victim_best.pt")
    VICTIM_LAST_CKPT = os.path.join(CKPT_DIR, "victim_last.pt")
    MAPPING_NET_CKPT = os.path.join(CKPT_DIR, "mapping_net.pt")
    CENTERS_CKPT = os.path.join(CKPT_DIR, "centers.pt")
    FEATURES_CKPT = os.path.join(CKPT_DIR, "train_features.pt")
    METRICS_PATH = os.path.join(CKPT_DIR, "training_metrics.csv")

    AUDIT_LOG = os.path.join(LOG_DIR, "audit.csv")

    # ------------------------------------------------------------ problem
    PROFILE = PROFILE
    NUM_CLASSES = _env_int("QUEEN_NUM_CLASSES", 10)
    VICTIM_ARCH = _env_str("QUEEN_VICTIM_ARCH", P["victim_arch"])
    SHADOW_ARCH = _env_str("QUEEN_SHADOW_ARCH", "resnet_small")

    FEATURE_DIM = FEATURE_DIMS.get(VICTIM_ARCH, 512)

    SEED = _env_int("QUEEN_SEED", 42)
    NUM_WORKERS = _env_int("QUEEN_NUM_WORKERS", P["num_workers"])

    # ------------------------------------------------------------ victim training
    VICTIM_EPOCHS = _env_int("QUEEN_VICTIM_EPOCHS", P["victim_epochs"])
    VICTIM_BATCH_SIZE = _env_int("QUEEN_VICTIM_BATCH_SIZE", P["victim_batch"])
    VICTIM_LR = _env_float("QUEEN_VICTIM_LR", 0.1)
    VICTIM_WEIGHT_DECAY = _env_float("QUEEN_VICTIM_WEIGHT_DECAY", 5e-4)

    # ------------------------------------------------------------ sensitivity analysis
    MAP_IN_DIM = _env_int("QUEEN_MAP_IN_DIM", FEATURE_DIM)
    MAP_OUT_DIM = 2           # QUEEN measures sensitivity in 2-D
    MAP_NUM_LAYERS = 4
    MAP_EPOCHS = _env_int("QUEEN_MAP_EPOCHS", P["map_epochs"])
    MAP_BATCH_SIZE = _env_int("QUEEN_MAP_BATCH_SIZE", 512)
    MAP_LR = _env_float("QUEEN_MAP_LR", 0.01)
    SUPCON_TEMPERATURE = _env_float("QUEEN_SUPCON_TEMPERATURE", 0.1)

    # ------------------------------------------------------------ shadow models
    NUM_SHADOWS = _env_int("QUEEN_NUM_SHADOWS", P["num_shadows"])
    SHADOW_EPOCHS = _env_int("QUEEN_SHADOW_EPOCHS", P["shadow_epochs"])
    SHADOW_BATCH_SIZE = _env_int("QUEEN_SHADOW_BATCH_SIZE", 128)
    SHADOW_LR = _env_float("QUEEN_SHADOW_LR", 0.01)

    # ------------------------------------------------------------ QUEEN online defense
    QUEEN_T = _env_float("QUEEN_T", 0.2)          # CQS threshold
    QUEEN_R = _env_float("QUEEN_R", 0.005)        # query-circle radius (2-D units)
    QUEEN_SHADOW_SAMPLE = _env_int("QUEEN_SHADOW_SAMPLE", 5)

    # What to do with a query that is inside the sensitive region but within r
    # of an earlier query for the same class (it adds no coverage).
    #   1 = answer honestly, 0 = feature-perturb it too.
    QUEEN_OVERLAP_HONEST = bool(_env_int("QUEEN_OVERLAP_HONEST", 1))

    # gradient reverse: projected gradient ascent on cos(y~, 2*y' - y)
    QUEEN_REVERSE_ITERS = _env_int("QUEEN_REVERSE_ITERS", 30)
    QUEEN_REVERSE_LR = _env_float("QUEEN_REVERSE_LR", 0.1)

    # feature perturbation: line search toward the nearest other class center
    QUEEN_LINE_SEARCH_STEPS = _env_int("QUEEN_LINE_SEARCH_STEPS", 20)

    # ------------------------------------------------------------ attacker / eval
    KNOCKOFF_BUDGET = _env_int("QUEEN_KNOCKOFF_BUDGET", P["knockoff_budget"])
    ATTACK_BATCH_SIZE = _env_int("QUEEN_ATTACK_BATCH_SIZE", 256)

    # ------------------------------------------------------------ runtime
    DEVICE = _env_str("QUEEN_DEVICE", "cuda" if _importable_cuda() else "cpu")


CFG = _Config()


def ensure_dirs():
    for path in (CFG.DATA_DIR, CFG.CKPT_DIR, CFG.SHADOW_DIR, CFG.LOG_DIR):
        os.makedirs(path, exist_ok=True)


def describe():
    keys = [
        "PROFILE", "DEVICE", "NUM_CLASSES", "VICTIM_ARCH", "FEATURE_DIM",
        "VICTIM_EPOCHS", "NUM_SHADOWS", "SHADOW_EPOCHS",
        "QUEEN_T", "QUEEN_R", "KNOCKOFF_BUDGET",
    ]
    return {k: getattr(CFG, k) for k in keys}


if __name__ == "__main__":
    import json
    print(json.dumps(describe(), indent=2))
