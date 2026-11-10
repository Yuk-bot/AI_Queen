"""
End-to-end smoke test for the QUEEN pipeline.

Builds throwaway (random-weight) checkpoints in checkpoints_smoke/, runs
synthetic queries through defense/queen.py, and checks the plumbing:

  * every returned vector is a valid probability distribution
  * all three actions (clean / feature_perturb / gradient_reverse) are reachable
  * the audit CSV has exactly one row per query
  * per-class CQS never decreases
  * measured latency is recorded

This does NOT validate the defence's effectiveness -- random weights have no
meaningful class geometry. It validates that the code runs, so that real
experiments fail for scientific reasons rather than plumbing reasons.

Run:
    python evals/smoke_test.py
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from config import CFG, ensure_dirs
from defense.audit import AuditLogger, QuerySession
from defense.queen import load_queen
from models.mapping_net import MappingNet
from models.resnet import build_model
from models.small_nets import build_shadow_model


N_QUERIES = 60


def use_smoke_dirs():
    CFG.CKPT_DIR = os.path.join(CFG.ROOT, "checkpoints_smoke")
    CFG.SHADOW_DIR = os.path.join(CFG.CKPT_DIR, "shadows")
    CFG.VICTIM_CKPT = os.path.join(CFG.CKPT_DIR, "victim_best.pt")
    CFG.MAPPING_NET_CKPT = os.path.join(CFG.CKPT_DIR, "mapping_net.pt")
    CFG.CENTERS_CKPT = os.path.join(CFG.CKPT_DIR, "centers.pt")
    CFG.AUDIT_LOG = os.path.join(CFG.ROOT, "logs", "smoke_audit.csv")
    ensure_dirs()


def build_fake_artifacts(device):
    torch.manual_seed(0)

    victim = build_model(CFG.VICTIM_ARCH, CFG.NUM_CLASSES).to(device)
    victim.eval()  # calibration must match serving: BN uses running stats
    torch.save(victim.state_dict(), CFG.VICTIM_CKPT)

    mapping = MappingNet(CFG.MAP_IN_DIM, CFG.MAP_OUT_DIM, CFG.MAP_NUM_LAYERS).to(device)
    mapping.eval()
    torch.save(mapping.state_dict(), CFG.MAPPING_NET_CKPT)

    # Calibrate on features the victim actually produces, not on randn: the
    # whole point of SQS is distance to a center in the victim's feature space.
    calib_imgs = torch.randn(500, 3, 32, 32, device=device)
    with torch.no_grad():
        feats = victim.get_feats(calib_imgs).cpu()
        preds = victim.feat_to_softmax(feats).argmax(1).cpu()

    global_center = feats.mean(0)
    centers_feat = torch.zeros(CFG.NUM_CLASSES, CFG.MAP_IN_DIM)
    avg_dist_feat = torch.zeros(CFG.NUM_CLASSES)
    for c in range(CFG.NUM_CLASSES):
        mask = preds == c
        if int(mask.sum()) >= 2:
            centers_feat[c] = feats[mask].mean(0)
            avg_dist_feat[c] = torch.norm(feats[mask] - centers_feat[c], dim=1).mean()
        else:
            centers_feat[c] = global_center
            avg_dist_feat[c] = torch.norm(feats - global_center, dim=1).mean()

    with torch.no_grad():
        z = mapping(feats.to(device)).cpu()
    centers_2d = torch.zeros(CFG.NUM_CLASSES, CFG.MAP_OUT_DIM)
    avg_dist_2d = torch.zeros(CFG.NUM_CLASSES)
    for c in range(CFG.NUM_CLASSES):
        mask = preds == c
        if int(mask.sum()) >= 2:
            centers_2d[c] = z[mask].mean(0)
            avg_dist_2d[c] = torch.norm(z[mask] - centers_2d[c], dim=1).mean()
        else:
            centers_2d[c] = z.mean(0)
            avg_dist_2d[c] = torch.norm(z - z.mean(0), dim=1).mean()

    torch.save(
        {
            "centers": centers_2d,
            "avg_dist": avg_dist_2d,
            "centers_feat": centers_feat,
            "avg_dist_feat": avg_dist_feat,
        },
        CFG.CENTERS_CKPT,
    )

    for i in range(3):
        shadow = build_shadow_model(CFG.SHADOW_ARCH, CFG.NUM_CLASSES).to(device)
        torch.save(shadow.state_dict(), os.path.join(CFG.SHADOW_DIR, f"shadow_{i}.pt"))


def check_probs(result, tag):
    p = result["probs"]
    assert p.dim() == 1 and p.numel() == CFG.NUM_CLASSES, f"{tag}: bad shape {tuple(p.shape)}"
    assert float(p.min()) >= -1e-6, f"{tag}: negative probability {float(p.min())}"
    assert abs(float(p.sum()) - 1.0) < 1e-4, f"{tag}: does not sum to 1 ({float(p.sum())})"


def run_scenario(queen, name, t, r, queries):
    path = os.path.join(CFG.LOG_DIR, f"smoke_{name}.csv")
    session = QuerySession("smoke-user", CFG.NUM_CLASSES, r=r, t=t)
    actions = {"clean": 0, "feature_perturb": 0, "gradient_reverse": 0}
    latencies = []
    prev_cqs = session.cqs.clone()

    with AuditLogger(path) as logger:
        for q in queries:
            result = queen.process(q, session, logger=logger)
            check_probs(result, name)
            actions[result["action"]] += 1
            latencies.append(result["latency_ms"])
            # CQS must never go down
            assert bool((session.cqs >= prev_cqs - 1e-12).all()), f"{name}: CQS decreased"
            prev_cqs = session.cqs.clone()

    with open(path, "r", encoding="utf-8") as fh:
        rows = sum(1 for _ in fh) - 1
    assert rows == len(queries), f"{name}: expected {len(queries)} rows, got {rows}"

    print(
        f"  {name:<18} actions={actions}  "
        f"max_cqs={session.cqs.max():.4f}  "
        f"latency p50={sorted(latencies)[len(latencies)//2]:.2f}ms "
        f"max={max(latencies):.2f}ms  rows={rows}"
    )
    return actions


def main():
    use_smoke_dirs()
    device = torch.device("cpu")
    build_fake_artifacts(device)

    queen = load_queen(device=device, shadow_sample=2)
    torch.manual_seed(1)
    queries = [torch.randn(3, 32, 32) for _ in range(N_QUERIES)]

    print("QUEEN smoke test")
    print(f"  device={device}  classes={CFG.NUM_CLASSES}  shadows={len(queen.shadows)}")

    # t=0 forces every sensitive query into gradient reverse; t=huge forces clean.
    a1 = run_scenario(queen, "reverse", t=0.0, r=0.005, queries=queries)
    a2 = run_scenario(queen, "clean", t=1e9, r=0.005, queries=queries)
    a3 = run_scenario(queen, "default", t=CFG.QUEEN_T, r=CFG.QUEEN_R, queries=queries)

    # Out-of-distribution queries are exactly Cond. A in the paper: outside the
    # sensitive region, so they should take the feature-perturbation path.
    ood = [q * 4.0 for q in queries]
    a4 = run_scenario(queen, "ood", t=1e9, r=0.005, queries=ood)

    # Feature perturbation is a pure function of (feature, pred); test it directly
    # so branch coverage does not depend on random class geometry.
    with torch.no_grad():
        probe = torch.randn(1, 3, 32, 32)
        feat = queen.victim.get_feats(probe)
        pred = int(queen.victim.feat_to_softmax(feat).argmax(1).item())
        y = queen._feature_perturb(feat, pred)
    assert abs(float(y.sum()) - 1.0) < 1e-4, "feature_perturb output is not a distribution"
    assert int(y.argmax().item()) == pred, "feature_perturb changed the argmax"
    print("  feature_perturb    direct check passed (argmax preserved, valid distribution)")

    assert a1["gradient_reverse"] > 0, "gradient_reverse branch never exercised"
    assert a2["clean"] > 0, "clean branch never exercised"
    assert a4["feature_perturb"] > 0, "feature_perturb branch never exercised via process()"
    assert sum(a3.values()) == N_QUERIES

    print("\nPASS: pipeline runs, all branches reachable, audit rows match queries.")


if __name__ == "__main__":
    main()
