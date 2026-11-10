"""
QUEEN online defence.

Implements the two components from Chen et al., "QUEEN: Query Unlearning
against Model Extraction" (arXiv:2407.01251, IEEE TIFS 2025):

  1. Sensitivity measurement
       - single query sensitivity (SQS) = erfc distance of the query's 2-D
         feature from its predicted class's cluster center (Eq. 14)
       - cumulative query sensitivity (CQS) = ratio of queried area to the
         sensitive area, accumulated class-wise (Eq. 15)

  2. Output perturbation
       - gradient reverse once a class's CQS crosses the threshold: return
         y~ = project_simplex(2 * y_shadow - y_clean) (Eq. 17-18). This applies
         to every subsequent query for that class, including out-of-region
         ones, per the ordering stated in Sec. IV-A.
       - feature perturbation below the threshold for queries outside the
         sensitive region: move the feature toward the nearest *other* class
         center, stopping just before the argmax flips (Algorithm 4)

The paper's four conditions (Sec. IV-C) are reproduced exactly:

  Cond. A  out of region                        -> feature perturbation
  Cond. B  in region, overlaps, CQS > t         -> gradient reverse
  Cond. C  in region, no overlap, CQS <= t      -> normal output
  Cond. D  in region, overlaps, CQS <= t        -> normal output

Deviations from the paper, all deliberate and documented:

  * Feature perturbation runs a binary search on the victim's feature vector
    instead of the paper's step-and-check loop. Because the classifier head is
    linear, the argmax can flip at most once along the line, so the search is
    exact and has a bounded number of forward passes (important for tail
    latency).
  * The paper says "move toward the most distant center" in prose but
    Algorithm 4 moves away from it. Moving toward the nearest *other* center is
    the version that reliably reaches a decision boundary, which is the stated
    intent ("appear at the edge of the two most irrelevant classes").
  * Overlapping queries do not add coverage (a duplicate query carries no new
    information), which is the operational reading of Algorithm 2/3. Below the
    threshold they are answered normally (Cond. D); `overlap_honest=False`
    turns that into perturbation and is kept as an ablation.

Everything is measured and logged by defense/audit.py so the cost of the
defence is visible rather than assumed.
"""

import os
import time

import torch

from config import CFG
from defense.audit import now_ts


class QueenDefense:
    def __init__(
        self,
        victim,
        mapping_net,
        centers_2d,
        avg_dist_2d,
        centers_feat,
        avg_dist_feat,
        shadow_models,
        t=None,
        r=None,
        shadow_sample=None,
        reverse_iters=None,
        reverse_lr=None,
        line_search_steps=None,
        overlap_honest=None,
        device=None,
    ):
        self.device = torch.device(device or CFG.DEVICE)
        self.victim = victim.to(self.device).eval()
        self.mapping = mapping_net.to(self.device).eval()

        self.centers_2d = centers_2d.to(self.device).float()
        self.avg_dist_2d = avg_dist_2d.to(self.device).float()
        self.centers_feat = centers_feat.to(self.device).float()
        self.avg_dist_feat = avg_dist_feat.to(self.device).float()

        self.shadows = [m.to(self.device).eval() for m in shadow_models]

        self.t = float(CFG.QUEEN_T if t is None else t)
        self.r = float(CFG.QUEEN_R if r is None else r)
        self.shadow_sample = int(CFG.QUEEN_SHADOW_SAMPLE if shadow_sample is None else shadow_sample)
        self.reverse_iters = int(CFG.QUEEN_REVERSE_ITERS if reverse_iters is None else reverse_iters)
        self.reverse_lr = float(CFG.QUEEN_REVERSE_LR if reverse_lr is None else reverse_lr)
        self.line_search_steps = int(
            CFG.QUEEN_LINE_SEARCH_STEPS if line_search_steps is None else line_search_steps
        )
        self.overlap_honest = bool(
            CFG.QUEEN_OVERLAP_HONEST if overlap_honest is None else overlap_honest
        )

        if self.shadows:
            self.shadow_sample = max(1, min(self.shadow_sample, len(self.shadows)))

    def new_session(self, user_id, t=None, r=None, is_benign=False):
        """Create per-identity state using this defence's defaults."""
        from defense.audit import QuerySession

        return QuerySession(
            user_id,
            num_classes=int(self.centers_2d.shape[0]),
            r=self.r if r is None else r,
            t=self.t if t is None else t,
            is_benign=is_benign,
        )

    # ------------------------------------------------------------ measurement
    @torch.no_grad()
    def _measure(self, feat, pred):
        z = self.mapping(feat).reshape(-1)
        center = self.centers_2d[pred]
        dbar = float(self.avg_dist_2d[pred].item())
        d = float(torch.norm(z - center).item())

        in_region = d < dbar
        if in_region and dbar > 0:
            sqs = float(0.5 * torch.special.erfc(torch.tensor((d - dbar) / dbar)).item())
        else:
            sqs = 0.0
        return z, d, dbar, sqs, in_region

    # ------------------------------------------------------------ perturbations
    @torch.no_grad()
    def _gradient_reverse(self, x, clean_probs):
        """y~ = project_simplex(2 * y_shadow - y_clean), maximizing cosine (Eq. 18)."""
        if not self.shadows:
            return self._project_cosine(1.0 - clean_probs)

        idx = torch.randperm(len(self.shadows))[: self.shadow_sample].tolist()
        shadow_probs = torch.stack([torch.softmax(m(x), dim=1).reshape(-1) for m in (self.shadows[i] for i in idx)])
        y_shadow = shadow_probs.mean(dim=0)
        target = 2.0 * y_shadow - clean_probs
        return self._project_cosine(target)

    def _project_cosine(self, target):
        """
        Maximize cos(y, target) subject to y on the probability simplex.

        Projected gradient ascent, ~30 iterations on a 10-dim vector. The paper
        formulates the same constrained optimization (Eq. 18); we avoid adding
        a scipy dependency for it.
        """
        target = target.reshape(-1).float()
        if float(torch.norm(target)) < 1e-12:
            return torch.full_like(target, 1.0 / target.numel())

        y = self._project_simplex(target)
        for _ in range(self.reverse_iters):
            y_norm = torch.norm(y).clamp_min(1e-12)
            v_norm = torch.norm(target).clamp_min(1e-12)
            cos = torch.dot(y, target) / (y_norm * v_norm)
            grad = (target / v_norm - cos * (y / y_norm)) / y_norm
            y = self._project_simplex(y + self.reverse_lr * grad)
        return y

    @staticmethod
    def _project_simplex(v):
        """Euclidean projection onto {y >= 0, sum(y) = 1} (Duchi et al., 2008)."""
        n = v.numel()
        u, _ = torch.sort(v, descending=True)
        cssv = torch.cumsum(u, dim=0) - 1.0
        ind = torch.arange(1, n + 1, dtype=v.dtype, device=v.device)
        cond = u - cssv / ind > 0
        rho = ind[cond][-1].long()
        theta = cssv[cond][-1] / rho.to(v.dtype)
        return torch.clamp(v - theta, min=0.0)

    @torch.no_grad()
    def _feature_perturb(self, feat, pred):
        """
        Move the feature toward the nearest other class center, stopping just
        before the argmax flips, then return the softmax there (Algorithm 4).
        """
        feat = feat.reshape(1, -1)
        distances = torch.norm(self.centers_feat - feat, dim=1)
        distances[pred] = float("inf")
        other = int(torch.argmin(distances).item())

        direction = self.centers_feat[other] - feat
        lo, hi = 0.0, 1.0
        for _ in range(self.line_search_steps):
            mid = 0.5 * (lo + hi)
            logits = self.victim.feat_to_logits(feat + mid * direction)
            if int(logits.argmax(dim=1).item()) == pred:
                lo = mid
            else:
                hi = mid

        perturbed = feat + lo * direction
        return torch.softmax(self.victim.feat_to_logits(perturbed), dim=1).reshape(-1)

    # ------------------------------------------------------------ main entry
    @torch.no_grad()
    def process(self, x, session, logger=None, is_benign=None):
        """
        Answer one query for `session`.

        x: (1, C, H, W) or (C, H, W) tensor, already normalised.
        Returns a dict describing the decision (and the returned probabilities).
        """
        t0 = time.perf_counter()

        if x.dim() == 3:
            x = x.unsqueeze(0)
        x = x.to(self.device)

        feat = self.victim.get_feats(x)
        clean_probs = self.victim.feat_to_softmax(feat).reshape(-1)
        pred = int(clean_probs.argmax().item())

        z, d, dbar, sqs, in_region = self._measure(feat, pred)
        overlap = session.overlaps(z, pred) if in_region else False
        cqs_before = float(session.cqs[pred].item())

        if in_region and not overlap:
            session.n_sensitive += 1
            session.record(z, pred)
            cqs_after = session.add_sqs(pred, sqs, dbar)
        else:
            cqs_after = cqs_before

        # ---- decide the response
        #
        # The paper (Sec. IV-A) states the ordering: "If the CQS of the
        # predicted class of the query does not exceed the threshold, the
        # defender will perturb the query in the feature space ... If the CQS
        # exceeds the threshold, the defender launches gradient reverse."
        # Its four-condition list (Cond. A-D) enumerates every combination
        # except (in-region, not overlapping, over-threshold); grouping Cond. A
        # and B as "perturbed" means the threshold test dominates. So it is
        # checked first: once a class is flagged, *every* further query for it
        # is reversed, including out-of-region ones.
        #
        # `overlap_honest` only decides the below-threshold, no-coverage case.
        # The paper returns the normal output there (Cond. D), which is the
        # default. Setting it False is our stricter ablation: an attacker who
        # clusters inputs in 2-D could otherwise harvest honest answers, since
        # the mapping collapses 128 dims to 2 and near-duplicates are common.
        if cqs_after > session.t:
            action = "gradient_reverse"
            out_probs = self._gradient_reverse(x, clean_probs)
            session.n_reversed += 1
        elif not in_region:
            action = "feature_perturb"
            out_probs = self._feature_perturb(feat, pred)
            session.n_perturbed += 1
        elif overlap and not self.overlap_honest:
            action = "feature_perturb"
            out_probs = self._feature_perturb(feat, pred)
            session.n_perturbed += 1
        else:
            action = "clean"
            out_probs = clean_probs
            session.n_honest += 1

        session.n_queries += 1
        latency_ms = (time.perf_counter() - t0) * 1000.0

        result = {
            "probs": out_probs,
            "clean_probs": clean_probs,
            "pred": pred,
            "out_pred": int(out_probs.argmax().item()),
            "dist": d,
            "sqs": sqs,
            "in_region": bool(in_region),
            "overlap": bool(overlap),
            "cqs_before": cqs_before,
            "cqs_after": cqs_after,
            "action": action,
            "latency_ms": latency_ms,
        }

        if logger is not None:
            logger.log(
                ts=now_ts(),
                user_id=session.user_id,
                query_index=session.n_queries - 1,
                pred=pred,
                dist_to_center=round(d, 6),
                sqs=round(sqs, 6),
                in_region=int(in_region),
                overlap=int(overlap),
                cqs_before=round(cqs_before, 6),
                cqs_after=round(cqs_after, 6),
                action=action,
                latency_ms=round(latency_ms, 4),
                n_honest=session.n_honest,
                n_reversed=session.n_reversed,
                n_perturbed=session.n_perturbed,
                is_benign=int(session.is_benign if is_benign is None else is_benign),
            )
        return result

    def process_batch(self, x, session, logger=None):
        return [self.process(xi, session, logger=logger) for xi in x]


# ---------------------------------------------------------------- loading
def _load_state(path, device):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"missing checkpoint: {path}\n"
            "Run victim/train_victim.py, defense/sensitivity.py and defense/shadow.py first."
        )
    return torch.load(path, map_location=device)


def load_queen(cfg=CFG, device=None, shadow_sample=None, t=None, r=None, overlap_honest=None):
    """Build a QueenDefense from the checkpoints produced by the training scripts."""
    from models.resnet import build_model
    from models.mapping_net import MappingNet
    from models.small_nets import build_shadow_model

    device = torch.device(device or cfg.DEVICE)

    victim = build_model(cfg.VICTIM_ARCH, cfg.NUM_CLASSES)
    victim.load_state_dict(_load_state(cfg.VICTIM_CKPT, device))
    victim = victim.to(device).eval()

    mapping = MappingNet(cfg.MAP_IN_DIM, cfg.MAP_OUT_DIM, cfg.MAP_NUM_LAYERS)
    mapping.load_state_dict(_load_state(cfg.MAPPING_NET_CKPT, device))
    mapping = mapping.to(device).eval()

    centers = _load_state(cfg.CENTERS_CKPT, device)
    if "centers_feat" not in centers:
        raise KeyError(
            f"{cfg.CENTERS_CKPT} has no 'centers_feat'. Re-run defense/sensitivity.py "
            "(it now caches 512-d centers for feature perturbation)."
        )

    shadows = []
    if os.path.isdir(cfg.SHADOW_DIR):
        for name in sorted(os.listdir(cfg.SHADOW_DIR)):
            if not name.endswith(".pt"):
                continue
            model = build_shadow_model(cfg.SHADOW_ARCH, cfg.NUM_CLASSES)
            model.load_state_dict(torch.load(os.path.join(cfg.SHADOW_DIR, name), map_location=device))
            shadows.append(model.to(device).eval())

    return QueenDefense(
        victim=victim,
        mapping_net=mapping,
        centers_2d=centers["centers"],
        avg_dist_2d=centers["avg_dist"],
        centers_feat=centers["centers_feat"],
        avg_dist_feat=centers["avg_dist_feat"],
        shadow_models=shadows,
        t=t,
        r=r,
        shadow_sample=shadow_sample,
        overlap_honest=overlap_honest,
        device=device,
    )
