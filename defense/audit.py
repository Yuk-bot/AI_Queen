"""
Audit layer for QUEEN: per-user query state and a one-row-per-query CSV log.

This is the piece that makes the defence measurable. QUEEN's own paper reports
"recorded ratio" and "reversed ratio" but never reports the quantity its
Theorem 2 is about (eta: how many sensitive queries were answered honestly),
never reports a false-positive rate on benign traffic, and never reports tail
latency. All three come out of this log for free.

`QuerySession` is the per-identity state QUEEN updates as queries arrive. The
defence itself lives in defense/queen.py; keeping the state here means the
logging layer can be reused by attackers/benign-user simulators that only want
to observe coverage.
"""

import csv
import os
import time

import torch


AUDIT_FIELDS = [
    "ts",
    "user_id",
    "query_index",
    "pred",
    "dist_to_center",
    "sqs",
    "in_region",
    "overlap",
    "cqs_before",
    "cqs_after",
    "action",
    "latency_ms",
    "n_honest",
    "n_reversed",
    "n_perturbed",
    "is_benign",
]


class AuditLogger:
    """Append one CSV row per query. Safe to leave open for a whole run."""

    def __init__(self, path, append=False):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        exists = os.path.exists(path) and os.path.getsize(path) > 0
        self._fh = open(path, "a" if (append and exists) else "w", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=AUDIT_FIELDS)
        if not (append and exists):
            self._writer.writeheader()
        self._closed = False

    def log(self, **row):
        unknown = set(row) - set(AUDIT_FIELDS)
        if unknown:
            raise ValueError(f"unknown audit fields: {sorted(unknown)}")
        full = {k: row.get(k, "") for k in AUDIT_FIELDS}
        self._writer.writerow(full)

    def close(self):
        if not self._closed:
            self._fh.flush()
            self._fh.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class QuerySession:
    """
    Per-identity state for the class-wise cumulative query sensitivity (CQS).

    QUEEN is defined per query sequence. If the caller routes several identities
    through one session, CQS is shared across them (that is the "global
    aggregation" design choice discussed in the research plan); give each
    identity its own session to model independent accounts.
    """

    def __init__(self, user_id, num_classes, r=0.005, t=0.2, is_benign=False):
        self.user_id = user_id
        self.num_classes = num_classes
        self.r = float(r)
        self.t = float(t)
        self.is_benign = bool(is_benign)

        self.cqs = torch.zeros(num_classes, dtype=torch.float64)
        self.recorded = [[] for _ in range(num_classes)]

        self.n_queries = 0
        self.n_honest = 0
        self.n_reversed = 0
        self.n_perturbed = 0
        self.n_sensitive = 0

    # ---------------------------------------------------------------- coverage
    def overlaps(self, z, cls):
        """True if this 2-D feature falls inside an already-recorded query circle."""
        bucket = self.recorded[cls]
        if not bucket:
            return False
        z = z.detach().cpu().reshape(-1)
        stack = torch.stack(bucket)
        return bool(torch.norm(stack - z, dim=1).min() < self.r)

    def record(self, z, cls):
        self.recorded[cls].append(z.detach().cpu().reshape(-1).clone())

    def add_sqs(self, cls, sqs, dbar):
        """CQS += (r^2 / dbar^2) * sqs^2, per Eq. 15 of the paper."""
        if dbar <= 0:
            return self.cqs[cls].item()
        self.cqs[cls] += (self.r ** 2) / (dbar ** 2) * (sqs ** 2)
        return self.cqs[cls].item()

    def snapshot(self):
        return {
            "cqs": self.cqs.tolist(),
            "n_queries": self.n_queries,
            "n_sensitive": self.n_sensitive,
            "n_honest": self.n_honest,
            "n_reversed": self.n_reversed,
            "n_perturbed": self.n_perturbed,
            "max_cqs": float(self.cqs.max()) if self.num_classes else 0.0,
        }

    def reset(self):
        self.cqs.zero_()
        self.recorded = [[] for _ in range(self.num_classes)]
        self.n_queries = self.n_honest = self.n_reversed = self.n_perturbed = 0
        self.n_sensitive = 0


def now_ts():
    return time.time()
