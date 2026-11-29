"""Column names shared by every RingGuard module.

The first six transaction columns are the cross-project shared schema and must never be renamed.
Every ground-truth (label) column starts with ``gt_`` so feature code can drop them in one line.
"""

# Shared schema (identical across projects)
TXN_ID = "txn_id"
TIMESTAMP = "timestamp"  # UTC, ISO 8601 string, e.g. 2026-01-01T04:30:00Z
SENDER = "sender_id"
RECEIVER = "receiver_id"
AMOUNT = "amount"  # INR
TYPE = "type"

SHARED_COLUMNS = [TXN_ID, TIMESTAMP, SENDER, RECEIVER, AMOUNT, TYPE]

# Extra observable columns
DEVICE = "device_id"  # device the sender used
IP = "ip_id"  # IP the sender used

# Ground truth: never use as features
GT_IS_FRAUD = "gt_is_fraud"
GT_RING_ID = "gt_ring_id"
GT_TYPOLOGY = "gt_typology"
GT_IS_MULE = "gt_is_mule"
GT_ROLE = "gt_role"

TXN_COLUMNS = SHARED_COLUMNS + [DEVICE, IP, GT_IS_FRAUD, GT_RING_ID, GT_TYPOLOGY]

TXN_TYPES = ["P2P", "P2M", "SALARY", "BILL", "CASH_OUT"]

TYPOLOGIES = [
    "fan_in_fan_out",
    "layering_chain",
    "circular_flow",
    "rapid_pass_through",
    "shared_device_cluster",
    "dormant_then_active",
]


def drop_ground_truth(df):
    """Return df without any gt_* column (use before building features)."""
    return df[[c for c in df.columns if not c.startswith("gt_")]]
