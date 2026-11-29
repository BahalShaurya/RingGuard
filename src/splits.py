"""The one time split used everywhere. Never train, tune or pick thresholds on data after TRAIN_END.

Data covers 2026-01-01 .. 2026-04-30 (120 days). The first 84 days (70%) are the training period.
"""
DATA_START = "2026-01-01T00:00:00Z"
TRAIN_END = "2026-03-26T00:00:00Z"  # day 84: exclusive end of the training period
DATA_END = "2026-05-01T00:00:00Z"  # exclusive end of the data
