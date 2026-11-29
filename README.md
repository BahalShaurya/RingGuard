# RingGuard

Graph-based money-mule and fraud-ring detection for UPI-style payments, built entirely on
**synthetic data** (no real customer data).

Status: under construction. Metrics will be written into this README by a reporting script;
no number here is typed by hand.

## Zero-cost by design

Everything runs locally for free: no paid API, cloud service or dataset is required. The LLM case
assistant works fully offline (template fallback, optionally a free local model); a paid Claude API
key is an optional extra and that path is only tested against a mock unless stated otherwise.

## Transaction schema (shared across projects)

| column | meaning |
|---|---|
| `txn_id` | unique transaction id |
| `timestamp` | UTC, ISO 8601 |
| `sender_id` | paying account |
| `receiver_id` | receiving account |
| `amount` | amount in INR |
| `type` | `P2P`, `P2M`, `SALARY`, `BILL`, `CASH_OUT` |

Extra columns (`device_id`, `ip_id`, ground-truth labels) are added alongside, never by renaming.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```
