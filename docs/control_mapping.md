# RingGuard control mapping (illustrative)

**Status: student prototype on synthetic data. This is not legal advice and not a compliance
assessment.** It shows how each RingGuard control *relates to* the kind of obligation found in
Indian AML/KYC instruments. Every statement about what an instrument requires is marked
**to be confirmed** unless it was checked against the instrument's official text. No clause or
section numbers are cited, because none were verified against the official text.

## 1. Instruments referred to

Names, numbers and dates were checked against official government or standards-body
websites on 2026-11-29. The content of each instrument was **not** reviewed in full.

| Instrument | What was verified, and where | Content reviewed? |
|---|---|---|
| The Prevention of Money-laundering Act, 2002 | Act No. 15 of 2003; enacted 17 Jan 2003; in force 1 Jul 2005 ([India Code record](https://www.indiacode.nic.in/handle/123456789/2036?sam_handle=123456789%2F1362); also hosted by [FIU-IND](https://fiuindia.gov.in/files/AML_Legislation/pmla_2002.html)) | No: to be confirmed |
| The Prevention of Money-laundering (Maintenance of Records) Rules, 2005 | Exists and is hosted by [India Code](https://upload.indiacode.nic.in/showfile?actid=AC_CEN_2_2_00035_200315_1517807326550&amp=&amp=&filename=The+Prevention+of+Money-laundering+%28Maintenance+of+Records%29+Rules%2C+2005.pdf&type=rule) and [FIU-IND](https://fiuindia.gov.in/files/AML_Legislation/notification.html); amended several times since 2005 | No: to be confirmed |
| RBI Master Direction: Know Your Customer (KYC) Direction, 2016 | Listed on the [RBI Master Directions page](https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=10292) with an "updated as on 14 August 2025" edition. A 2026 RBI draft appears to refer to "KYC Directions, 2025", so the **current title and edition are to be confirmed** | No: to be confirmed |
| RBI draft on suspected money mule accounts (2026) | A draft PDF on rbidocs.rbi.org.in was found in search results. It could not be opened (the site showed a human-verification page), so **its title, status and content are to be confirmed** | No |
| FIU-IND reporting (FINnet) | FIU-IND runs the FINnet / FINgate reporting system and publishes reporting-format guides and utilities ([FIU-IND reporting format guide](https://fiuindia.gov.in/pdfs/downloads/Reporting%20Format%20Guide%20Version%202.2.pdf)) | Format not reviewed: RingGuard drafts are **not** in FINnet format |
| The Digital Personal Data Protection Act, 2023 | Act No. 22 of 2023 ([Gazette of India](https://egazette.gov.in/WriteReadData/2023/248045.pdf), [MeitY](https://www.meity.gov.in/static/uploads/2024/06/2bf1f0e9f04e6fb4f8fef35e82c42aa5.pdf)). Commencement is by notification; **which provisions are in force is to be confirmed** | No: to be confirmed |
| PCI DSS | The PCI SSC lists v4.0.1 as the current version ([PCI SSC](https://www.pcisecuritystandards.org/standards/pci-dss/)); **re-check for a newer version** | No (only relevant if card data is stored; see §3) |

## 2. Detection and case-handling controls

"Relates to" describes the general *kind* of obligation and is **to be confirmed** against the
instrument text in every row.

| # | RingGuard control | Where (code / evidence) | Relates to (to be confirmed) | Gap in this prototype |
|---|---|---|---|---|
| C1 | Typology rules: rapid pass-through, fan-in, fan-out, short hold, cash-out-heavy, shared device, dormant burst, circular loops | `src/features.py` (`RULES`); `reports/phase3_rules_features.md` | Ongoing transaction monitoring for activity inconsistent with the customer profile (KYC Direction: to be confirmed); the 2026 RBI mule-account draft (to be confirmed) | Thresholds are illustrative priors, not calibrated to a real bank's risk appetite |
| C2 | Account risk scoring (XGBoost) with SHAP explanations per account | `src/model.py`; `reports/phase4_model.md`; dashboard "Why flagged" | Risk-based monitoring and the ability to justify why an account was flagged (to be confirmed) | Trained and tested on synthetic data only; see the model risk note |
| C3 | Ring clustering: links flagged accounts by money flows and shared devices into case records | `src/rings.py`; `reports/phase5_rings.md` | Identifying related accounts and the full chain of a suspicious flow before reporting (to be confirmed) | Ring boundaries are heuristic; Louvain can split or merge real rings |
| C4 | Case queue with analyst decisions (true positive / false positive / escalate) | `app/api.py`, `app/dashboard.py`, `src/cases.py` | Documented review of alerts before any report is made (to be confirmed) | No SLA timers. The PMLR deadline for STRs (reported in FIU-IND guidance as seven working days from forming the suspicion) is **to be confirmed** and is not tracked |
| C5 | Append-only, hash-chained audit log of every decision, draft and approval | `src/audit.py`, `src/db.py` (ORM events + SQLite triggers); `tests/test_audit_api.py` | Record keeping and an audit trail of decisions (PMLA / PML Rules record-keeping: to be confirmed; retention period: **to be confirmed**, since sources disagree) | No retention policy; the head hash is not anchored externally, so truncation of the newest entries is not detectable |
| C6 | STR **drafts** produced from case-database facts only, with maker-checker approval by a different human, enforced in the ORM and by database triggers | `src/assistant.py`, `src/db.py` (`STR_TRIGGERS`); `tests/test_assistant.py` | Internal review and authorisation before a report is filed with FIU-IND (to be confirmed) | Layout is illustrative and **not FIU-IND/FINnet-conformant**; nothing is filed; no principal-officer role |
| C7 | LLM guardrails: pseudonymised facts, no free text, output rejected on PII, invented numbers or decision language | `src/assistant.py` (`validate`, `case_facts`) | Data minimisation and purpose limitation for personal data (DPDP Act: to be confirmed); accuracy of reports | Live Claude path tested only against a mock unless stated otherwise in the README |
| C8 | Deterministic, reproducible pipeline with output fingerprints | `src/fingerprint.py`; `reports/phase6_determinism.md` | Model validation and reproducibility expectations (no specific instrument verified) | Not a substitute for independent model validation |

## 3. Data protection and payment-card scope

| Topic | RingGuard position |
|---|---|
| Personal data | All data is synthetic. Account, device and IP ids are random codes. If real data were used, the DPDP Act, 2023 and sector rules would apply (**to be confirmed**). |
| Data sent to an LLM | Only pseudonymised, structured case facts. No names, devices, IPs or analyst notes. The default engine is offline (no data leaves the machine). |
| Card data (PCI DSS) | RingGuard stores **no** card numbers, CVVs or track data. The guardrail rejects card-like numbers in LLM output. PCI DSS applies only if the system were deployed in an environment that stores, processes or transmits cardholder data. Which requirements would then apply is **to be confirmed** with a qualified assessor. |
| Access control | **Not implemented.** No authentication or roles; the analyst name is self-declared. A real deployment needs authenticated users and role separation (maker vs checker vs administrator). |

## 4. What would be needed before any real use

1. Legal and compliance review of every "to be confirmed" item against the current official texts.
2. Authentication, role-based access and segregation of duties tied to real identities.
3. FIU-IND reporting in the official format via the official channel, with a principal officer.
4. Calibration of rules and thresholds on real, lawfully obtained data, plus independent model validation.
5. Retention, monitoring and incident procedures; an external anchor for the audit-log head hash.
