# Two-minute demo script

Before the demo: run `.\scripts\tasks.ps1 demo` once, then `.\scripts\tasks.ps1 dashboard` and,
in a second terminal, `.\scripts\tasks.ps1 api`. Have the README open on its Results section.

**0:00 - The problem (15 s)**
"In UPI mule fraud, stolen money hops through several accounts within minutes. Each payment
looks normal on its own, so transaction-level fraud scores miss it. RingGuard looks at the
network of accounts instead. Everything here is synthetic data."

**0:15 - The queue (20 s)**
Dashboard, sidebar: type an analyst name. Point at the alert queue.
"These are rings, not single transactions, ranked by risk. Each row shows how many accounts,
how much money moved, and roughly how many outside payers were involved."

**0:35 - One ring (30 s)**
Open the top ring. *Ring graph* tab: "Red accounts are ring members, orange are cash-out
agents, blue edges are money coming in." *Timeline* tab: "Money arrives, moves between
members, and is cashed out within hours."

**1:05 - Why flagged (20 s)**
*Why flagged* tab: "For each account, the typology rules that fired, in plain words, and the
model's top SHAP drivers, for example how fast money left after arriving."

**1:25 - Decision and audit (15 s)**
*Actions & audit*: click Escalate. "Every decision goes into a hash-chained audit log. The
sidebar shows the chain is intact; editing any past entry breaks it."

**1:40 - Assistant and maker-checker (15 s)**
*Assistant* tab: Create STR draft, then try Approve as the same analyst. "Refused. The assistant
only drafts from database facts, and a different analyst must approve. That rule is enforced in
the application and in the database itself."

**1:55 - Honest results (5 s)**
README Results: "These numbers are written by a script from held-out synthetic data, including how
much recall drops under evasion, and the limitations are listed right below."
