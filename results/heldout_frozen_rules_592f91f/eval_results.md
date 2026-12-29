Eval set: 90 synthetic postings (48 de, 42 en); reference date 2026-11-15. NER available: True.

#### Split: heldout (n=24 postings)

| Field | support | rules P / R / F1 | hybrid (rules+NER) P / R / F1 |
|---|---|---|---|
| role_type | 20 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| hours_per_week | 14 | 1.00 / 0.93 / 0.96 | 1.00 / 0.93 / 0.96 |
| salary | 22 | 0.91 / 0.91 / 0.91 | 0.91 / 0.91 / 0.91 |
| deadline | 11 | 1.00 / 0.73 / 0.84 | 1.00 / 0.73 / 0.84 |
| location | 22 | 1.00 / 0.36 / 0.53 | 0.93 / 0.59 / 0.72 |
| remote_policy | 9 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| languages (name) | 32 | 1.00 / 0.97 / 0.98 | 1.00 / 0.97 / 0.98 |
| languages (name+CEFR) | 32 | 1.00 / 0.97 / 0.98 | 1.00 / 0.97 / 0.98 |
| micro-avg (6 scalar fields + lang name+CEFR) | 130 | 0.98 / 0.84 / 0.90 | 0.97 / 0.88 / 0.92 |

#### Split: dev (n=66 postings)

| Field | support | rules P / R / F1 | hybrid (rules+NER) P / R / F1 |
|---|---|---|---|
| role_type | 64 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| hours_per_week | 49 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| salary | 55 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| deadline | 34 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| location | 61 | 1.00 / 0.64 / 0.78 | 1.00 / 0.79 / 0.88 |
| remote_policy | 36 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| languages (name) | 86 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| languages (name+CEFR) | 86 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| micro-avg (6 scalar fields + lang name+CEFR) | 385 | 1.00 / 0.94 / 0.97 | 1.00 / 0.97 / 0.98 |

#### Split: all (n=90 postings)

| Field | support | rules P / R / F1 | hybrid (rules+NER) P / R / F1 |
|---|---|---|---|
| role_type | 84 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| hours_per_week | 63 | 1.00 / 0.98 / 0.99 | 1.00 / 0.98 / 0.99 |
| salary | 77 | 0.97 / 0.97 / 0.97 | 0.97 / 0.97 / 0.97 |
| deadline | 45 | 1.00 / 0.93 / 0.97 | 1.00 / 0.93 / 0.97 |
| location | 83 | 1.00 / 0.57 / 0.72 | 0.98 / 0.73 / 0.84 |
| remote_policy | 45 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| languages (name) | 118 | 1.00 / 0.99 / 1.00 | 1.00 / 0.99 / 1.00 |
| languages (name+CEFR) | 118 | 1.00 / 0.99 / 1.00 | 1.00 / 0.99 / 1.00 |
| micro-avg (6 scalar fields + lang name+CEFR) | 515 | 1.00 / 0.92 / 0.95 | 0.99 / 0.94 / 0.97 |
