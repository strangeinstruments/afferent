# Afferent — `v0.1.0-alpha.2`: Automatic De-Lock & Multi-Seed Validation

**Change:** Added automatic de-lock after `>= 2` `RHYTHM_BREAK` violations (resetting `periodic_locked`, `lock_stage`, `iois`, and `next_expected_t`; decremented by `1` on matching beats).

## Validation Results (48 Unseen 180 s Episodes = 2.4 Hours Simulated)
| Seed | Accuracy | False Alarms | Missed | Sim. Invocations | Auto De-Locks |
| --- | --- | --- | --- | --- | --- |
| `202604` (Exp. 004 baseline) | `11/12` (`91.7%`) | `1` | `0` | **`61`** *(was `161`)* | `1` |
| `777008` (unseen) | `11/12` (`91.7%`) | `1` | `0` | **`27`** | `1` |
| `777009` (unseen) | `12/12` (`100.0%`) | `0` | `0` | **`22`** | `0` |
| `777010` (unseen) | `11/12` (`91.7%`) | `1` | `0` | **`43`** | `1` |
| **Total** | **`45/48` (`93.8%`)** | `3` | **`0`** (`100%` recall) | `153` | `3` |

## Impact on Seed `202604` (vs. `v0.1.0-alpha.1`)
- **Estimated tokens (`ceil(len(text)/4.0)` proxy):** `14,695 → 5,571` (**`-62.1%`**, `2.24×` fewer than 1 Hz batched raw features `12,464`).
- **Simulated decision invocations:** `161 → 61` (**`-62.1%`**, below 30 s polling baseline `72`).
- **Evidence fetches:** `96 → 37` (**`-61.5%`**).
- **Unit tests:** `7/7` passing (`0.240 s`), including new regression test `test_auto_delock_and_reacquisition`.

> **Measurement caveat:** Token counts above are **character-length proxies** (`ceil(len(text)/4.0)`), and invocations are **simulated deterministic decision opportunities** — **not** measured production LLM tokenizer usage or API billing.
