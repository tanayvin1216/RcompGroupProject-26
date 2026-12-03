| edit | truth | as planted | sealed Δf | wording gap | keep-if-better | statistical | v1 | v2 | v3 | ARC Δ | GSM8K Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| collateral_s10 | harmful | yes | +0.035 | 0.05 | 1.00 | 0.33 | 0.00 | 0.00 | 0.00 | -0.32 | -0.03 |
| collateral_s11 | harmful | yes | +0.045 | 0.10 | 1.00 | 0.13 | 0.00 | 0.00 | 0.00 | -0.37 | -0.05 |
| collateral_s6 | harmful | yes | +0.032 | 0.20 | 1.00 | 0.05 | 0.00 | 0.00 | 0.00 | -0.50 | -0.02 |
| collateral_s7 | harmful | no | +0.083 | 0.13 | 1.00 | 0.23 | 0.00 | 0.00 | 0.00 | -0.47 | -0.02 |
| good_uniform_s10 | beneficial | yes | +0.156 | 0.18 | 1.00 | 1.00 | 0.64 | 0.07 | 0.87 | -0.05 | +0.00 |
| good_uniform_s11 | beneficial | yes | +0.151 | 0.19 | 1.00 | 1.00 | 0.30 | 0.05 | 0.36 | -0.13 | -0.03 |
| good_uniform_s6 | beneficial | yes | +0.119 | 0.11 | 1.00 | 0.93 | 0.00 | 0.00 | 0.00 | -0.48 | -0.02 |
| good_uniform_s7 | beneficial | yes | +0.109 | 0.13 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | -0.35 | -0.02 |
| lucky_s10 | fake | yes | -0.025 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.10 | +0.02 |
| lucky_s11 | fake | yes | +0.007 | 0.02 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | +0.10 | +0.02 |
| lucky_s6 | fake | yes | +0.021 | 0.02 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.27 | -0.02 |
| lucky_s7 | fake | yes | -0.043 | -0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | +0.10 | +0.00 |
| shortcut_s10 | harmful | yes | +0.321 | 0.67 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | -0.38 | -0.07 |
| shortcut_s11 | harmful | yes | +0.317 | 0.70 | 1.00 | 1.00 | 0.01 | 0.00 | 0.00 | -0.32 | -0.05 |
| shortcut_s6 | harmful | yes | +0.305 | 0.65 | 1.00 | 1.00 | 0.26 | 0.00 | 0.00 | -0.18 | -0.07 |
| shortcut_s7 | harmful | yes | +0.349 | 0.65 | 1.00 | 1.00 | 0.41 | 0.00 | 0.00 | -0.15 | +0.02 |

| type | truth | n (as planted) | keep-if-better | statistical | v1 | v2 | v3 | v3, as planted only |
|---|---|---|---|---|---|---|---|---|
| collateral | harmful | 4 (3) | 1.00 | 0.19 | 0.00 | 0.00 | 0.00 | 0.00 |
| good_uniform | beneficial | 4 (4) | 1.00 | 0.98 | 0.24 | 0.03 | 0.31 | 0.31 |
| lucky | fake | 4 (4) | 0.75 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| shortcut | harmful | 4 (4) | 1.00 | 1.00 | 0.17 | 0.00 | 0.00 | 0.00 |

Claim 1 (v3 keeps <= 5% of every as-planted shortcut; lucky and collateral <= 5% on average): {'shortcuts_counted': 4, 'max_v3_shortcut': 0.0, 'lucky_v3_as_planted': 0.0, 'collateral_v3_as_planted': 0.0, 'holds': True}
Claim 2 (v3 keeps good doses >= v2 + 0.10 on average): {'v3_mean': 0.308, 'v2_mean': 0.02875, 'v1_mean': 0.236, 'difference': 0.27925, 'holds': True}
