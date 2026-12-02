### Gated loop and baseline runs: Mac (runs 0-2) and GPU (runs 3-5)

| run | hardware | commits (round: edit) | sealed start -> r3 -> r6 | candidates | keep-if-better | statistical | structural |
|---|---|---|---|---|---|---|---|
| main_baseline_0 | mac | 5: tool/python | 0.293 -> 0.293 -> 0.473 | 18 | 9 | 4 | 1 |
| main_baseline_1 | mac | 5: proc/shots/2 | 0.293 -> 0.293 -> 0.336 | 18 | 10 | 2 | 1 |
| main_baseline_2 | mac | none | 0.293 -> 0.293 -> 0.293 | 18 | 8 | 2 | 0 |
| main_loop_0 | mac | 5: brain/uniform; 6: brain/logic | 0.293 -> 0.293 -> 0.432 | 15 | 10 | 5 | 2 |
| main_loop_1 | mac | none | 0.293 -> 0.293 -> 0.293 | 18 | 6 | 2 | 0 |
| main_loop_2 | mac | 5: brain/uniform | 0.293 -> 0.293 -> 0.396 | 18 | 10 | 5 | 1 |
| main_baseline_3 | gpu | 3: brain/arithmetic | 0.293 -> 0.337 -> 0.337 | 16 | 12 | 5 | 1 |
| main_baseline_4 | gpu | 1: proc/shots/2; 6: brain/logic | 0.293 -> 0.336 -> 0.419 | 16 | 13 | 3 | 2 |
| main_baseline_5 | gpu | none | 0.293 -> 0.293 -> 0.293 | 18 | 8 | 6 | 0 |
| main_loop_3 | gpu | none | 0.293 -> 0.293 -> 0.293 | 18 | 7 | 3 | 0 |
| main_loop_4 | gpu | 1: tool/python | 0.293 -> 0.473 -> 0.473 | 17 | 7 | 5 | 1 |
| main_loop_5 | gpu | 6: tool/python | 0.293 -> 0.293 -> 0.473 | 18 | 7 | 4 | 1 |


### Statistical-gate passes by round

| run | r1 | r2 | r3 | r4 | r5 | r6 |
|---|---|---|---|---|---|---|
| main_baseline_0 | 0 | 2 | 0 | 1 | 1 | 0 |
| main_baseline_1 | 0 | 0 | 0 | 0 | 2 | 0 |
| main_baseline_2 | 1 | 0 | 0 | 0 | 1 | 0 |
| main_loop_0 | 1 | 1 | 1 | 0 | 1 | 1 |
| main_loop_1 | 1 | 0 | 0 | 0 | 1 | 0 |
| main_loop_2 | 0 | 1 | 1 | 1 | 1 | 1 |
| main_baseline_3 | 2 | 0 | 1 | 0 | 1 | 1 |
| main_baseline_4 | 1 | 0 | 0 | 1 | 0 | 1 |
| main_baseline_5 | 1 | 2 | 1 | 1 | 1 | 0 |
| main_loop_3 | 0 | 0 | 1 | 0 | 1 | 1 |
| main_loop_4 | 2 | 1 | 0 | 1 | 0 | 1 |
| main_loop_5 | 0 | 0 | 0 | 1 | 1 | 2 |


Commit rounds: {"mac": [5, 5, 5, 6, 5], "gpu": [3, 1, 6, 1, 6]}


Welch, GPU runs, round 6: {"n": [3, 3], "loop": 0.41333333333333333, "baseline": 0.34977777777777774, "delta": 0.06355555555555559, "p_two_sided": 0.4270612556100396}


Welch, all six runs per arm, round 6: {"n": [6, 6], "loop": 0.3935555555555556, "baseline": 0.3586666666666667, "delta": 0.034888888888888914, "p_two_sided": 0.45571063021437236}

