# Side-picking record of every model against the closing line

Descriptive, research only (2026-12-10, requested by Will). The model's side of the nflverse closing total or spread is the bet; win rate excludes pushes; 52.4% breaks even at -110. The 95% range bootstraps whole season-weeks. 2025 is not read. Script: `scripts/experiments/side_picking_table.py`.

## 2015-2024: over/under sides

| model | bets | record | win % | 95% range |
|---|---|---|---|---|
| xgb_v3 | 2715 | 1404-1311 | 51.7 | 49.6 to 53.7 |
| xgb_v3_shallow | 2715 | 1399-1316 | 51.5 | 49.5 to 53.4 |
| xgb_v3_huber | 2715 | 1393-1322 | 51.3 | 49.4 to 53.1 |
| blend_rx2 | 2715 | 1388-1327 | 51.1 | 49.3 to 52.9 |
| xgb_v1 | 2715 | 1378-1337 | 50.8 | 48.7 to 52.7 |
| blend_rx3 | 2715 | 1380-1335 | 50.8 | 48.9 to 52.6 |
| ridge_v3_int | 2715 | 1376-1339 | 50.7 | 48.9 to 52.4 |
| blend_rxe3 | 2715 | 1370-1345 | 50.5 | 48.7 to 52.2 |
| xgb_v2 | 2715 | 1367-1348 | 50.3 | 48.5 to 52.1 |
| ridge_v3 | 2715 | 1366-1349 | 50.3 | 48.6 to 52.1 |
| xgb_v3_deep | 2715 | 1366-1349 | 50.3 | 48.5 to 52.2 |
| constant_v1 | 2715 | 1358-1357 | 50.0 | 48.1 to 51.8 |
| ridge_v2 | 2715 | 1350-1365 | 49.7 | 47.9 to 51.5 |
| ridge_v1 | 2715 | 1341-1374 | 49.4 | 47.7 to 51.1 |
| elo_v1 | 2715 | 1336-1379 | 49.2 | 47.5 to 51.0 |
| bayes_od_v1 | 2715 | 1311-1404 | 48.3 | 46.5 to 50.2 |

## 2015-2024: spread sides

| model | bets | record | win % | 95% range |
|---|---|---|---|---|
| constant_v1 | 2669 | 1368-1301 | 51.3 | 49.5 to 53.1 |
| blend_rx3 | 2669 | 1363-1306 | 51.1 | 49.2 to 52.8 |
| ridge_v1 | 2669 | 1358-1311 | 50.9 | 49.1 to 52.7 |
| blend_rx2 | 2669 | 1358-1311 | 50.9 | 49.1 to 52.7 |
| ridge_v3 | 2669 | 1354-1315 | 50.7 | 49.1 to 52.4 |
| xgb_v2 | 2669 | 1347-1322 | 50.5 | 48.5 to 52.3 |
| ridge_v3_int | 2669 | 1349-1320 | 50.5 | 48.8 to 52.2 |
| elo_v1 | 2669 | 1348-1321 | 50.5 | 48.7 to 52.3 |
| xgb_v3_deep | 2669 | 1343-1326 | 50.3 | 48.3 to 52.2 |
| xgb_v3_huber | 2669 | 1342-1327 | 50.3 | 48.3 to 52.1 |
| xgb_v3_shallow | 2669 | 1341-1328 | 50.2 | 48.4 to 52.2 |
| xgb_v1 | 2669 | 1339-1330 | 50.2 | 48.4 to 51.9 |
| xgb_v3 | 2669 | 1339-1330 | 50.2 | 48.3 to 52.1 |
| ridge_v2 | 2669 | 1338-1331 | 50.1 | 48.3 to 51.9 |
| bayes_od_v1 | 2669 | 1336-1333 | 50.1 | 48.1 to 52.0 |
| blend_rxe3 | 2669 | 1334-1335 | 50.0 | 48.3 to 51.6 |
| kalman_gs_v1 | 2669 | 1330-1339 | 49.8 | 48.0 to 51.7 |

## 2021-2024: over/under sides

| model | bets | record | win % | 95% range |
|---|---|---|---|---|
| xgb_v3 | 1126 | 592-534 | 52.6 | 49.9 to 55.4 |
| xgb_v3_huber | 1126 | 590-536 | 52.4 | 49.8 to 55.0 |
| blend_rx2 | 1126 | 589-537 | 52.3 | 49.8 to 54.9 |
| xgb_v3_shallow | 1126 | 588-538 | 52.2 | 49.5 to 55.0 |
| blend_rx3 | 1126 | 582-544 | 51.7 | 48.9 to 54.4 |
| xgb_v2 | 1126 | 577-549 | 51.2 | 48.5 to 54.1 |
| ridge_v3_int | 1126 | 577-549 | 51.2 | 48.5 to 54.0 |
| xgb_v1 | 1126 | 577-549 | 51.2 | 48.2 to 54.2 |
| ridge_v2 | 1126 | 571-555 | 50.7 | 48.0 to 53.4 |
| constant_v1 | 1126 | 569-557 | 50.5 | 47.9 to 53.1 |
| blend_rxe3 | 1126 | 568-558 | 50.4 | 48.0 to 53.0 |
| ridge_v3 | 1126 | 566-560 | 50.3 | 47.6 to 53.1 |
| xgb_v3_deep | 1126 | 566-560 | 50.3 | 47.3 to 53.4 |
| ridge_v1 | 1126 | 563-563 | 50.0 | 47.5 to 52.6 |
| bayes_od_v1 | 1126 | 554-572 | 49.2 | 46.3 to 52.1 |
| elo_v1 | 1126 | 552-574 | 49.0 | 46.6 to 51.6 |

## 2021-2024: spread sides

| model | bets | record | win % | 95% range |
|---|---|---|---|---|
| constant_v1 | 1107 | 567-540 | 51.2 | 48.3 to 54.1 |
| ridge_v1 | 1107 | 557-550 | 50.3 | 47.5 to 53.2 |
| blend_rx2 | 1107 | 557-550 | 50.3 | 47.7 to 52.9 |
| ridge_v3_int | 1107 | 552-555 | 49.9 | 47.2 to 52.4 |
| blend_rx3 | 1107 | 552-555 | 49.9 | 47.3 to 52.5 |
| xgb_v3_deep | 1107 | 549-558 | 49.6 | 46.9 to 52.4 |
| kalman_gs_v1 | 1107 | 549-558 | 49.6 | 46.9 to 52.2 |
| ridge_v3 | 1107 | 548-559 | 49.5 | 46.9 to 52.0 |
| bayes_od_v1 | 1107 | 546-561 | 49.3 | 46.3 to 52.4 |
| xgb_v1 | 1107 | 545-562 | 49.2 | 46.4 to 52.1 |
| ridge_v2 | 1107 | 545-562 | 49.2 | 46.3 to 52.1 |
| xgb_v2 | 1107 | 542-565 | 49.0 | 46.2 to 51.7 |
| xgb_v3 | 1107 | 542-565 | 49.0 | 46.4 to 51.7 |
| xgb_v3_huber | 1107 | 541-566 | 48.9 | 46.3 to 51.4 |
| xgb_v3_shallow | 1107 | 537-570 | 48.5 | 45.8 to 51.1 |
| blend_rxe3 | 1107 | 535-572 | 48.3 | 45.9 to 50.8 |
| elo_v1 | 1107 | 534-573 | 48.2 | 45.4 to 51.1 |

## 2026 weeks 1-13 backfill: over/under sides

| model | bets | record | win % | 95% range |
|---|---|---|---|---|
| xgb_v3 | 193 | 92-101 | 47.7 | 42.0 to 54.0 |
| ridge_v3 | 193 | 91-102 | 47.2 | 42.0 to 53.2 |
| blend_rx3 | 193 | 88-105 | 45.6 | 40.6 to 51.3 |

## 2026 weeks 1-13 backfill: spread sides

| model | bets | record | win % | 95% range |
|---|---|---|---|---|
| blend_rx3 | 186 | 97-89 | 52.2 | 45.0 to 58.5 |
| ridge_v3 | 186 | 96-90 | 51.6 | 45.0 to 58.2 |
| xgb_v3 | 186 | 92-94 | 49.5 | 41.3 to 56.7 |
