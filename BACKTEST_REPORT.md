# Backtest Segnale POC — Report Event Study (3 Zone)
- **Data esecuzione:** 2027-01-01
- **Campione effettivo:** 6137 segnali su 466 aziende (Europa/Italia: 81 titoli, USA: 385 titoli)
- **Regola evento:** Drawdown 3Y <= -20%, liquidità >= 1M$/settimana, cooldown 26 settimane, costi 20 bps A/R.
- **Benchmark:** `SPY` per USA, `EXSA.DE` (STOXX Europe 600) per Europa/Italia.

## Verdetto Sintetico
> **FILTRO DI RISCHIO: il Cluster POC non genera extra-rendimento superiore, ma riduce sensibilmente il drawdown post-ingresso (MAE).**

- **Effetto Resistenza (Cluster POC − Sotto POC a 6M):** `-0.25% (t = -0.19, 152 mesi comuni)`
- **Effetto Supporto (Cluster POC − Sopra POC a 6M):** `-6.02% (t = -2.85, 155 mesi comuni)`
- **Drawdown mediano post-ingresso (MAE 6M):** Sopra `-13.0%` · Cluster `-11.2%` · Sotto `-13.8%`

![Risultati Backtest POC](backtest_poc_results.png)

## 1. Risultati Generali (2013–2025)
| Zona POC | N Trade | ExRet 3M | ExRet 6M | t-stat 6M | ExRet 12M | WinRate 6M | MAE Med 6M | MAE P05 6M |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Sopra POC (>+10%) | 1503 | +0.26% | +0.81% | 1.66 | -0.72% | 47.0% | -13.0% | -45.3% |
| Cluster POC (-10%/+10%) | 1877 | -1.22% | -2.46% | -2.63 | -3.31% | 41.7% | -11.2% | -44.0% |
| Sotto POC (<-10%) | 2757 | +0.17% | -0.02% | -1.41 | -0.87% | 42.7% | -13.8% | -56.8% |

## 2. Stabilità nel Tempo
### Periodo 1 (2013–2019)
| Zona POC | N Trade | ExRet 3M | ExRet 6M | t-stat 6M | ExRet 12M | WinRate 6M | MAE Med 6M | MAE P05 6M |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Sopra POC (>+10%) | 610 | -0.75% | -0.92% | 0.66 | -2.19% | 46.7% | -11.9% | -46.6% |
| Cluster POC (-10%/+10%) | 813 | -1.27% | -3.61% | -3.27 | -4.40% | 40.8% | -10.7% | -44.4% |
| Sotto POC (<-10%) | 1251 | -0.85% | -2.66% | -2.25 | -5.85% | 40.8% | -14.0% | -60.5% |

### Periodo 2 (2020–2025)
| Zona POC | N Trade | ExRet 3M | ExRet 6M | t-stat 6M | ExRet 12M | WinRate 6M | MAE Med 6M | MAE P05 6M |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Sopra POC (>+10%) | 893 | +0.95% | +2.00% | 1.53 | +0.28% | 47.3% | -13.8% | -43.8% |
| Cluster POC (-10%/+10%) | 1064 | -1.18% | -1.58% | -0.37 | -2.48% | 42.3% | -11.4% | -43.1% |
| Sotto POC (<-10%) | 1506 | +1.02% | +2.17% | 0.58 | +3.27% | 44.3% | -13.8% | -52.0% |

## 3. Confronto Geografico (USA vs Europa/Italia)
### Mercato USA (vs SPY)
| Zona POC | N Trade | ExRet 3M | ExRet 6M | t-stat 6M | ExRet 12M | WinRate 6M | MAE Med 6M | MAE P05 6M |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Sopra POC (>+10%) | 1313 | +0.36% | +0.82% | 1.66 | -0.60% | 46.7% | -13.3% | -45.6% |
| Cluster POC (-10%/+10%) | 1535 | -1.08% | -2.60% | -2.13 | -3.45% | 41.6% | -11.0% | -44.7% |
| Sotto POC (<-10%) | 2255 | +0.35% | +0.20% | -1.21 | -0.58% | 42.0% | -13.8% | -58.5% |

### Europa & Italia (vs EXSA.DE)
| Zona POC | N Trade | ExRet 3M | ExRet 6M | t-stat 6M | ExRet 12M | WinRate 6M | MAE Med 6M | MAE P05 6M |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Sopra POC (>+10%) | 190 | -0.46% | +0.80% | 0.19 | -1.56% | 49.5% | -11.7% | -36.4% |
| Cluster POC (-10%/+10%) | 342 | -1.87% | -1.81% | -1.52 | -2.67% | 42.1% | -12.0% | -38.7% |
| Sotto POC (<-10%) | 502 | -0.63% | -1.02% | -2.65 | -2.15% | 46.0% | -14.0% | -47.6% |

## 4. Spaccato per Dimensione / Liquidità (Point-in-Time)
_Fasce calcolate sui terzili di Dollar Volume mediano per Area e Anno alla data del segnale (nessun look-ahead)._

### Fascia Big
| Zona POC | N Trade | ExRet 3M | ExRet 6M | t-stat 6M | ExRet 12M | WinRate 6M | MAE Med 6M | MAE P05 6M |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Sopra POC (>+10%) | 652 | +1.04% | +1.33% | 0.38 | -1.34% | 48.6% | -11.2% | -38.0% |
| Cluster POC (-10%/+10%) | 670 | -1.52% | -2.78% | -1.53 | -4.53% | 41.8% | -10.1% | -42.4% |
| Sotto POC (<-10%) | 726 | -0.42% | +0.18% | -0.46 | +1.00% | 44.2% | -11.9% | -49.1% |

### Fascia Mid
| Zona POC | N Trade | ExRet 3M | ExRet 6M | t-stat 6M | ExRet 12M | WinRate 6M | MAE Med 6M | MAE P05 6M |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Sopra POC (>+10%) | 515 | -1.17% | +0.35% | 1.05 | -2.27% | 46.0% | -15.7% | -48.9% |
| Cluster POC (-10%/+10%) | 621 | -1.16% | -2.30% | -2.08 | -2.06% | 41.9% | -12.7% | -44.4% |
| Sotto POC (<-10%) | 901 | +0.35% | +0.57% | -0.64 | -0.32% | 43.0% | -15.2% | -57.6% |

### Fascia Small
| Zona POC | N Trade | ExRet 3M | ExRet 6M | t-stat 6M | ExRet 12M | WinRate 6M | MAE Med 6M | MAE P05 6M |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Sopra POC (>+10%) | 336 | +0.93% | +0.53% | 0.39 | +2.85% | 45.5% | -14.4% | -48.2% |
| Cluster POC (-10%/+10%) | 586 | -0.95% | -2.25% | -0.79 | -3.24% | 41.3% | -11.2% | -45.2% |
| Sotto POC (<-10%) | 1130 | +0.41% | -0.61% | -1.38 | -2.50% | 41.6% | -13.5% | -59.9% |

---
**Nota metodologica:** i dati Yahoo Finance non includono i titoli falliti o delistati (*survivorship bias*). I rendimenti assoluti risultano quindi leggermente sovrastimati: per valutare il POC vanno guardate le **differenze tra le 3 zone**.