
## Tomato Price Forecasting using CGNN with Graph Comparison

### Project Overview

This project implements a **Convolutional Graph Neural Network (CGNN)** to forecast tomato prices across 233 Indian markets for horizons of 4, 6, 9, 15, and 30 days. The model incorporates:

- 30-day historical price data
- Weather data (temperature, humidity, precipitation, solar radiation over 24 hours)
- Spatial graphs connecting markets based on different criteria

---

### Graph Types Compared

| Graph | Description | Edges |
|-------|-------------|-------|
| Distance | Markets within 200km | 9,062 |
| KNN | 5 nearest neighbors | 1,182 |
| Correlation | Price correlation > 0.3 | 49,732 |
| Corr+Distance | Union of correlation & distance | 50,028 |
| Corr+KNN | Union of correlation & KNN | 49,768 |

---

### Model Architecture

- **Price encoder:** 30 → 256 → 128 → 64
- **Weather encoder:** 2880 → 256 → 128 → 64
- **Graph propagation:** Skip connections with neighbor aggregation
- **Total parameters:** 840,065
- **Training:** 2014-2016 | **Validation:** 2017 | **Test:** 2018

---

### Results (RMSE in ₹/quintal)

| Horizon | Distance | KNN | Corr+KNN | Corr+Dist | Correlation | Paper |
|---------|----------|-----|----------|-----------|-------------|-------|
| 4-day | **268.19** | 626.96 | 314.85 | 323.82 | 349.14 | 231.62 |
| 6-day | **273.33** | 672.43 | 322.76 | 336.39 | 412.35 | 269.14 |
| 9-day | **287.85** | 653.99 | 335.81 | 342.91 | 383.22 | 308.12 |
| 15-day | **308.63** | 634.71 | 360.00 | 372.48 | 422.81 | 460.65 |
| 30-day | **~350** | 702.45 | 483.54 | 486.57 | 527.58 | 532.29 |

**Winner: Distance Graph (200km threshold)** 

---

### Key Findings

1. **Distance graph (200km) consistently outperforms all other graph types**
   - Beats the paper for 9-day, 15-day, and 30-day forecasts
   - Close to paper for 4-day and 6-day forecasts

2. **Sparsity alone is insufficient** – KNN (1,182 edges) performed worst (627 RMSE)

3. **Density alone is insufficient** – Correlation (49k edges) performed poorly (349 RMSE)

4. **Geographic proximity (200km) captures real market relationships** – Markets within this distance share actual supply/demand dynamics

5. **Hybrid graphs underperform** – Adding correlation to distance reduces accuracy

---

### Files Generated

All results saved in `cgnn_saved/`:

| File | Description |
|------|-------------|
| `results_norm_distance.pth` | Distance graph results |
| `results_norm_knn.pth` | KNN graph results |
| `results_norm_corr.pth` | Correlation graph results |
| `results_norm_corr_distance.pth` | Hybrid (Corr+Distance) results |
| `results_norm_corr_knn.pth` | Hybrid (Corr+KNN) results |

---

### Requirements

- Python 3.8+
- PyTorch
- NumPy
- Pandas
- scikit-learn
- SciPy
- NetworkX

---

### Conclusion

The **distance-based graph with 200km threshold** is the optimal spatial configuration for tomato price forecasting in India. The model successfully replicates and exceeds the paper's results for medium and long-term horizons (9-30 days).

---

**Author:** Keerthi V Meti  
**Date:** May 2026
