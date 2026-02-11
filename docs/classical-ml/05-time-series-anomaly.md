# Track 08 — Time Series, Forecasting, Anomaly Detection & HMMs

## Stationarity, Differencing & ARIMA$(p, d, q)$
- A **weakly stationary** series has constant mean, constant variance, and autocovariance depending only on lag $h$.
- **ACF** (Autocorrelation) cuts off after lag $q$ for pure $\text{MA}(q)$; **PACF** (Partial Autocorrelation) cuts off after lag $p$ for pure $\text{AR}(p)$.
- **Holt-Winters** models Level ($\ell_t$), Trend ($b_t$), and Seasonality ($s_t$) simultaneously.
- **Isolation Forest (Liu et al., 2008):** anomalies are "few and different", so random axis-aligned splits isolate them in **shorter average tree path lengths** $E[h(x)]$.
- **Hidden Markov Models (HMM):** Forward algorithm computes $P(\mathbf{O} \mid \lambda)$ in $O(T N^2)$; **Viterbi** dynamic programming finds the single most likely latent state sequence $\arg\max_{\mathbf{s}} P(\mathbf{s} \mid \mathbf{O}, \lambda)$.

- Code: `src/ml_masterclass/temporal/`
