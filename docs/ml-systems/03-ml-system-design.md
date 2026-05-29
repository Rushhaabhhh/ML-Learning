# Track 14 — End-to-End ML System Design Blueprint

```mermaid
flowchart LR
    ING["Data Ingestion\n& Schema Validation"] --> FS["Feature Store\n(Offline + Online Parity)"]
    FS --> TRN["Reproducible Training\n(Versioned Data + Seeds + Metrics)"]
    TRN --> REG["Model Registry\n(Offline Gates + Shadow Eval)"]
    REG --> SRV["Serving Layer\n(Batch / Real-Time API)"]
    SRV --> MON["Monitoring\n(Latency • PSI/KS Drift • Calibration)"]
    MON -. "Retrain Trigger" .-> TRN
```

## Production ML Failure Modes Checklist
1. **Training–Serving Skew:** feature transformations computed differently offline (pandas) vs online (microservice).
2. **Label / Temporal Leakage:** target-correlated or future features accidentally entering training.
3. **Covariate & Concept Drift:** input distribution $P(X)$ shifts or conditional $P(Y \mid X)$ changes over time.
4. **Metric Misalignment:** optimizing offline log-loss/AUC while business KPI depends on top-K precision, latency p99, or calibrated probabilities.
5. **Feedback Loops:** recommendation/ranking models only observing outcomes on items they previously surfaced.
