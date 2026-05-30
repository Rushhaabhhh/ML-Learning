# ML Theory & Engineering Interview Quick Guide

## Top High-Signal Questions & Concise Answers
1. **Why does L1 produce sparsity while L2 shrinks smoothly?** The L1 constraint ball is a diamond with sharp corners on coordinate axes; elliptical loss contours hit corners first, setting coefficients to exact zero.
2. **Why divide attention scores by $\sqrt{d_k}$?** Keeps dot-product variance at $O(1)$ as $d_k$ grows, preventing softmax saturation and vanishing gradients.
3. **Why is BatchNorm awkward for variable-length sequences / small batches?** Batch statistics become noisy when batch size is tiny; **LayerNorm** normalizes across feature dimension per token independently.
4. **Why prefer PR-AUC over ROC-AUC on 0.1% fraud datasets?** ROC-AUC uses $\text{FPR} = \text{FP}/(\text{FP}+\text{TN})$, where huge TN masks thousands of false positives; PR-AUC focuses directly on Precision vs Recall of the rare positive class.
5. **Why does AdamW outperform L2-regularized Adam?** In vanilla Adam, L2 penalty is divided by $\sqrt{\hat{v}_t}$, weakening regularization on parameters with large historical gradients; AdamW decouples weight decay from the adaptive step.
6. **Bagging vs Boosting?** Bagging (Random Forest) averages deep, low-bias trees in parallel to cut **variance**; Boosting (GBDT/XGBoost) fits shallow trees sequentially to residuals to cut **bias**.
7. **How does the VAE reparameterization trick enable backprop?** Moves stochasticity to an external parameter-free noise variable $\varepsilon \sim \mathcal{N}(0, I)$, writing $z = \mu + \sigma \odot \varepsilon$ so gradients flow deterministically into $\mu, \sigma$.
