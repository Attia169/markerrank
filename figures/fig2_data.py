"""Figure 2 source values, in one place so every option plots the same data.

Every number here is copied from build_supplement_repro_v2.js, which carried
them from the runs. Nothing is retyped from a document and nothing is derived.

Regression: Supplementary Table S3, random pair split on the release.
Classification: Supplementary Table S4, the release's own label files.

Original values were read from Tables I and II of [16]. Each model is set
against its own original value and against nothing else.
"""

MODELS = ["SVM", "MLP", "GraphCDR", "DeepTTA", "DeepFusionCDR"]
SHORT = ["SVM", "MLP", "GraphCDR", "DeepTTA", "DeepFusion\nCDR"]

# ----------------------------------------------------------------- S3
PCC_PUB = [0.2782, 0.5000, 0.8748, 0.9032, 0.9187]
PCC_OUR = [0.8792, 0.9243, 0.8934, 0.9323, 0.9275]

SCC_PUB = [0.3277, 0.3679, 0.8472, 0.8644, 0.8864]
SCC_OUR = [0.8399, 0.8961, 0.8618, 0.9057, 0.8988]

RMSE_PUB = [2.7919, 2.1384, 1.3321, 1.2355, 1.1259]
RMSE_OUR = [1.3318, 1.0666, 1.2797, 1.0159, 1.0358]

# ----------------------------------------------------------------- S4
# order within each list is SVM, MLP, GraphCDR, DeepTTA, DeepFusionCDR
AUC_PUB = {
    "1:1":  [0.7916, 0.7690, 0.8350, 0.8248, 0.8531],
    "1:5":  [0.7925, 0.7530, 0.8327, 0.8249, 0.8420],
    "1:10": [0.7882, 0.7838, 0.8279, 0.8399, 0.8491],
}
AUC_OUR = {
    "1:1":  [0.8789, 0.8751, 0.8179, 0.8769, 0.8400],
    "1:5":  [0.8449, 0.8620, 0.8322, 0.8679, 0.8545],
    "1:10": [0.8673, 0.8822, 0.8447, 0.8629, 0.8698],
}
AUPR_PUB = {
    "1:1":  [0.7992, 0.7651, 0.8370, 0.8356, 0.8663],
    "1:5":  [0.9452, 0.9282, 0.9521, 0.9625, 0.9626],
    "1:10": [0.9699, 0.9678, 0.9740, 0.9787, 0.9805],
}
AUPR_OUR = {
    "1:1":  [0.8952, 0.8935, 0.8237, 0.8925, 0.8495],
    "1:5":  [0.9655, 0.9694, 0.9568, 0.9703, 0.9660],
    "1:10": [0.9848, 0.9869, 0.9781, 0.9835, 0.9843],
}
RATIOS = ["1:1", "1:5", "1:10"]
