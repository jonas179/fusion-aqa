# 最优测试结果 vs Fitness-AQA 原文（论文 Table 2/4 口径）

原文来源：
- Paper: Domain Knowledge-Informed Self-Supervised Representations for Workout Form Assessment
- arXiv: https://arxiv.org/abs/2202.14019
- 可读表格页面（含 Table 2/4）：https://ar5iv.labs.arxiv.org/html/2202.14019

> 口径说明：本页只用论文表格里“Fitness-AQA BackSquat + OverheadPress”的 F1 值。

## 原文目标（F1）
- KIE (BackSquat, Table 2, Ours MD + CVCSPC): **0.5263**
- KFE (BackSquat, Table 2, Ours MD + CVCSPC): **0.8468**
- ELS / Elbow Err (OHP, Table 4, Ours MD): **0.4552**
- KEN / Knees Err (OHP, Table 4, Ours MD): **0.8452**

## 我们当前最优（按你现有主线记录）
- KIE: **0.5490**  (from `runs/c6a_actionsplit_squat_e40_from_c6abbest_LAST_peraction_test_20260323.json`)
- KFE: **0.8077**  (from `runs/c6ab_actionsplit_squat_e40_from_c6abbest_LAST_peraction_test_20260323.json`)
- ELS: **0.4493**  (from `runs/c6ab_ohp_elsline_pw10_e20_LAST_peraction_test_20260323.json`)
- KEN: **0.7434**  (from `runs/c6ab_ohp_elsline_pw15_e20_BEST_peraction_test_20260323.json`)

## 差距（我们 - 原文，百分点）
- KIE: **+2.27pp**
- KFE: **-3.91pp**
- ELS: **-0.59pp**
- KEN: **-10.18pp**

## 备注
- 若采用探索阈值 `[0.50, 0.45]`（test 探索）时，ELS 可到 **0.4636**，对应 +0.84pp；
  但该值属于测试集探索上限，不作为严格主结果。
