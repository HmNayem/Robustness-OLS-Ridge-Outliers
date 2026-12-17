# Robustness of OLS and Ridge Estimators in the Presence of Outliers

**Robustness of Ordinary Least Squares and Ridge Estimators in the Presence of Outliers: A Simulation Study**
HM Nayem, Sinha Aziz and B. M. Golam Kibria, Department of Mathematics and Statistics, Florida International University

*2025 JSM Proceedings.* DOI: [10.5281/zenodo.17173047](https://doi.org/10.5281/zenodo.17173047) · [PDF on Zenodo](https://zenodo.org/records/17173047)

This repository holds the R simulation code and the raw simulation output behind the paper.

---

## Study idea

Multicollinearity makes OLS coefficients unstable. Ridge regression trades a small bias for a large drop in variance,
but its performance depends on the ridge parameter *k*. Hundreds of formulas for *k* have been proposed. Mermi et al.
(2024) compared 366 of them, but mostly with clean data.

This study asks **which ridge parameters stay reliable when the response also contains outliers.** It compares:

- **23 ridge parameters (k1–k23):** the 16 best non-robust estimators from Mermi et al. (2024), plus seven estimators
  for asymmetric populations from Kibria (2023) (k5–k9) and Kibria & Lukman (2020) (k22, k23).
- **OLS:** the baseline.
- **Generalized ridge (GR):** Yang & Emura (2017).

These are compared across sample size, number of predictors and collinearity level, with 0%, 10% and 25% outliers in *y*.
Performance is measured by the average mean squared error (AMSE) of the coefficient estimates.

## Estimators

Here λᵢ are the eigenvalues of X′X, α̂ᵢ the OLS coefficients in canonical form, σ̂² the residual variance, and
qᵢ = max(λᵢ)/((n − p)σ̂² + max(λᵢ)α̂ᵢ²).

| Paper | Formula (summary) | Source |
|---|---|---|
| k1 | max(1/qᵢ) | Alkhamisi & Shukur (2007) |
| k2 | max(σ̂²/β̂ᵢ²) | Alkhamisi et al. (2006) |
| k3 | min(σ̂² / (σ̂²/α̂ᵢ² + 1/λᵢ)) | Dorugade (2014) |
| k4 | √(p Σ max(λᵢ)σ̂² / ((n−p)σ̂² + max(λᵢ)α̂ᵢ²)) | Lukman & Ayinde (2017) |
| k5–k9 | median, max, min, geometric mean, harmonic mean of (σ̂²/β̂ᵢ² + 1/λᵢ) | Kibria (2023) |
| k10 | median(max(λᵢ)σ̂² / ((n−p)σ̂² + λᵢα̂ᵢ²)) | Lukman & Ayinde (2017) |
| k11 | max(max(λᵢ)σ̂² / ((n−p)σ̂² + max(λᵢ)α̂ᵢ²)) | Lukman et al. (2018) |
| k12 | √(p Σ λᵢσ̂² / ((n−p)σ̂² + λᵢα̂ᵢ²)) | Lukman & Ayinde (2017) |
| k13 | (1/p) Σ max(λᵢ)σ̂² / ((n−p)σ̂² + λᵢα̂ᵢ²) | Alkhamisi et al. (2006) |
| k14 | max(1 / (λᵢσ̂² / ((n−p)σ̂² + λᵢα̂ᵢ²))) | Muniz et al. (2012) |
| k15 | (Π max(λᵢ)σ̂² / ((n−p)σ̂² + λᵢα̂ᵢ²))^(1/p) | Muniz et al. (2012) |
| k16, k17, k19 | max-type inverse forms | Lukman et al. (2018) |
| k18 | (Π 1/qᵢ)^(1/p) | Kibria et al. (2012) |
| k20 | 1/√(2σ̂² / (max(λᵢ) max(α̂ᵢ²))) | Ayinde & Lukman (2016) |
| k21 | 1/√(2pσ̂² / (max(λᵢ) Σα̂ᵢ²)) | Ayinde & Lukman (2016) |
| k22 | σ̂ · p^(1 + p/n) | Kibria & Lukman (2020) |
| k23 | σ̂ · max(p^(1 + p/n), p^(1 + 1/p)) | Kibria & Lukman (2020) |

The exact R expressions are in the `calculate_k()` function of each script. Note that in the code, `k22` is the max
form and `k23` the single form, which is the reverse of the paper's table. The two give identical values whenever
p/n ≥ 1/p.

## Simulation design

Predictors are generated as x_li = (1 − ρ²)^½ u_li + ρ u_l,p+1 with u ~ N(0, 1). The response is
y = Xβ + ε with ε ~ N(0, σ²) and β = (1, …, 1)′.

| Factor | Levels reported in the paper | Levels run by the scripts |
|---|---|---|
| Predictors p | 5, 10 | 5, 10 (3 also in the no-outlier script) |
| Correlation ρ | 0.90, 0.95 | 0.90, 0.95, 0.99 (0.80 also in the no-outlier script) |
| Sample size n | 20, 30, 50, 100 | 20, 30, 50, 100, 200 |
| Error variance σ² | 1 | 1, 5 |
| Outliers in y | 0%, 10%, 25% | 0% (no-outlier script); 10%, 25% (outlier script) |

Outliers are added by shifting a random ⌈π·n⌉ of the responses by N(10, 5²). Ridge fits use `glmnet(alpha = 0, intercept = FALSE)`
at each *k*. The scripts also fit lasso, elastic net (α = 0.5) and a cross-validated ridge (`OptimalRidge`) with `cv.glmnet`.
The seed is `set.seed(12345678)`.

## Data description

There is no real-data example in this paper; all data are simulated inside the scripts. The `results/` folder holds the
raw simulation output that the paper's Tables 2–7 were built from:

| File | Rows | Columns |
|---|---:|---|
| `results/ridge_no_outlier87.csv` | 1,620 | `Lambda` (estimator), `P`, `Rho`, `n`, `sigma_squared`, `K_Value` (mean *k* chosen), `Mean_AMSE` |
| `results/ridge_with_outlier87.csv` | 3,240 | the same, plus `Outlier_Percentage` (0.10 or 0.25) |

Example: AMSE for ρ = 0.90, σ² = 1, no outliers, taken from `ridge_no_outlier87.csv` (the paper's Table 2).

| Estimator | p=5, n=20 | 30 | 50 | 100 | p=10, n=20 | 30 | 50 | 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| k1 | 0.798 | 0.851 | 0.910 | 0.960 | 0.806 | 0.807 | 0.843 | 0.917 |
| k3 | 0.574 | 0.536 | 0.520 | 0.514 | 0.701 | 0.590 | 0.537 | 0.514 |
| k22 | 0.785 | 0.779 | 0.775 | 0.772 | 0.904 | 0.879 | 0.855 | 0.827 |

## Main findings

- **No outliers, small n, high ρ (≈ 0.95):** k10, k11, k13 and k15 give the lowest AMSE.
- **With 10–25% outliers, small n:** k7, k16, k22 and k23 are the most reliable. OLS and k3/k10–k15 deteriorate sharply.
- **Large n:** generalized ridge performs well at every collinearity level, but loses its edge under heavy (25%) outlier contamination.
- **OLS:** worst under collinearity, and AMSE rises steeply with outliers (up to 13.0 for p = 10, n = 20, ρ = 0.95, 25% outliers).

## Repository layout

```
R/simulation_without_outliers.R   simulation with clean data (Tables 2–3)
R/simulation_with_outliers.R      simulation with 10% and 25% outliers in y (Tables 4–7)
results/ridge_no_outlier87.csv    raw AMSE output, no outliers
results/ridge_with_outlier87.csv  raw AMSE output, with outliers
```

**Estimator names in `simulation_without_outliers.R`.** This script uses the codes from Mermi et al.'s list. They map to
the paper's labels as follows:

| Code | k27 | k44 | k49 | k133 | k13 | k104 | k105 | k106 | k107 | k243 | k126 | k117 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Paper** | k1 | k2 | k3 | k4 | k5 | k6 | k7 | k8 | k9 | k10 | k11 | k12 |

| Code | k231 | k108 | k239 | k211 | k284 | k29 | k190 | k143 | k151 | Kck | Kck1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Paper** | k13 | k14 | k15 | k16 | k17 | k18 | k19 | k20 | k21 | k22 | k23 |

`simulation_with_outliers.R` already uses k1–k23.

## How to run

```r
install.packages(c("MASS", "glmnet", "pls", "caret", "openxlsx", "psych"))
source("R/simulation_without_outliers.R")
source("R/simulation_with_outliers.R")
```

Before running, change the `write.csv()` path at the end of each script to a local folder. With all factor levels and
10,000 replications, the no-outlier script runs for many hours. Reduce `num_simulations`, `sample_sizes` or
`rho_values` for a quick check.

## Related work

The full journal version, with lasso and elastic net and two real-data examples (Portland cement and US crime), is
Nayem, Aziz & Kibria (2024), *International Journal of Statistical Sciences* 24(2), 25–48:
[Ridge-Regression-Outliers](https://github.com/Nayem-Stat/Ridge-Regression-Outliers).

## Citation

Nayem, H. M., Aziz, S., & Kibria, B. M. G. (2025). Robustness of ordinary least squares and ridge estimators in the
presence of outliers: A simulation study. In *JSM Proceedings*. American Statistical Association.
https://doi.org/10.5281/zenodo.17173047

```bibtex
@inproceedings{nayem2025robustness,
  title     = {Robustness of Ordinary Least Squares and Ridge Estimators in the Presence of Outliers: A Simulation Study},
  author    = {Nayem, H. M. and Aziz, Sinha and Kibria, B. M. Golam},
  booktitle = {JSM Proceedings},
  publisher = {American Statistical Association},
  year      = {2025},
  doi       = {10.5281/zenodo.17173047}
}
```

## References

1. Alin, A. (2010). Multicollinearity. *Wiley Interdisciplinary Reviews: Computational Statistics*, 2(3), 370–374. https://doi.org/10.1002/wics.84
2. Alkhamisi, M. A., & Shukur, G. (2007). A Monte Carlo study of recent ridge parameters. *Communications in Statistics – Simulation and Computation*, 36(3), 535–547. https://doi.org/10.1080/03610910701208619
3. Alkhamisi, M., Khalaf, G., & Shukur, G. (2006). Some modifications for choosing ridge parameters. *Communications in Statistics – Theory and Methods*, 35(11), 2005–2020. https://doi.org/10.1080/03610920600762905
4. Arashi, M., & Valizadeh, T. (2015). Performance of Kibria's methods in partial linear ridge regression model. *Statistical Papers*, 56(1), 231–246. https://doi.org/10.1007/s00362-014-0578-6
5. Aslam, M. (2014). Performance of Kibria's method for the heteroscedastic ridge regression model: Some Monte Carlo evidence. *Communications in Statistics – Simulation and Computation*, 43(4), 673–686. https://doi.org/10.1080/03610918.2012.712185
6. Ayinde, K., & Lukman, A. F. (2016). Review and classifications of the ridge parameter estimation techniques. *Hacettepe Journal of Mathematics and Statistics*. https://doi.org/10.15672/HJMS.201815671
7. Chen, A.-C., & Emura, T. (2017). A modified Liu-type estimator with an intercept term under mixture experiments. *Communications in Statistics – Theory and Methods*, 46(13), 6645–6667. https://doi.org/10.1080/03610926.2015.1132327
8. Gujarati, D. N., & Porter, D. C. (2013). *Basic Econometrics*.
9. Dempster, A. P., Schatzoff, M., & Wermuth, N. (1977). A simulation study of alternatives to ordinary least squares. *Journal of the American Statistical Association*, 72(357), 104. https://doi.org/10.2307/2286916
10. Dorugade, A. V. (2014). On comparison of some ridge parameters in ridge regression. *Sri Lankan Journal of Applied Statistics*, 15(1), 31. https://doi.org/10.4038/sljastats.v15i1.6792
11. Emura, T., Matsumoto, K., Uozumi, R., & Michimae, H. (2024). g.ridge: An R package for generalized ridge regression for sparse and high-dimensional linear models. *Symmetry*, 16(2), 223. https://doi.org/10.3390/sym16020223
12. Fu, W., & Knight, K. (2000). Asymptotics for lasso-type estimators. *The Annals of Statistics*, 28(5). https://doi.org/10.1214/aos/1015957397
13. Gibbons, D. G. (1981). A simulation study of some ridge estimators. *Journal of the American Statistical Association*, 76(373), 131–139. https://doi.org/10.1080/01621459.1981.10477619
14. Grewal, R., Cote, J. A., & Baumgartner, H. (2004). Multicollinearity and measurement error in structural equation models: Implications for theory testing. *Marketing Science*, 23(4). https://doi.org/10.1287/mksc.1040.0070
15. El Hefnawy, A., & Farag, A. (2014). A combined nonlinear programming model and Kibria method for choosing ridge parameter regression. *Communications in Statistics – Simulation and Computation*, 43(6), 1442–1470. https://doi.org/10.1080/03610918.2012.735317
16. Herawati, N., Nisa, K., & Setiawan, E. (2018). Regularized multiple regression methods to deal with severe multicollinearity. *International Journal of Statistics and Applications*, 8(4), 167–172. https://doi.org/10.5923/j.statistics.20180804.02
17. Herawati, N., Wijayanti, A., Sutrisno, A., Nusyirwan, & Misgiyati. (2024). The performance of ridge regression, LASSO, and elastic-net in controlling multicollinearity: A simulation and application. *Journal of Modern Applied Statistical Methods*, 23(2), 2–12. https://doi.org/10.56801/Jmasm.V23.i2.4
18. Hoerl, A. E., Kennard, R. W., & Baldwin, K. F. (1975). Ridge regression: Some simulations. *Communications in Statistics*, 4(2), 105–123. https://doi.org/10.1080/03610927508827232
19. Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634
20. Hoque, M. A., & Kibria, B. M. G. (2023). Some one and two parameter estimators for the multicollinear Gaussian linear regression model: Simulations and applications. *Surveys in Mathematics and Its Applications*, 18, 183–221.
21. Hoque, M. A., & Kibria, B. M. G. (2024). Performance of some estimators for the multicollinear logistic regression model: Theory, simulation, and applications. *Research in Statistics*, 2(1). https://doi.org/10.1080/27684520.2024.2364747
22. Lawless, J. F., & Wang, P. (1976). A simulation study of ridge and other regression estimators. *Communications in Statistics – Theory and Methods*, 5(4), 307–323. https://doi.org/10.1080/03610927608827353
23. Khalaf, G., & Shukur, G. (2005). Choosing ridge parameter for regression problems. *Communications in Statistics – Theory and Methods*, 34(5), 1177–1182. https://doi.org/10.1081/STA-200056836
24. Kibria, B. M. G. (2003). Performance of some new ridge regression estimators. *Communications in Statistics – Simulation and Computation*, 32(2), 419–435. https://doi.org/10.1081/SAC-120017499
25. Kibria, B. M. G. (2022). More than hundred (100) estimators for estimating the shrinkage parameter in a linear and generalized linear ridge regression models. *Journal of Econometrics and Statistics*, 2(2), 233–252.
26. Kibria, B. M. G., & Lukman, A. F. (2020). A new ridge-type estimator for the linear regression model: Simulations and applications. *Scientifica*, 2020. https://doi.org/10.1155/2020/9758378
27. Kibria, B. M. G., Månsson, K., & Shukur, G. (2012). Performance of some logistic ridge regression estimators. *Computational Economics*, 40(4), 401–414. https://doi.org/10.1007/s10614-011-9275-x
28. Li, Y. F., Xie, M., & Goh, T. N. (2010). Adaptive ridge regression system for software cost estimating on multi-collinear datasets. *Journal of Systems and Software*, 83(11), 2332–2343. https://doi.org/10.1016/j.jss.2010.07.032
29. Longley, J. W. (1967). An appraisal of least squares programs for the electronic computer from the point of view of the user. *Journal of the American Statistical Association*, 62(319), 819–841. https://doi.org/10.1080/01621459.1967.10500896
30. Lounici, K. (2008). Sup-norm convergence rate and sign concentration property of Lasso and Dantzig estimators. *Electronic Journal of Statistics*, 2. https://doi.org/10.1214/08-EJS177
31. Lukman, A. F., Ayinde, K., Binuomote, S., & Clement, O. A. (2019). Modified ridge-type estimator to combat multicollinearity: Application to chemical data. *Journal of Chemometrics*, 33(5). https://doi.org/10.1002/cem.3125
32. Lukman, A. F., & Ayinde, K. (2017). Review and classifications of the ridge parameter estimation techniques. *Hacettepe Journal of Mathematics and Statistics*, 46(5), 953–968. https://doi.org/10.15672/HJMS.201815671
33. Lukman, A. F., Oluyemi, O. A., Akanbi, O. B., & Clement, O. A. (2018). Classification-based ridge estimation techniques of Alkhamisi methods. *Journal of Probability and Statistical Science*, 16(2), 165–181.
34. Månsson, K., Shukur, G., & Kibria, B. M. G. (2010). A simulation study of some ridge regression estimators under different distributional assumptions. *Communications in Statistics – Simulation and Computation*, 39(8), 1639–1670. https://doi.org/10.1080/03610918.2010.508862
35. McDonald, G. C., & Galarneau, D. I. (1975). A Monte Carlo evaluation of some ridge-type estimators. *Journal of the American Statistical Association*, 70(350), 407–416. https://doi.org/10.1080/01621459.1975.10479882
36. McDonald, G. C., & Schwing, R. C. (1973). Instabilities of regression estimates relating air pollution to mortality. *Technometrics*, 15(3), 463–481. https://doi.org/10.1080/00401706.1973.10489073
37. Melkumova, L. E., & Shatskikh, S. Y. (2017). Comparing ridge and LASSO estimators for data analysis. *Procedia Engineering*, 201, 746–755. https://doi.org/10.1016/j.proeng.2017.09.615
38. Mermi, S., Akkuş, Ö., Göktaş, A., & Gündüz, N. (2024). A new robust ridge parameter estimator having no outlier and ensuring normality for linear regression model. *Journal of Radiation Research and Applied Sciences*, 17(1), 100788. https://doi.org/10.1016/j.jrras.2023.100788
39. Mermi, S., Göktaş, A., & Akkuş, Ö. (2021). Are most proposed ridge parameter estimators skewed and do they have any effect on MSE values? *Journal of Statistical Computation and Simulation*, 91(10), 2074–2093. https://doi.org/10.1080/00949655.2021.1883611
40. Muniz, G., & Kibria, B. M. G. (2009). On some ridge regression estimators: An empirical comparisons. *Communications in Statistics – Simulation and Computation*, 38(3), 621–630. https://doi.org/10.1080/03610910802592838
41. Muniz, G., Kibria, B. M. G., Månsson, K., & Shukur, G. (2012). On developing ridge regression parameters: A graphical investigation. *SORT*, 36(2), 115–138.
42. Nayem, H. M., & Kibria, B. M. G. (2024). A simulation study on some confidence intervals for estimating the population mean under asymmetric and symmetric distribution conditions. *Journal of Statistics Applications & Probability Letters*, 11(3), 123–144.
43. Park, H., & Konishi, S. (2016). Robust logistic regression modelling via the elastic net-type regularization and tuning parameter selection. *Journal of Statistical Computation and Simulation*, 86(7), 1450–1461. https://doi.org/10.1080/00949655.2015.1073290
44. Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society Series B*, 58(1), 267–288. https://doi.org/10.1111/j.2517-6161.1996.tb02080.x
45. Walker, E., & Birch, J. B. (1988). Influence measures in ridge regression. *Technometrics*, 30(2), 221–227. https://doi.org/10.1080/00401706.1988.10488370
46. Yang, S.-P., & Emura, T. (2017). A Bayesian approach with generalized ridge estimation for high-dimensional regression and testing. *Communications in Statistics – Simulation and Computation*, 46(8), 6083–6105. https://doi.org/10.1080/03610918.2016.1193195
47. Yousif, H., Eledum, A., & Alkhalifa, A. A. (2012). Generalized two stages ridge regression estimator GTR for multicollinearity and autocorrelated errors. *Canadian Journal on Science and Engineering Mathematics*, 3(3), 79–84.
48. Yuan, M., & Lin, Y. (2007). On the non-negative garrotte estimator. *Journal of the Royal Statistical Society Series B*, 69(2), 143–161. https://doi.org/10.1111/j.1467-9868.2007.00581.x
49. Yüzbaşı, B., Arashi, M., & Ahmed, S. E. (2020). Shrinkage estimation strategies in generalised ridge regression models: Low/high-dimension regime. *International Statistical Review*, 88(1), 229–251. https://doi.org/10.1111/insr.12351
50. Zou, H., & Hastie, T. (2005). Regularization and variable selection via the elastic net. *Journal of the Royal Statistical Society Series B*, 67(2), 301–320. https://doi.org/10.1111/j.1467-9868.2005.00503.x

The paper's list repeats Arashi & Valizadeh (2015) and Aslam (2014) as "a" and "b" entries with identical details;
each is listed once here.

