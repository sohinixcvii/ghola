1. Here DPK is dimensionless cross-pk for k modes 2,3,4,5,6 ([0.136035, 0.244056, 0.437095, 0.781264, 1.39591 ] in mpc inverse)
2. The dpk and params here don't have cases where |dpk|<<1e-3. Results in a length of 6828
3. data_sign stores the sign in [0:4] and np.abs(dpk)/10 in [5:] of each row
4. dpk_amp_total contains dpk/10 (sign included). Suggested that we do MCMC in this space

12feb24
5. params_silva contains parameters from silva et al treatment run
6. params_mod_silva contains parameters from silva et al treatment but without cases where |dpk|<1e-3
7. data_sign_silva contains modded data (as given in 1) for silva et al treatment for the case where |dpk|<1e-3
8. data_sign_silva_total contains modded data (as in 1) for the entire silva et al dataset
9. cross_pk_silva contains the pk for silva et al dataset
10. data_amp_total_silva contains dpk as in 4 for silva et al treatment (whole dataset)
11. pk_test_silva and predictions_silva correspond to the silva et al case for the pk_test and predictions dataset from before 