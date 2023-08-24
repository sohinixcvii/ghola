1. Here DPK is dimensionless cross-pk for k modes 2,3,4,5,6 ([0.136035, 0.244056, 0.437095, 0.781264, 1.39591 ] in mpc inverse)
2. The dpk and params here don't have cases where |dpk|<<1e-3. Results in a length of 6828
3. data_sign stores the sign in [0:4] and np.abs(dpk)/10 in [5:] of each row
4. dpk_amp_total contains dpk/10 (sign included). Suggested that we do MCMC in this space
