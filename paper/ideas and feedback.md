**Bayesfest Nov. 2026 Feedback:**
* The Dirac delta at K_+ might result from the responsibilities update, so it is worth checking whether this is a numerical issue arising from very small responsibilities
* For uncertainty quantification, it might be helpful to assess the extent to which CAVI underestimates posterior variance (e.g. compare posterior variances produced by CAVI and TS for K, K_+, \alpha_eta)
* Gamma prior on \alpha_eta instead of F is also fine and should work well for most types of data (having fat tails is not that overwhelmingly important). The main thing is to infer \alpha_\eta from data ( I'm pretty sure the paper Sylvia referred to is the paper by Ascolani et al (2023) that we already cite in the introduction)
* Sylvia mentioned a paper by Jeff Miller that establishes posterior consistency for the number of components K in mixture models with a prior on K (this paper: https://jwmi.github.io/publications/mixture-consistency.pdf)
* Sylvia: there might be an interesting relationship (equivalence?) between the EPPF and the surrogate ELBO, as the conditional posterior of K comprises contributions from the prior on K and the conditional EPPF
* Initialisations and priors: use independence prior for the component distributions (Gaussian means and covariances) rather than Normal-InverseWishart, we might also need to adjust hyperparameters depending on dimensionality
* The telescoping sampler usually gets stuck at large p, so our model it really fitting the gap for high-dimensional datasets
* Audio data could be an option as it is always high-dimensional
* US postal digits dataset: we can use just a subset of that data, this is what is done is a lot of papers


**Possible Directions**
* I noticed that the update for q(K) is equivalent to the variational Bayesian model averaging (VBMA) rule. A common criticism of VBMA is that it is "brittle" meaning that it strongly concentrates on one model with little weight to the other models, especially with lots of data. Altneratively, people use a pseudo-BMA approach based on predictive distributions instead of marginal likelihood (which is approximated by the ELBO is VBMA) or Bayesian stacking which also uses predictive distributions. My suggestion is that we heutistically replace the current update of p(K) with the pseudo-BMA rule or the Bayesian stacking optimization problem.
* Black box variational inference for the mixture component distributions
* Focus on prediction? 
