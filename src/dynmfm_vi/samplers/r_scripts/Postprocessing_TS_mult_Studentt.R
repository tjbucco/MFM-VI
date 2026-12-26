##############################################################################################
#                   Postprocessing of the dynamic MFM telescoping sampler                   #
##############################################################################################
# Run after the dynamic MFM Student-t telescoping sampler
# Set student_t_components <- FALSE for a Gaussian sampler run
student_t_components <- TRUE
# Y: p x T; means[[g]]: K x p; vars[[g]]: p x p x K
# S[[g]]: length T; N[[g]] and eta[[g]]: length k[g]

# Choose the posterior mode of the number of occupied components K+
Burnin = floor(0.1*Nsim)    # same burn-in as in the sampler diagnostics
post = (Burnin+1):Nsim
K_mode = as.integer(names(which.max(table(k_plus[post]))))
K_mode

# Select the same MCMC iterations for all component parameters and allocations
iterations = post[k_plus[post] == K_mode]
len = length(iterations)
cat('Posterior mode K+ =', K_mode, '\n')
cat('Selected iterations =', len, 'out of', length(post), '\n')
if (len == 0) stop('No iterations with the selected K+')

# Store the occupied components only. The total K may exceed K+.
mu_new = vector('list', len)
sig_new = vector('list', len)
N_00 = vector('list', len)
I_00 = vector('list', len)       # observation allocations (I in the original code)
eta_new = vector('list', len)

for (g in 1:len) {
  gg = iterations[g]
  mu_new[[g]] = means[[gg]][1:K_mode,,drop=FALSE]
  sig_new[[g]] = vars[[gg]][,,1:K_mode,drop=FALSE]
  N_00[[g]] = N[[gg]][1:K_mode]
  I_00[[g]] = S[[gg]]
  eta_new[[g]] = eta[[gg]][1:K_mode]
  if (!all(tabulate(I_00[[g]], nbins=K_mode) == N_00[[g]])) {
    stop(paste('Allocation/count mismatch in iteration', gg))
  }
}

##############################################################################################
#                Identify components by clustering the multivariate means                  #
##############################################################################################
# Each row of mu_tt represents one p-dimensional component mean
# The ordering is: components 1,...,K_mode for iteration 1, then iteration 2, etc.
mu_tt = matrix(NA_real_, nrow=K_mode*len, ncol=p)
for (g in 1:len) {
  rows = ((g-1)*K_mode+1):(g*K_mode)
  mu_tt[rows,] = mu_new[[g]]
}

set.seed(12345)
if (K_mode == 1) {
  mu_cl = matrix(1L, nrow=1, ncol=len)
  mu_centers = matrix(colMeans(mu_tt), nrow=1)
} else {
  mu_clust = kmeans(mu_tt, centers=K_mode, nstart=30, iter.max=300)
  mu_centers = mu_clust$centers
  mu_cl = matrix(mu_clust$cluster, nrow=K_mode, ncol=len)
}
print(mu_centers)

# Retain only iterations for which the labels form a permutation of 1,...,K_mode
# mu_cl[j,g] maps the original occupied component j to its identified label
valid = apply(mu_cl, 2, function(x) identical(sort(as.integer(x)), seq_len(K_mode)))
which_valid = which(valid)
len_valid = length(which_valid)
cat('Iterations with valid permutations =', len_valid, 'out of', len, '\n')
cat('Non-permutation rate =', 1-len_valid/len, '\n')
if (len_valid == 0) stop('No valid permutations: inspect separation of the component means')

##############################################################################################
#                 Relabel allocations and reorder component parameters                     #
##############################################################################################
mu_reord = array(NA_real_, dim=c(len_valid,K_mode,p))
sig_reord = array(NA_real_, dim=c(p,p,K_mode,len_valid))
N_reord = matrix(NA_integer_, nrow=len_valid, ncol=K_mode)
eta_reord = matrix(NA_real_, nrow=len_valid, ncol=K_mode)
S_reord = matrix(NA_integer_, nrow=len_valid, ncol=T)
iterations_valid = iterations[which_valid]

for (g in 1:len_valid) {
  gg = which_valid[g]
  perm = as.integer(mu_cl[,gg])          # old component label -> identified label
  mu_reord[g,perm,] = mu_new[[gg]]
  sig_reord[,,perm,g] = sig_new[[gg]]
  N_reord[g,perm] = N_00[[gg]]
  eta_reord[g,perm] = eta_new[[gg]]
  S_reord[g,] = perm[I_00[[gg]]]
}

# Check that every relabelled allocation agrees with the corresponding cluster sizes
for (g in 1:len_valid) {
  if (!all(tabulate(S_reord[g,], nbins=K_mode) == N_reord[g,])) {
    stop(paste('Relabelling mismatch in selected iteration', g))
  }
}

##############################################################################################
#                                 Posterior summaries                                      #
##############################################################################################
# Component location vectors and scale matrices (covariances for Gaussian components)
mu_mean = apply(mu_reord, c(2,3), mean)
mu_mean = matrix(mu_mean, nrow=K_mode, ncol=p)
mu_sd = apply(mu_reord, c(2,3), sd)
mu_sd = matrix(mu_sd, nrow=K_mode, ncol=p)

sig_mean = apply(sig_reord, c(1,2,3), mean)
sig_mean = array(sig_mean, dim=c(p,p,K_mode))

# Posterior mean of the marginal component covariance matrices
if (student_t_components) {
  if (nu > 2) {
    cov_mean <- (nu/(nu-2)) * sig_mean
  } else {
    cov_mean <- array(NA_real_, dim=dim(sig_mean))
    warning("Student-t component covariance does not exist for nu <= 2")
  }
} else {
  cov_mean <- sig_mean
}

N_mean = colMeans(N_reord)
eta_mean = colMeans(eta_reord)  # original mixture weights; need not sum to 1 over K+ occupied components

# Posterior modal allocation for each observation, conditional on K+=K_mode
getmode <- function(v) {
  uniqv <- unique(v)
  uniqv[which.max(tabulate(match(v, uniqv)))]
}
S_mode = apply(S_reord, 2, getmode)

# Posterior allocation probabilities, conditional on K+=K_mode and valid permutations
S_prob = matrix(0, nrow=T, ncol=K_mode)
for (j in 1:K_mode) {
  S_prob[,j] = colMeans(S_reord == j)
}

print(mu_mean)
print(mu_sd)
print(N_mean)
print(eta_mean)
print(table(S_mode))

# Posterior mean of identified component means
mu_hat = apply(mu_reord, c(2,3), mean)
mu_hat = matrix(mu_hat, nrow=K_mode, ncol=p)

# Posterior modal allocation of observations
getmode <- function(v) {
  uniqv <- unique(v)
  uniqv[which.max(tabulate(match(v, uniqv)))]
}

S_hat = apply(S_reord, 2, getmode)

# Reconstruct the original scatterplot
cols = rainbow(K_mode)

par(mfrow=c(1,1))
plot(Y[1,], Y[2,],
     col=cols[S_hat], pch=16,
     xlab=expression(Y[1]),
     ylab=expression(Y[2]),
     main="Dynamic MFM: identified components")

# Plot estimated component means
points(mu_hat[,1], mu_hat[,2],
       pch=4, cex=2, lwd=3, col="black")

# Add component labels
text(mu_hat[,1], mu_hat[,2],
     labels=1:K_mode, pos=3, cex=0.9)
par(mfrow=c(1,1))

# Full posterior of K+ is always calculated from ALL post-burn-in draws
# not only from the draws with K+=K_mode or from valid permutations
p_Kplus = tabulate(k_plus[post], nbins=max(k_plus[post]))/length(post)
barplot(p_Kplus, xlab='K+', names.arg=seq_along(p_Kplus), ylab='p(K+|Y)')

# The identified output is available as:
# mu_reord, sig_reord, N_reord, eta_reord, S_reord,
# mu_mean, mu_sd, sig_mean, cov_mean, N_mean, eta_mean, S_mode, S_prob, iterations_valid

###################################################################################
###              Confusion matrix and clustering recovery                       ###
###################################################################################

# Reference classification (optional)
# Reuse S_true from the sampler if available (e.g. SOIL)
# When switching datasets, clear S_true or select the corresponding labels below
if (!exists("S_true", inherits=FALSE)) S_true <- NULL

# Uncomment the appropriate line if reference labels have not been set:
# S_true <- ygen$z                          # simulated mixture
# S_true <- thyroid[,1]                     # Thyroid
# S_true <- oliveoil[,1]                    # Olive oil regions (3 groups)
# S_true <- oliveoil[,2]                    # Olive oil areas (9 groups)
# S_true <- as.integer(factor(soil$class))  # SOIL
# S_true <- NULL                           # no reference partition

# Estimated allocation from postprocessing
S_est = S_mode

if (!is.null(S_true)) {
  
  stopifnot(length(S_true) == length(S_est), !anyNA(S_true))
  
  # Confusion matrix: absolute observation counts (rows = true classes, columns = estimated clusters)
  conf_mat = table(True=S_true, Estimated=S_est)
  cat("\nConfusion matrix (absolute counts):\n")
  print(conf_mat)
  
  # Same confusion matrix expressed as percentages within each true class.
  # Each row sums to 100% (up to rounding); this facilitates comparison across classes of different sizes.
  conf_prop = prop.table(conf_mat, margin=1)
  cat("\nConfusion matrix (row percentages within each true class):\n")
  print(round(100*conf_prop, 2))
  
  # Adjusted Rand Index
  ARI = mclust::adjustedRandIndex(S_true, S_est)
  print(paste("Adjusted Rand Index =", round(ARI, 4)))
  
  # Compare reference and recovered partitions
  if (p >= 2) {
    
    par(mfrow=c(1,2), mar=c(4,4,4,1))
    
    cols_true = rainbow(length(unique(S_true)))
    cols_est = rainbow(K_mode)
    
    plot(Y[1,], Y[2,],
         col=cols_true[as.integer(factor(S_true))],
         pch=16, main="Reference partition",
         xlab="Y[1]", ylab="Y[2]")
    
    plot(Y[1,], Y[2,],
         col=cols_est[S_est],
         pch=16,
         main=paste0("Recovered partition\nARI = ", formatC(ARI, digits=3, format="f")),
         cex.main=0.9,
         xlab="Y[1]", ylab="Y[2]")
    
    points(mu_mean[,1], mu_mean[,2],
           pch=4, cex=2, lwd=3)
    
    par(mfrow=c(1,1))
  }
}
