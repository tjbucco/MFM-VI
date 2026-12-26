##############################################################################################
# Dynamic MFM telescoping sampler with multivariate Student-t components.
# INPUT: Y, a numeric p x T matrix (variables in rows, observations in columns).
# Load or generate Y before the sampler starts (optional examples below).
##############################################################################################
library(MASS)
library(mvtnorm)
library(bayesm)
set.seed(12345)

# OPTIONAL DATA GENERATION/LOADING
# Run the lines inside the desired block manually, or change its FALSE to TRUE.
# Leave all blocks FALSE to use your own already loaded Y.
# No dataset is selected automatically.

# multivariate mixture of 8 components components
# creating a mixture
if (FALSE) { # Optional: simulated mixture of eight Gaussian components
T=400; p=2 # setting dimensions
mu1 = c(2,0); mu2 = c(2,5); mu3 = c(6,0); mu4 = c(6,5); mu5 = c(10,0); mu6 = c(10,5); mu7 = c(14,0); mu8 = c(14,5)
Eta <- rep(0.125,8)
Mu <- matrix(c(mu1, mu2, mu3, mu4, mu5, mu6, mu7, mu8), nrow=8, byrow=TRUE)
Sigma = array(data=diag(2), dim=c(2,2,8))
# function to create a multivariate normal mixtiure
MultVar_RandomNormal <- function(N, eta, mu, sigma, z) {
  K <- length(mu[1, ])
  r <- length(mu[, 1])
  y <- matrix(0, N, r)
  if (missing(z)) {
    z <- sample(1:K, N, replace = TRUE, prob = eta);
  }
  #print(table(z))
  for (k in 1:K) {
    nk = sum(z == k)
    if (nk > 0) {
      y[z == k, ] <- matrix(mvrnorm(nk, mu[, k], sigma[, , k]), nrow=nk, ncol=r)
    }
  }
  return(list(y = y, z = z, eta = eta, mu = mu, sigma = sigma))
}
ygen <- MultVar_RandomNormal(N=T, eta=Eta, mu=t(Mu), sigma=Sigma)
Y=t(ygen$y)
# plot the charts
par(mfrow=c(1,1))
plot(density(Y[1,]), type="l")
plot(Y[1,], Y[2,])
#p=dim(Y)[1]
#T=dim(Y)[2]
} # end loop for generating the mixture
# a function for mixing distributions

#Thyroid dataset
if (FALSE) { # Optional: Thyroid dataset
library(mclust)
data(thyroid)
summary(thyroid)
print(thyroid)
Y=thyroid[,2:6]
Y=t(Y)
p=dim(Y)[1]
T=dim(Y)[2]
par(mfrow=c(1,1))
plot(density(Y[1,]), type="l")
plot(Y[1,], Y[2,])
} #end loop for creating Thyroid dataset

# Olive oils data
if (FALSE) { # Optional: Olive oil dataset
  library(FlexDir)
  data <- oliveoil
  data1 <- data[,-c(1, 2)]
  T= dim(data1)[1]
  p= dim(data1)[2]
  Y=t(as.matrix(data1))
  # visualise plots
  par(mfrow=c(1,1))
  plot(Y[1,], Y[2,])
}


# SOIL dataset (already standardized; 2000 observations, 4 features)
if (TRUE) { # Optional: SOIL dataset
  soil <- read.csv("/Users/mgrushan/Documents/My private Mac/TU Hlawatch group/Codes for TS/soil_preprocessed_std_N2000_p4.csv")
  Y <- t(as.matrix(soil[, c("band1", "band2", "band3", "band4")]))
  # Ground-truth labels are retained for evaluation only; not used by the sampler.
  S_true <- as.integer(factor(soil$class))
  K_true <- length(unique(S_true))
  p <- nrow(Y)
  T <- ncol(Y)
}


############################################# Code for dynamic MFM starts #############################################

##############################################################################################
#                                  Telescoping sampler                                       #
##############################################################################################
# setting initial conditions and prior distributions
Y = as.matrix(Y)
p = nrow(Y); T = ncol(Y)
stopifnot(p >= 2, T >= 2, all(is.finite(Y)))

Nsim=50000
# Student-t hyperparameter (fixed, irrespective of the dataset).
nu = 6
stopifnot(length(Nsim)==1L, !is.na(Nsim), Nsim >= 2L,
          length(nu)==1L, is.finite(nu), nu > 0)
# Observation-specific scales: retain only the current draw.
u = rep(1,T)
# setting the initial number of clusters and their means and variances
{
k0=15
stopifnot(k0 <= T, k0 >= 1)
k=rep(0, Nsim)
k[1] <- k0 # initiating k
k_plus = rep(0, Nsim)
k_plus[1] = k0
trunc = 100 # maximum allowed K (truncated prior)
stopifnot(trunc >= k0)
### prior for component weights
# Dirichlet parameter
alpha=1
eta <- list()
eta[[1]] <- rep(1/k0,k0)

# Prior for alpha_eta (total Dirichlet concentration)
alpha_prior = "Gamma" # choose "Gamma" or "F"
a_alpha = 1; b_alpha = 0.3 # Gamma(shape, rate)
adf1=6; adf2=3             # F degrees of freedom
stopifnot(alpha_prior %in% c("Gamma", "F"))
a=rep(0, Nsim)
if (alpha_prior == "Gamma") {
  a[1] <- rgamma(1, shape=a_alpha, rate=b_alpha)
} else {
  a[1] <- rf(1, df1=adf1, df2=adf2)
}
#a[1] <- 0.60
### initialising Si latent allocations of observations Yi 
clust <- kmeans(t(Y), centers = k0, nstart = 30, iter.max=300, algorithm="MacQueen")
S <- list()
S[[1]] <- clust$cluster
###################################################### Generate components distributions parameters
# setting initial cluster means and variances
### component means
b0 <- apply(Y, 1, median)
# defining range of the data in the direction i
R0 <- apply(Y, 1, function(x) diff(range(x)))
if (any(R0 <= 0)) stop("Each variable must have a positive range for the specified prior")
B0 = diag(R0^2)
############## generating means
means <- list()
# Initialise component means by sampling from their Gaussian prior
means[[1]] = matrix(0, nrow=k[1], ncol=p)
for (j in 1:k[1]) {
  means[[1]][j,] <- mvtnorm::rmvnorm(1, mean=b0, sigma=B0)
}
#means[[1]] <- rbind(clust$centers)
############################################################
### component variances
c0 = 2.5+(p-1)/2
g0 = 0.5+(p-1)/2

# Common prior scale multiplier for all datasets (adjust if needed)
sG <- 100/6
# Smaller sG implies a larger prior expected component scale matrix
# All other component prior hyperparameters are computed from Y and p
stopifnot(length(sG) == 1L, is.finite(sG), sG > 0)
G0 = (sG*g0/c0)*diag(1/R0^2)
# C0 in this code equals Psi/2 in TJ's specification:
# Lambda_k | C0 ~ W(2*c0, (2*C0)^(-1)),
# 2*C0 ~ W(2*g0, G0^(-1)).

C0 <- list()
C0[[1]] <- matrix(0, p, p)
#C0[[1]] = bayesm::rwishart(nu=2*g0, V=0.5*chol2inv(chol(G0)))$W
C0[[1]]=g0*solve(G0) # initialise C0
################ generating Student-t scale matrices
# vars stores the scale matrix; for nu > 2, marginal covariance is nu/(nu-2)*vars
# Retain the original positive definite initial scale choice
vars <- list()
vars[[1]] = array(rep(0, p*p), dim=c(p,p,k[1]))
#for (j in 1:k[1]) {vars[[1]][,,j]=chol2inv(chol(bayesm::rwishart(nu=2*c0, V=0.5*chol2inv(chol(C0[[1]])))$W))}
for (j in 1:k[1]) {vars[[1]][,,j]=0.5*C0[[1]]}
####################################################################################################
### set help functions for updating S
### Setting the Number of counts
N <- list()
N[[1]] = tabulate(S[[1]], nbins=k[1])
# hyperparameters bor BNB distribution
a_l=1; a_pi=4; b_pi=3
rho = rep(0, Nsim) # log acceptance probabilities in the MH step
val=rep(0, Nsim)
} # end initial conditions

#############################################################################################
#                                      Gibbs sampler                                        #
#############################################################################################
for (g in 2:Nsim) { # open Gibbs sampler
  if (g %% 1000 == 0) print(paste(g, "MCMC iterations have finished"))
  #g=2
  ### step 1 - update the partition C
  # step 1 (a) classify observations and determine new partition
  S[[g]] = rep(0,T)
  
  # Work with log probabilities to avoid numerical underflow
  logmat = sapply(1:k[g-1], function(j) {
    log(eta[[g-1]][j]) + mvtnorm::dmvt(t(Y), delta=means[[g-1]][j,],
                                       sigma=vars[[g-1]][,,j], df=nu, log=TRUE)
  })
  logmat = matrix(logmat, nrow=T, ncol=k[g-1])
  logmat = logmat - apply(logmat, 1, max)
  mat = exp(logmat)
  S[[g]] = apply(mat, 1, function(x) sample(1:k[g-1], 1, prob=x, replace=TRUE))
  
  # step 1 (b)
  N[[g]] = tabulate(S[[g]], k[g-1])
  k_plus[g] = sum(N[[g]]!= 0)
   
  # relabeling the components such that the first K+ clusters are non-empty
  # indices of non-empty clusters
  ikp <- which(N[[g]]!=0)
  ke1 <- which(N[[g]]==0)
  indices <- c(ikp, ke1)
  # rearrange parameters so that nonempty clusters are ordered first
  # Keep occupied counts only; new empty counts are appended in Step 4
  N[[g]] <- N[[g]][ikp]
  # preserve the previous iteration's stored draws for postprocessing
  eta_old <- eta[[g-1]][indices]
  
  # rearrange means and variances without overwriting stored draws
  means_old <- means[[g-1]][indices,,drop=FALSE]
  vars_old <- vars[[g-1]][,,indices,drop=FALSE]

  # Rearrange latent allocations S[[g]]
  new_labels = integer(k[g-1])
  new_labels[indices] = seq_len(k[g-1])
  S[[g]] = new_labels[S[[g]]]
  
  # Step 1 (c): sample scales immediately after the marginal t allocation
  # update (joint conditional draw of S and u)
  for (j in 1:k_plus[g]) {
    idx = which(S[[g]]==j)
    delta = mahalanobis(t(Y[,idx,drop=FALSE]), center=means_old[j,],
                        cov=vars_old[,,j])
    u[idx] = rgamma(length(idx), shape=(nu+p)/2, rate=(nu+delta)/2)
  }

  ### Step 2 - Update the parameters of mixture distributions of non-empty components
  # Step 2 (a) - update parameters of mixture components
  invB0 = chol2inv(chol(B0))
  means[[g]] = matrix(rep(0), nrow=k_plus[g], ncol=p)
  vars[[g]] = array(0, dim=c(p,p,k_plus[g]))
  
  for (j in 1:k_plus[g]) { 
      
      # Scale matrix: inverse Wishart conditional given u and previous mean
      idx = which(S[[g]]==j)
      sum2=matrix(0,p,p)
      for (i in idx) {
        residual = Y[,i] - means_old[j,]
        sum2 = sum2 + u[i]*tcrossprod(residual)
      }
      CK=C0[[g-1]] + sum2/2
      ck=c0 + N[[g]][j]/2
      vars[[g]][,,j] = bayesm::rwishart(nu=ck*2, V=0.5*chol2inv(chol(CK)))$IW
      #vars[[g]][,,j] = chol2inv(chol(bayesm::rwishart(nu=ck*2, V=0.5*chol2inv(chol(CK)))$W))
      #ATTENTION: parametrisation in "bayesm": nu=2*co, V=0.5*C0^(-1)
      
      # Mean: weighted sufficient statistics conditional on u
      sum1=rep(0,p)
      for (i in idx) {sum1=sum1+u[i]*Y[,i]}
      sum_u = sum(u[idx])
      invSigma = chol2inv(chol(vars[[g]][,,j]))
      BK = chol2inv(chol(invB0 + sum_u*invSigma))
      bk = as.vector(BK%*%(invB0%*%b0 + invSigma%*%sum1))
      means[[g]][j,] = mvtnorm::rmvnorm(1, mean=bk, sigma=BK)
  }
  
  # Step 2 (b) - update hyperparameters (unchanged, C0 = Psi/2)

  Varsum = matrix(rep(0), nrow=p, ncol=p)
  for (j in 1:k_plus[g]) {
  Varsum = Varsum + chol2inv(chol(vars[[g]][,,j]))} 
  
  V1=NULL
  V1=G0 + Varsum
  nu1=g0+k_plus[g]*c0
  C0[[g]] = bayesm::rwishart(nu=2*nu1, V=0.5*chol2inv(chol(V1)))$W
  
   ### Step 3 - draw new values of k and a
  
  # Step 3 (a) - draw new values of K from p(K|C,a)
  if (k_plus[g] > trunc) stop("K+ exceeds the truncation point")
  # function to calculate prior for K ~ BNB(a_j. a_pi, b_pi)
  lp_k <- function(x) lgamma(a_l+x-1) + lbeta(a_l+a_pi, x-1+b_pi) - lgamma(a_l) - lgamma(x) - lbeta(a_pi, b_pi)
  # functions to calculate the rest of the posterior for K
  lrat1 <- function(x) k_plus[g]*log(a[g-1]) + lgamma(x+1) - k_plus[g]*log(x) - lgamma(x-k_plus[g]+1)
  logsumK <- function(x) {
    sumK=0
    for (jj in 1:k_plus[g]) {sumK = sumK + (lgamma(N[[g]][jj]+a[g-1]/x)-lgamma(1+a[g-1]/x))}
    return(sumK)
  }  
  
  # calculate a vector pK of posterior probabilities for K
  lpK = rep(-Inf, trunc)
  K_values = k_plus[g]:trunc
  lpK[K_values] = lp_k(K_values) + lrat1(K_values) + logsumK(K_values)

  # normalising
  max_pK = max(lpK[K_values])
  pK = exp(lpK - max_pK)
  pK = pK/sum(pK)

  # sample new K
  k[g] = sample(1:trunc,1,prob=pK, replace=TRUE)

# Block 3 (b)
# MH step to sample A - Dirichlet parameter   
s=0.35 # log-scale proposal SD; tune from the observed acceptance rate
#a_p=exp(rnorm(1,log(a[g-1]),s))
# generate proposal value of a
la_p <- log(a[g-1]) + rnorm(1, 0, s)
a_p <- exp(la_p)
# function to calculate prior distribution p(a)
logpa <- function(x) {
  if (alpha_prior == "Gamma") {
    dgamma(x, shape=a_alpha, rate=b_alpha, log=TRUE)
  } else {
    df(x, df1=adf1, df2=adf2, log=TRUE)
  }
}
# function to calculate posterior distribution p(a|C,K)
#first ratio
logpa1 <- function(x) lgamma(x) - lgamma(T+x) + k_plus[g]*log(x)
#product of the second ratio
logsuma2 <- function(x) {
  sumK_a=0
  for (jj in 1:k_plus[g]) {sumK_a = sumK_a + (lgamma(N[[g]][jj]+x/k[g])-lgamma(1+x/k[g]))}
  return(sumK_a)
}  
# ratio of the proposal and the previous values
lrho <- logpa(a_p) - logpa(a[g-1]) + logpa1(a_p) - logpa1(a[g-1]) +
        logsuma2(a_p) - logsuma2(a[g-1]) + log(a_p) - log(a[g-1])
rho[g] = min(0, lrho) # log acceptance probability
val[g] = as.integer(is.finite(lrho) && log(runif(1)) < rho[g])
a[g] = if (val[g] == 1) a_p else a[g-1]


# Step 4
# Step 4 (a) add K - K+ empty components and sample their parameters from the prior
if (k[g]>k_plus[g]) {
ke=k[g]-k_plus[g]
N[[g]] = c(N[[g]][1:k_plus[g]], rep(0,ke))

# generate locations and variances from the prior
# variances
vars_temp = array(0, dim=c(p,p,ke))
for (j in 1:ke) {vars_temp[,,j]=bayesm::rwishart(nu=2*c0, V=0.5*chol2inv(chol(C0[[g]])))$IW}
vars[[g]] <- array(c(vars[[g]],vars_temp), dim=c(p,p,k[g]))

# means
means_temp = matrix(0, nrow=ke, ncol=p)
for (j in 1:ke) {
means_temp[j,]=mvtnorm::rmvnorm(1, mean=b0, sigma=B0)
}
means[[g]] = rbind(means[[g]], means_temp)
}

# Step 4 (b) sample weights from multinomial Dirichlet
et = a[g]/k[g] + N[[g]]
gam = rgamma(k[g], shape=et, rate=1)
if (sum(gam) == 0) stop("Numerical underflow in the Dirichlet weight draw")
eta[[g]] = gam/sum(gam)
stopifnot(length(N[[g]]) == k[g], length(eta[[g]]) == k[g],
          sum(N[[g]]) == T, all(u > 0), all(is.finite(u)))

} # ending Gibbs sampler

############################################# Code for dynamic MFM ends ###############################################

###################################################################################
###                                Diagnostics                                  ###
###################################################################################
par(mfrow = c(1,1))
Burnin = floor(0.1*Nsim)
post = (Burnin+1):Nsim
k
k_plus
plot(rho[-1], type="l", ylab="log MH acceptance probability")
plot(val[-1], type="l", ylab="MH accepted (1/0)")
plot(a, type="l")
mean(a[post])
mean(val[post]) # MH acceptance rate
# checking k and k_plus
# k
plot(k[1:Nsim], type="l")
plot(k[post], type="l")
mean(k[post])
sd(k[post])
# k_plus
plot(k_plus[1:Nsim], type="l")
plot(k_plus[post], type="l")
mean(k_plus[post])
sd(k_plus[post])
k1 <- k_plus[post]
# thinning k
k.new = k1[seq(1, length(k1), 5)]
plot(k.new, type="l")
mean(k.new)
sd(k.new)
#mode
getmode <- function(v) {
  uniqv <- unique(v)
  uniqv[which.max(tabulate(match(v, uniqv)))]
}
print(getmode(k[post]))
print(getmode(k_plus[post]))
print(getmode(k.new))

# checking convergence
plot(cumsum(k[1:Nsim])/(1:Nsim), lwd=2, ty="l", xlim=c(0,Nsim), xlab="Iterations", ylab="")
plot(cumsum(k_plus[1:Nsim])/(1:Nsim), lwd=2, ty="l", xlim=c(0,Nsim), xlab="Iterations", ylab="")
plot(cumsum(a[1:Nsim])/(1:Nsim), lwd=2, ty="l", xlim=c(0,Nsim), xlab="Iterations", ylab="")
######################################################################################################################
if (length(k_plus[post]) >= 2L) plot(density(k_plus[post]))
# thinning every 5th value
k1 <- k_plus[post]
k.new = k1[seq(1, length(k1), 5)]
if (length(k.new) >= 2L) plot(density(k.new)) 

####Posterior of K:
K_vector = k[post]
p_K = tabulate(K_vector, nbins=max(K_vector))/length(K_vector)
barplot(p_K, xlab="K", names.arg=1:length(p_K), ylab="p(K|y)")
# K_ is the posterior mode of K
K_ = which.max(p_K); K_
mean(K_vector)
median(K_vector)
quantile(K_vector, probs=c(0.25,0.5,0.75))

