#!/usr/bin/env Rscript
# run_lca_ts_r.R
#
# Runs the official R Telescoping Sampler for Latent Class Analysis
# (`telescope::sampleLCA` + `telescope::identifyMixture`, Frühwirth-Schnatter,
# Malsiner-Walli, & Grün, 2021, Section 6.3.2) on an externally supplied
# categorical dataset (CSV, 1-indexed integer categories) and writes posterior
# summaries, Table D.3-style category probability profiles, held-out predictive
# log-likelihood, and wall-clock runtime to JSON.

suppressPackageStartupMessages({
  library(telescope)
  library(jsonlite)
})

parse_cli_args <- function(args) {
  out <- list(
    train = NULL,
    test = NULL,
    out = NULL,
    cat_sizes = NULL,
    nsim = 30000L,
    burnin_frac = 0.1,
    thin = 1L,
    trunc = 100L,
    k0 = 10L,
    seed = 42L,
    prior_k = "BNB_143",
    prior_alpha = "F_6_3",
    thin_pll = 100L,
    psm_out = NULL,
    alpha_draws_out = NULL
  )
  i <- 1L
  while (i <= length(args)) {
    key <- args[[i]]
    if (startsWith(key, "--")) {
      name <- gsub("-", "_", substring(key, 3L), fixed = TRUE)
      if (i == length(args)) stop(paste("Missing value for argument:", key))
      val <- args[[i + 1L]]
      if (name %in% c("nsim", "thin", "trunc", "k0", "seed", "thin_pll")) {
        out[[name]] <- as.integer(val)
      } else if (name == "burnin_frac") {
        out[[name]] <- as.numeric(val)
      } else if (name %in% c("train", "test", "out", "cat_sizes", "prior_k", "prior_alpha", "psm_out", "alpha_draws_out")) {
        out[[name]] <- val
      } else {
        stop(paste("Unknown argument:", key))
      }
      i <- i + 2L
    } else {
      stop(paste("Unexpected positional argument:", key))
    }
  }
  if (is.null(out$train) || is.null(out$out)) {
    stop("Usage: Rscript run_lca_ts_r.R --train <train.csv> --out <out.json> [--test <test.csv>] [--cat-sizes 3,3,4] [--nsim 30000] [--burnin-frac 0.1] [--thin 1] [--trunc 100] [--k0 10] [--seed 42]")
  }
  out
}

log_sum_exp <- function(x) {
  m <- max(x)
  if (!is.finite(m)) return(-Inf)
  m + log(sum(exp(x - m)))
}

compute_ess <- function(x) {
  x <- as.numeric(x)
  n <- length(x)
  if (n < 4L) return(as.numeric(n))
  xc <- x - mean(x)
  v <- sum(xc * xc) / n
  if (v <= 0) return(as.numeric(n))
  acf_vals <- as.numeric(stats::acf(xc, lag.max = n - 1L, plot = FALSE, demean = FALSE)$acf)
  tau <- 1.0
  k <- 2L
  while (k <= length(acf_vals) - 1L) {
    pair_sum <- acf_vals[k] + acf_vals[k + 1L]
    if (is.na(pair_sum) || pair_sum <= 0) break
    tau <- tau + 2.0 * pair_sum
    k <- k + 2L
  }
  max(1.0, min(as.numeric(n), as.numeric(n) / tau))
}

match_to_centers_greedy <- function(pi_mat, centers) {
  # pi_mat: D x K, centers: D x K
  k <- ncol(pi_mat)
  dmat <- matrix(0, nrow = k, ncol = k)
  for (i in seq_len(k)) {
    for (j in seq_len(k)) {
      diff <- pi_mat[, i] - centers[, j]
      dmat[i, j] <- sum(diff * diff)
    }
  }
  perm <- integer(k)
  used <- logical(k)
  for (step in seq_len(k)) {
    best_val <- Inf
    best_i <- 1L
    best_j <- 1L
    for (i in seq_len(k)) {
      if (perm[i] != 0L) next
      for (j in seq_len(k)) {
        if (used[j]) next
        if (dmat[i, j] < best_val) {
          best_val <- dmat[i, j]
          best_i <- i
          best_j <- j
        }
      }
    }
    perm[best_i] <- best_j
    used[best_j] <- TRUE
  }
  perm
}

# Patch missing `drop = FALSE` in telescope::sampleLCA when K_j == 1
make_safe_sampleLCA <- function() {
  src <- paste(deparse(telescope::sampleLCA), collapse = "\n")
  src <- gsub("pi_j\\[,\\s*low\\[j\\]:up\\[j\\]\\]", "pi_j[, low[j]:up[j], drop = FALSE]", src)
  fn <- eval(parse(text = src))
  environment(fn) <- environment(telescope::sampleLCA)
  fn
}

main <- function() {
  cfg <- parse_cli_args(commandArgs(trailingOnly = TRUE))

  Y_df <- utils::read.csv(cfg$train, header = TRUE, check.names = FALSE)
  y <- as.matrix(Y_df)
  storage.mode(y) <- "integer"
  N <- nrow(y)
  r <- ncol(y)

  if (!is.null(cfg$cat_sizes) && nzchar(cfg$cat_sizes)) {
    cat_sizes <- as.integer(strsplit(cfg$cat_sizes, ",", fixed = TRUE)[[1L]])
    if (length(cat_sizes) != r) stop("Length of --cat-sizes must match ncol(y)")
  } else {
    cat_sizes <- as.integer(apply(y, 2L, max))
  }
  D <- sum(cat_sizes)
  a0 <- rep(1.0, D)

  burnin <- max(1L, as.integer(floor(cfg$burnin_frac * cfg$nsim)))
  post_iters <- max(1L, as.integer(cfg$nsim) - burnin)
  thin <- max(1L, as.integer(cfg$thin))
  M <- max(1L, as.integer(floor(post_iters / thin)))
  Kmax <- as.integer(cfg$trunc)
  Kinit <- min(as.integer(cfg$k0), N, Kmax, nrow(unique(y)))

  priorOnK <- priorOnK_spec(cfg$prior_k)
  priorOnAlpha <- priorOnAlpha_spec(cfg$prior_alpha)

  set.seed(cfg$seed)
  cl_y <- stats::kmeans(y, centers = Kinit, nstart = 25L, iter.max = 50L)
  S_0 <- as.integer(cl_y$cluster)
  eta_0 <- as.numeric(tabulate(S_0, nbins = Kinit)) / N
  eta_0 <- pmax(eta_0, 1e-6)
  eta_0 <- eta_0 / sum(eta_0)

  pi_0 <- do.call("cbind", lapply(seq_len(r), function(j) {
    tab <- table(factor(S_0, levels = seq_len(Kinit)),
                 factor(y[, j], levels = seq_len(cat_sizes[j])))
    # Laplace-smooth only if a row has zero total
    rs <- rowSums(tab)
    mat <- matrix(as.numeric(tab), nrow = Kinit, ncol = cat_sizes[j])
    for (k in seq_len(Kinit)) {
      if (rs[k] > 0) {
        mat[k, ] <- mat[k, ] / rs[k]
      } else {
        mat[k, ] <- rep(1.0 / cat_sizes[j], cat_sizes[j])
      }
    }
    mat
  }))

  sampleLCA_safe <- make_safe_sampleLCA()
  t0 <- proc.time()[["elapsed"]]
  res <- sampleLCA_safe(
    y = y,
    S = S_0,
    pi = pi_0,
    eta = eta_0,
    a0 = a0,
    M = M,
    burnin = burnin,
    thin = thin,
    Kmax = Kmax,
    G = "MixDynamic",
    priorOnK = priorOnK,
    priorOnWeights = priorOnAlpha,
    verbose = FALSE
  )
  elapsed_sec <- proc.time()[["elapsed"]] - t0

  Eta <- res$Eta
  Pi <- res$Pi
  Nk <- res$Nk
  S <- res$S
  K_vec <- as.integer(res$K)
  Kplus <- as.integer(rowSums(Nk != 0, na.rm = TRUE))
  alpha <- as.numeric(res$alpha)
  acc <- as.numeric(res$acc)
  nonnormpost_mode <- res$nonnormpost_mode

  p_K <- tabulate(K_vec, nbins = Kmax) / M
  p_Kplus <- tabulate(Kplus, nbins = Kmax) / M

  K_mode <- which.max(p_K)
  E_K <- mean(K_vec)
  sd_K <- if (M > 1L) stats::sd(K_vec) else 0.0
  K_q <- as.numeric(stats::quantile(K_vec, probs = c(0.25, 0.5, 0.75)))

  Kplus_hat <- which.max(p_Kplus)
  E_K_plus <- mean(Kplus)
  sd_K_plus <- if (M > 1L) stats::sd(Kplus) else 0.0
  Kplus_q <- as.numeric(stats::quantile(Kplus, probs = c(0.25, 0.5, 0.75)))

  E_alpha <- mean(alpha)
  sd_alpha <- if (M > 1L) stats::sd(alpha) else 0.0
  mh_accept_rate <- sum(acc) / M
  ess_K <- compute_ess(K_vec)
  ess_K_plus <- compute_ess(Kplus)

  # Identify components conditional on K+ == Kplus_hat (matching Bayesian_LCA.R)
  index <- Kplus == Kplus_hat
  M0 <- sum(index)
  Nk_clean <- Nk
  Nk_clean[is.na(Nk_clean)] <- 0
  Nk_Kplus <- Nk_clean[index, , drop = FALSE] > 0

  Pi_inter <- Pi[index, , , drop = FALSE]
  Pi_Kplus <- array(0.0, dim = c(M0, D, Kplus_hat))
  for (j in seq_len(D)) {
    Pi_Kplus[, j, ] <- matrix(Pi_inter[, , j][Nk_Kplus], nrow = M0, ncol = Kplus_hat)
  }

  Eta_inter <- Eta[index, , drop = FALSE]
  Eta_Kplus <- matrix(Eta_inter[Nk_Kplus], nrow = M0, ncol = Kplus_hat)
  Eta_Kplus <- sweep(Eta_Kplus, 1L, rowSums(Eta_Kplus), "/")

  w_idx <- which(index)
  S_Kplus <- matrix(0L, nrow = M0, ncol = N)
  for (i in seq_along(w_idx)) {
    m <- w_idx[i]
    perm_S <- integer(Kmax)
    perm_S[Nk_clean[m, ] != 0] <- seq_len(Kplus_hat)
    S_Kplus[i, ] <- perm_S[S[m, ]]
  }

  used_fallback <- FALSE
  non_perm_rate <- 0.0

  if (Kplus_hat == 1L) {
    pi_mean <- matrix(apply(Pi_Kplus, 2L, mean), nrow = 1L, ncol = D)
    pi_sd <- matrix(apply(Pi_Kplus, 2L, stats::sd), nrow = 1L, ncol = D)
    pi_sd[is.na(pi_sd)] <- 0.0
    eta_mean <- c(1.0)
    S_mode <- rep(1L, N)
  } else {
    Func_init <- nonnormpost_mode[[Kplus_hat]]$pi
    # identifyMixture expects centers as K x D or D x K? Check Bayesian_LCA.R:
    # nonnormpost_mode[[Kplus_hat]]$pi is passed directly.
    id_res <- tryCatch(
      identifyMixture(Pi_Kplus, Pi_Kplus, Eta_Kplus, S_Kplus, Func_init),
      error = function(e) NULL
    )
    if (!is.null(id_res) && !is.null(id_res$Mu) && dim(id_res$Mu)[1L] > 0L && is.finite(id_res$non_perm_rate) && id_res$non_perm_rate < 1.0) {
      non_perm_rate <- as.numeric(id_res$non_perm_rate)
      pi_mean <- t(matrix(apply(id_res$Mu, c(2L, 3L), mean), nrow = D, ncol = Kplus_hat))
      pi_sd <- t(matrix(apply(id_res$Mu, c(2L, 3L), stats::sd), nrow = D, ncol = Kplus_hat))
      pi_sd[is.na(pi_sd)] <- 0.0
      eta_mean <- as.numeric(colMeans(id_res$Eta))
      S_mode <- apply(id_res$S, 2L, function(x) which.max(tabulate(x, nbins = Kplus_hat)))
    } else {
      used_fallback <- TRUE
      non_perm_rate <- 1.0
      centers <- t(Func_init) # D x Kplus_hat if Func_init is K x D
      if (nrow(centers) != D) centers <- Func_init
      Pi_reord <- array(0.0, dim = c(M0, D, Kplus_hat))
      Eta_reord <- matrix(0.0, nrow = M0, ncol = Kplus_hat)
      S_reord <- matrix(0L, nrow = M0, ncol = N)
      for (i in seq_len(M0)) {
        perm <- match_to_centers_greedy(matrix(Pi_Kplus[i, , ], nrow = D, ncol = Kplus_hat), centers)
        Pi_reord[i, , perm] <- Pi_Kplus[i, , ]
        Eta_reord[i, perm] <- Eta_Kplus[i, ]
        S_reord[i, ] <- perm[S_Kplus[i, ]]
      }
      pi_mean <- t(matrix(apply(Pi_reord, c(2L, 3L), mean), nrow = D, ncol = Kplus_hat))
      pi_sd <- t(matrix(apply(Pi_reord, c(2L, 3L), stats::sd), nrow = D, ncol = Kplus_hat))
      pi_sd[is.na(pi_sd)] <- 0.0
      eta_mean <- as.numeric(colMeans(Eta_reord))
      S_mode <- apply(S_reord, 2L, function(x) which.max(tabulate(x, nbins = Kplus_hat)))
    }
  }

  # Held-out predictive log-likelihood on test CSV (if provided)
  pred_log_lik <- NA_real_
  if (!is.null(cfg$test) && file.exists(cfg$test)) {
    Y_te_df <- utils::read.csv(cfg$test, header = TRUE, check.names = FALSE)
    y_te <- as.matrix(Y_te_df)
    storage.mode(y_te) <- "integer"
    n_te <- nrow(y_te)

    # Precompute one-hot matrix X_te (n_te x D)
    X_te <- matrix(0.0, nrow = n_te, ncol = D)
    offsets <- c(0L, cumsum(cat_sizes)[-r])
    for (i in seq_len(n_te)) {
      for (j in seq_len(r)) {
        X_te[i, offsets[j] + y_te[i, j]] <- 1.0
      }
    }

    thin_step <- max(1L, as.integer(cfg$thin_pll))
    pll_idx <- seq(1L, M, by = thin_step)
    M_pll <- length(pll_idx)
    log_pred_draws <- matrix(NA_real_, nrow = M_pll, ncol = n_te)

    for (mi in seq_len(M_pll)) {
      m <- pll_idx[mi]
      k_m <- K_vec[m]
      eta_m <- pmax(as.numeric(Eta[m, seq_len(k_m)]), 1e-300)
      pi_m <- matrix(Pi[m, seq_len(k_m), ], nrow = k_m, ncol = D)
      log_pi_m <- log(pmax(pi_m, 1e-300))
      # log_comp: n_te x k_m
      log_comp <- X_te %*% t(log_pi_m)
      log_comp <- sweep(log_comp, 2L, log(eta_m), "+")
      log_pred_draws[mi, ] <- apply(log_comp, 1L, log_sum_exp)
    }
    log_pred <- apply(log_pred_draws, 2L, log_sum_exp) - log(M_pll)
    pred_log_lik <- mean(log_pred)
  }

  # Optional exact PSM and alpha posterior draws output
  if (!is.null(cfg$psm_out) && nzchar(cfg$psm_out)) {
    psm <- matrix(0.0, nrow = N, ncol = N)
    for (m in seq_len(M)) {
      s_m <- as.integer(S[m, ])
      k_max_m <- max(s_m)
      Z_m <- matrix(0.0, nrow = N, ncol = k_max_m)
      Z_m[cbind(seq_len(N), s_m)] <- 1.0
      psm <- psm + tcrossprod(Z_m)
    }
    psm <- psm / M
    diag(psm) <- 1.0
    utils::write.table(psm, file = cfg$psm_out, row.names = FALSE, col.names = FALSE, sep = ",")
  }
  if (!is.null(cfg$alpha_draws_out) && nzchar(cfg$alpha_draws_out)) {
    a_post <- as.numeric(alpha)
    if (length(a_post) > 2000L) {
      keep_idx <- unique(round(seq(1L, length(a_post), length.out = 2000L)))
      a_post <- a_post[keep_idx]
    }
    writeLines(sprintf("%.10g", a_post), con = cfg$alpha_draws_out)
  }

  out_payload <- list(
    elapsed_sec = as.numeric(elapsed_sec),
    n_sim = as.integer(cfg$nsim),
    burnin = as.integer(burnin),
    M_stored = as.integer(M),
    thin = as.integer(thin),
    trunc = as.integer(Kmax),
    K_mode = as.integer(K_mode),
    E_K = as.numeric(E_K),
    sd_K = as.numeric(sd_K),
    K_q25 = as.numeric(K_q[1L]),
    K_q50 = as.numeric(K_q[2L]),
    K_q75 = as.numeric(K_q[3L]),
    p_K = as.numeric(p_K),
    K_plus_mode = as.integer(Kplus_hat),
    E_K_plus = as.numeric(E_K_plus),
    sd_K_plus = as.numeric(sd_K_plus),
    K_plus_q25 = as.numeric(Kplus_q[1L]),
    K_plus_q50 = as.numeric(Kplus_q[2L]),
    K_plus_q75 = as.numeric(Kplus_q[3L]),
    p_Kplus = as.numeric(p_Kplus),
    E_alpha = as.numeric(E_alpha),
    sd_alpha = as.numeric(sd_alpha),
    mh_accept_rate = as.numeric(mh_accept_rate),
    ess_K = as.numeric(ess_K),
    ess_K_plus = as.numeric(ess_K_plus),
    n_selected_kplus = as.integer(M0),
    non_perm_rate = as.numeric(non_perm_rate),
    used_fallback = isTRUE(used_fallback),
    pi_mean = lapply(seq_len(Kplus_hat), function(k) as.numeric(pi_mean[k, ])),
    pi_sd = lapply(seq_len(Kplus_hat), function(k) as.numeric(pi_sd[k, ])),
    eta_mean = as.numeric(eta_mean),
    S_mode = as.integer(S_mode) - 1L,
    pred_log_lik = as.numeric(pred_log_lik)
  )

  jsonlite::write_json(out_payload, path = cfg$out, auto_unbox = TRUE, digits = 12, na = "null")
}

main()
