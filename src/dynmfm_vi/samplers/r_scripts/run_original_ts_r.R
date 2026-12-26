#!/usr/bin/env Rscript
# run_original_ts_r.R
#
# Executes the original Telescoping Sampler code in `TS_sampler_dynMFM_mult.R`
# and the postprocessing logic in `Postprocessing_TS_mult.R` on an externally
# supplied dataset (CSV) and writes posterior summaries, point estimates,
# held-out predictive log-likelihood, and wall-clock runtime to JSON.
#
# Note: `TS_sampler_dynMFM_mult.R` and `Postprocessing_TS_mult.R` are sourced /
# evaluated dynamically in their original form without modifying those files.

suppressPackageStartupMessages({
  library(MASS)
  library(mvtnorm)
  library(bayesm)
  library(jsonlite)
})

parse_cli_args <- function(args) {
  out <- list(
    train = NULL,
    test = NULL,
    out = NULL,
    nsim = 30000L,
    burnin_frac = 0.1,
    trunc = 100L,
    k0 = 15L,
    seed = 42L,
    thin_pll = 108L,
    sF = 100.0,
    init_kmeans_means = FALSE,
    psm_out = NULL,
    alpha_draws_out = NULL,
    quiet = TRUE
  )
  i <- 1L
  while (i <= length(args)) {
    key <- args[[i]]
    if (startsWith(key, "--")) {
      name <- gsub("-", "_", substring(key, 3L), fixed = TRUE)
      if (name == "verbose") {
        out$quiet <- FALSE
        i <- i + 1L
        next
      }
      if (name == "init_kmeans_means") {
        out$init_kmeans_means <- TRUE
        i <- i + 1L
        next
      }
      if (i == length(args)) {
        stop(paste("Missing value for argument:", key))
      }
      val <- args[[i + 1L]]
      if (name %in% c("nsim", "trunc", "k0", "seed", "thin_pll")) {
        out[[name]] <- as.integer(val)
      } else if (name %in% c("burnin_frac", "sF", "sf")) {
        out$sF <- if (name %in% c("sF", "sf")) as.numeric(val) else out$sF
        if (name == "burnin_frac") out[[name]] <- as.numeric(val)
      } else if (name %in% c("train", "test", "out", "psm_out", "alpha_draws_out")) {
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
    stop("Usage: Rscript run_original_ts_r.R --train <train.csv> --out <out.json> [--test <test.csv>] [--nsim 30000] [--burnin-frac 0.1] [--trunc 100] [--k0 15] [--seed 42] [--thin-pll 108]")
  }
  out
}

# Resolve script directory cleanly under Rscript
get_script_dir <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    return(dirname(normalizePath(sub("^--file=", "", file_arg[1L]))))
  }
  getwd()
}

log_sum_exp <- function(x) {
  m <- max(x)
  if (!is.finite(m)) return(-Inf)
  m + log(sum(exp(x - m)))
}

# Effective sample size (Geyer's initial positive sequence, matching postprocessing_ts.py)
compute_ess <- function(x) {
  x <- as.numeric(x)
  n <- length(x)
  if (n < 4L) return(as.numeric(n))
  xc <- x - mean(x)
  v <- sum(xc * xc) / n
  if (v <= 0) return(as.numeric(n))
  acf_vals <- as.numeric(stats::acf(xc, lag.max = n - 1L, plot = FALSE, demean = FALSE)$acf)
  tau <- 1.0
  k <- 2L # acf_vals[1] is lag 0, acf_vals[2] is lag 1
  while (k <= length(acf_vals) - 1L) {
    pair_sum <- acf_vals[k] + acf_vals[k + 1L]
    if (is.na(pair_sum) || pair_sum <= 0) break
    tau <- tau + 2.0 * pair_sum
    k <- k + 2L
  }
  max(1.0, min(as.numeric(n), as.numeric(n) / tau))
}

# Greedy fallback assignment if len_valid == 0 in Postprocessing_TS_mult.R
match_to_centers_greedy <- function(mu_mat, centers) {
  k <- nrow(mu_mat)
  dmat <- matrix(0, nrow = k, ncol = k)
  for (i in seq_len(k)) {
    for (j in seq_len(k)) {
      diff <- mu_mat[i, ] - centers[j, ]
      dmat[i, j] <- sum(diff * diff)
    }
  }
  perm <- integer(k)
  used_cols <- logical(k)
  for (step in seq_len(k)) {
    best_val <- Inf
    best_i <- 1L
    best_j <- 1L
    for (i in seq_len(k)) {
      if (perm[i] != 0L) next
      for (j in seq_len(k)) {
        if (used_cols[j]) next
        if (dmat[i, j] < best_val) {
          best_val <- dmat[i, j]
          best_i <- i
          best_j <- j
        }
      }
    }
    perm[best_i] <- best_j
    used_cols[best_j] <- TRUE
  }
  perm
}

main <- function() {
  cfg <- parse_cli_args(commandArgs(trailingOnly = TRUE))
  script_dir <- get_script_dir()
  ts_script_path <- file.path(script_dir, "TS_sampler_dynMFM_mult.R")
  pp_script_path <- file.path(script_dir, "Postprocessing_TS_mult.R")
  if (!file.exists(ts_script_path)) stop(paste("Missing:", ts_script_path))
  if (!file.exists(pp_script_path)) stop(paste("Missing:", pp_script_path))

  # Load training observations: CSV is N x p -> transpose to p x N as expected by TS_sampler_dynMFM_mult.R
  Y_df <- utils::read.csv(cfg$train, header = TRUE, check.names = FALSE)
  Y <- t(as.matrix(Y_df))
  storage.mode(Y) <- "double"
  n_obs <- ncol(Y)
  k0_eff <- min(as.integer(cfg$k0), n_obs)

  # Extract the exact sampler code block from TS_sampler_dynMFM_mult.R
  ts_lines <- readLines(ts_script_path, warn = FALSE)
  start_idx <- grep("^Y = as\\.matrix\\(Y\\)", ts_lines)
  end_idx <- grep("^\\} # ending Gibbs sampler", ts_lines)
  if (length(start_idx) == 0L || length(end_idx) == 0L) {
    stop("Could not locate sampler block inside TS_sampler_dynMFM_mult.R")
  }
  sampler_lines <- ts_lines[start_idx[1L]:end_idx[1L]]

  # Override Nsim, k0, trunc, and G0 scale sF cleanly while preserving all algorithm logic verbatim
  sampler_lines <- sub("^Nsim=.*$", paste0("Nsim=", as.integer(cfg$nsim)), sampler_lines)
  sampler_lines <- sub("^k0=.*$", paste0("k0=", k0_eff), sampler_lines)
  sampler_lines <- sub("^trunc = .*$", paste0("trunc = ", as.integer(cfg$trunc)), sampler_lines)
  if (!is.null(cfg$sF) && is.finite(cfg$sF) && cfg$sF > 0) {
    sampler_lines <- sub(
      "^G0 = \\(100\\*g0/c0\\)\\*diag\\(1/R0\\^2\\)$",
      paste0("G0 = (", format(cfg$sF, scientific = FALSE), "*g0/c0)*diag(1/R0^2)"),
      sampler_lines
    )
  }
  if (isTRUE(cfg$init_kmeans_means)) {
    sampler_lines <- sub(
      "^#means\\[\\[1\\]\\] <- rbind\\(clust\\$centers\\)$",
      "means[[1]] <- rbind(clust$centers)",
      sampler_lines
    )
  }
  if (cfg$quiet) {
    sampler_lines <- sub(
      '^  if \\(g %% 1000 == 0\\) print\\(paste\\(g, "MCMC iterations have finished"\\)\\)$',
      "  # progress silenced",
      sampler_lines
    )
  }

  sampler_expr <- parse(text = sampler_lines)

  # Run the original R Telescoping Sampler inside an isolated environment
  env <- new.env(parent = globalenv())
  env$Y <- Y
  set.seed(cfg$seed)
  t0 <- proc.time()[["elapsed"]]
  eval(sampler_expr, envir = env)
  elapsed_sec <- proc.time()[["elapsed"]] - t0

  # Run postprocessing logic matching Postprocessing_TS_mult.R
  Nsim <- env$Nsim
  p <- env$p
  T_obs <- env$T
  trunc_val <- env$trunc
  k <- env$k
  k_plus <- env$k_plus
  a <- env$a
  val <- env$val
  means <- env$means
  vars <- env$vars
  N_counts <- env$N
  S <- env$S
  eta <- env$eta

  Burnin <- floor(cfg$burnin_frac * Nsim)
  post <- (Burnin + 1L):Nsim
  n_post <- length(post)

  p_K <- tabulate(k[post], nbins = trunc_val) / n_post
  p_Kplus <- tabulate(k_plus[post], nbins = trunc_val) / n_post

  K_mode <- which.max(p_K)
  E_K <- mean(k[post])
  sd_K <- if (n_post > 1L) stats::sd(k[post]) else 0.0

  K_plus_mode <- as.integer(names(which.max(table(k_plus[post]))))
  E_K_plus <- mean(k_plus[post])
  sd_K_plus <- if (n_post > 1L) stats::sd(k_plus[post]) else 0.0

  E_alpha <- mean(a[post])
  sd_alpha <- if (n_post > 1L) stats::sd(a[post]) else 0.0
  mh_accept_rate <- mean(val[post])

  ess_K <- compute_ess(k[post])
  ess_K_plus <- compute_ess(k_plus[post])
  ess_alpha <- compute_ess(a[post])

  # Postprocessing conditional on K+ == K_plus_mode (matching Postprocessing_TS_mult.R)
  iterations <- post[k_plus[post] == K_plus_mode]
  len <- length(iterations)
  if (len == 0L) stop("No iterations with the selected K+")

  mu_new <- vector("list", len)
  sig_new <- vector("list", len)
  N_00 <- vector("list", len)
  I_00 <- vector("list", len)
  eta_new <- vector("list", len)

  for (g in seq_len(len)) {
    gg <- iterations[g]
    mu_new[[g]] <- means[[gg]][1:K_plus_mode, , drop = FALSE]
    sig_new[[g]] <- vars[[gg]][, , 1:K_plus_mode, drop = FALSE]
    N_00[[g]] <- N_counts[[gg]][1:K_plus_mode]
    I_00[[g]] <- S[[gg]]
    eta_new[[g]] <- eta[[gg]][1:K_plus_mode]
    if (!all(tabulate(I_00[[g]], nbins = K_plus_mode) == N_00[[g]])) {
      stop(paste("Allocation/count mismatch in iteration", gg))
    }
  }

  mu_tt <- matrix(NA_real_, nrow = K_plus_mode * len, ncol = p)
  for (g in seq_len(len)) {
    rows <- ((g - 1L) * K_plus_mode + 1L):(g * K_plus_mode)
    mu_tt[rows, ] <- mu_new[[g]]
  }

  set.seed(12345L)
  if (K_plus_mode == 1L) {
    mu_cl <- matrix(1L, nrow = 1L, ncol = len)
    mu_centers <- matrix(colMeans(mu_tt), nrow = 1L)
  } else {
    mu_clust <- stats::kmeans(mu_tt, centers = K_plus_mode, nstart = 30L, iter.max = 300L)
    mu_centers <- mu_clust$centers
    mu_cl <- matrix(mu_clust$cluster, nrow = K_plus_mode, ncol = len)
  }

  valid <- apply(mu_cl, 2L, function(x) identical(sort(as.integer(x)), seq_len(K_plus_mode)))
  which_valid <- which(valid)
  len_valid <- length(which_valid)
  used_fallback <- FALSE

  if (len_valid == 0L) {
    used_fallback <- TRUE
    which_valid <- seq_len(len)
    len_valid <- len
    for (g in seq_len(len)) {
      mu_cl[, g] <- match_to_centers_greedy(mu_new[[g]], mu_centers)
    }
  }

  mu_reord <- array(NA_real_, dim = c(len_valid, K_plus_mode, p))
  sig_reord <- array(NA_real_, dim = c(p, p, K_plus_mode, len_valid))
  N_reord <- matrix(NA_integer_, nrow = len_valid, ncol = K_plus_mode)
  eta_reord <- matrix(NA_real_, nrow = len_valid, ncol = K_plus_mode)
  S_reord <- matrix(NA_integer_, nrow = len_valid, ncol = T_obs)

  for (g in seq_len(len_valid)) {
    gg <- which_valid[g]
    perm <- as.integer(mu_cl[, gg])
    mu_reord[g, perm, ] <- mu_new[[gg]]
    sig_reord[, , perm, g] <- sig_new[[gg]]
    N_reord[g, perm] <- N_00[[gg]]
    eta_reord[g, perm] <- eta_new[[gg]]
    S_reord[g, ] <- perm[I_00[[gg]]]
  }

  mu_mean <- apply(mu_reord, c(2L, 3L), mean)
  mu_mean <- matrix(mu_mean, nrow = K_plus_mode, ncol = p)
  sig_mean <- apply(sig_reord, c(1L, 2L, 3L), mean)
  sig_mean <- array(sig_mean, dim = c(p, p, K_plus_mode))
  eta_mean <- colMeans(eta_reord)

  getmode <- function(v) {
    uniqv <- unique(v)
    uniqv[which.max(tabulate(match(v, uniqv)))]
  }
  S_mode <- apply(S_reord, 2L, getmode)

  # Held-out predictive log-likelihood on test CSV (if provided)
  pred_log_lik <- NA_real_
  if (!is.null(cfg$test) && file.exists(cfg$test)) {
    Y_te_df <- utils::read.csv(cfg$test, header = TRUE, check.names = FALSE)
    Y_te <- as.matrix(Y_te_df)
    storage.mode(Y_te) <- "double"
    n_te <- nrow(Y_te)
    thin_step <- max(1L, as.integer(cfg$thin_pll))
    pll_idx <- post[seq(1L, length(post), by = thin_step)]
    M <- length(pll_idx)
    log_pred_draws <- matrix(NA_real_, nrow = M, ncol = n_te)

    for (m_i in seq_len(M)) {
      gg <- pll_idx[m_i]
      k_g <- k[gg]
      mu_g <- means[[gg]]
      sig_g <- vars[[gg]]
      eta_g <- pmax(eta[[gg]], 1e-300)
      log_comp <- matrix(NA_real_, nrow = n_te, ncol = k_g)
      for (j in seq_len(k_g)) {
        log_comp[, j] <- log(eta_g[j]) + mvtnorm::dmvnorm(
          Y_te,
          mean = mu_g[j, ],
          sigma = matrix(sig_g[, , j], nrow = p, ncol = p),
          log = TRUE
        )
      }
      log_pred_draws[m_i, ] <- apply(log_comp, 1L, log_sum_exp)
    }
    log_pred <- apply(log_pred_draws, 2L, log_sum_exp) - log(M)
    pred_log_lik <- mean(log_pred)
  }

  # Optional exact PSM and alpha posterior draws output
  if (!is.null(cfg$psm_out) && nzchar(cfg$psm_out)) {
    psm <- matrix(0.0, nrow = T_obs, ncol = T_obs)
    for (g in seq_len(n_post)) {
      s_g <- as.integer(S[[post[g]]])
      k_max_g <- max(s_g)
      Z_g <- matrix(0.0, nrow = T_obs, ncol = k_max_g)
      Z_g[cbind(seq_len(T_obs), s_g)] <- 1.0
      psm <- psm + tcrossprod(Z_g)
    }
    psm <- psm / n_post
    diag(psm) <- 1.0
    utils::write.table(psm, file = cfg$psm_out, row.names = FALSE, col.names = FALSE, sep = ",")
  }
  if (!is.null(cfg$alpha_draws_out) && nzchar(cfg$alpha_draws_out)) {
    a_post <- as.numeric(a[post])
    if (length(a_post) > 2000L) {
      keep_idx <- unique(round(seq(1L, length(a_post), length.out = 2000L)))
      a_post <- a_post[keep_idx]
    }
    writeLines(sprintf("%.10g", a_post), con = cfg$alpha_draws_out)
  }

  out_payload <- list(
    elapsed_sec = as.numeric(elapsed_sec),
    n_sim = as.integer(Nsim),
    burnin = as.integer(Burnin),
    trunc = as.integer(trunc_val),
    K_mode = as.integer(K_mode),
    E_K = as.numeric(E_K),
    sd_K = as.numeric(sd_K),
    p_K = as.numeric(p_K),
    K_plus_mode = as.integer(K_plus_mode),
    E_K_plus = as.numeric(E_K_plus),
    sd_K_plus = as.numeric(sd_K_plus),
    p_Kplus = as.numeric(p_Kplus),
    E_alpha = as.numeric(E_alpha),
    sd_alpha = as.numeric(sd_alpha),
    mh_accept_rate = as.numeric(mh_accept_rate),
    ess_K = as.numeric(ess_K),
    ess_K_plus = as.numeric(ess_K_plus),
    ess_alpha = as.numeric(ess_alpha),
    n_selected_kplus = as.integer(len),
    n_valid_perms = as.integer(len_valid),
    used_fallback = isTRUE(used_fallback),
    mu_mean = lapply(seq_len(K_plus_mode), function(j) as.numeric(mu_mean[j, ])),
    sig_mean = lapply(seq_len(K_plus_mode), function(j) unname(matrix(sig_mean[, , j], nrow = p, ncol = p))),
    eta_mean = as.numeric(eta_mean),
    S_mode = as.integer(S_mode) - 1L,
    pred_log_lik = as.numeric(pred_log_lik)
  )

  jsonlite::write_json(out_payload, path = cfg$out, auto_unbox = TRUE, digits = 12, na = "null")
}

main()
