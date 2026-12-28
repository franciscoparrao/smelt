# Reference outputs from CAST for the AOA / kNNDM parity tests
# (tests/cast_parity.rs). Regenerate with:
#   Rscript tests/parity/cast_reference.R tests/fixtures/cast_parity
# Requires CAST (>= 1.1.2), twosamples, sf. Every case is seeded.

suppressPackageStartupMessages({ library(CAST); library(sf) })
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args)) args[1] else "tests/fixtures/cast_parity"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
w <- function(x, f) write.csv(x, file.path(out, f), row.names = FALSE)
fmt <- function(x) sprintf("%.17g", x)

sample_design <- function(design, n, seed) {
  set.seed(seed)
  if (design == "random") {
    xy <- cbind(runif(n, 0, 100), runif(n, 0, 100))
  } else if (design == "clustered") {
    nc <- max(3, n %/% 25)
    cx <- runif(nc, 10, 90); cy <- runif(nc, 10, 90)
    id <- sample(nc, n, replace = TRUE)
    xy <- cbind(cx[id] + rnorm(n, 0, 2), cy[id] + rnorm(n, 0, 2))
  } else { # regular, with small jitter
    s <- ceiling(sqrt(n))
    g <- expand.grid(x = (seq_len(s) - 0.5) * 100 / s, y = (seq_len(s) - 0.5) * 100 / s)
    g <- g[sample(nrow(g), n), ]
    xy <- cbind(g$x + rnorm(n, 0, 0.3), g$y + rnorm(n, 0, 0.3))
  }
  colnames(xy) <- c("x", "y")
  xy
}

# Smooth synthetic predictor fields over the 100 x 100 domain.
predictors <- function(xy) {
  x <- xy[, 1]; y <- xy[, 2]
  data.frame(
    p1 = sin(x / 15) + cos(y / 20),
    p2 = x / 100 + 0.3 * sin(y / 7),
    p3 = exp(-((x - 60)^2 + (y - 40)^2) / 800),
    p4 = (x * y) / 1e4,
    p5 = cos((x + y) / 25)
  )
}

pred_grid <- function(m = 40) {
  g <- expand.grid(x = (seq_len(m) - 0.5) * 120 / m - 10,
                   y = (seq_len(m) - 0.5) * 120 / m - 10)
  as.matrix(g)
}

w(predictors(pred_grid(40)), "aoa_newdata.csv")  # shared by every AOA case
seed <- 100
for (design in c("random", "clustered", "regular")) {
  for (n in c(50, 200, 1000)) {
    seed <- seed + 1
    xy <- sample_design(design, n, seed)
    train <- predictors(xy)
    set.seed(seed + 1000)
    weight <- data.frame(t(round(runif(5, -0.2, 1), 3)))  # one may be negative
    names(weight) <- names(train)
    # 5-fold CV folds: random for odd seeds, spatially blocked for even ones.
    if (seed %% 2 == 1) {
      fold <- sample(rep(1:5, length.out = n))
    } else {
      fold <- as.integer(cut(xy[, 1], 5))
    }
    CVtest <- split(seq_len(n), fold)
    CVtrain <- lapply(CVtest, function(te) setdiff(seq_len(n), te))
    newxy <- pred_grid(40)
    newdata <- predictors(newxy)

    tag <- sprintf("%s_%d", design, n)
    for (cv in c("cv", "nocv")) {
      td <- if (cv == "cv") {
        trainDI(train = train, weight = weight, CVtest = CVtest, CVtrain = CVtrain,
                verbose = FALSE)
      } else {
        trainDI(train = train, weight = weight, useCV = FALSE, verbose = FALSE)
      }
      a <- suppressMessages(aoa(newdata, trainDI = td, verbose = FALSE))
      ctag <- sprintf("aoa_%s_%s", tag, cv)
      w(data.frame(train, fold = fold), paste0(ctag, "_train.csv"))
      w(data.frame(name = names(weight), w = fmt(unlist(weight))), paste0(ctag, "_weight.csv"))
      w(data.frame(train_dist_avrg = fmt(td$trainDist_avrg),
                   train_di = fmt(td$trainDI)), paste0(ctag, "_ref_train.csv"))
      w(data.frame(di = fmt(a$DI), aoa = a$AOA), paste0(ctag, "_ref_new.csv"))
      w(data.frame(avrgmean = fmt(td$trainDist_avrgmean), threshold = fmt(td$threshold)),
        paste0(ctag, "_ref_scalar.csv"))
    }

    # kNNDM in geographical space, hierarchical clustering, fixed predpoints.
    tp <- st_as_sf(data.frame(xy), coords = c("x", "y"), crs = 32719)
    pp <- st_as_sf(data.frame(pred_grid(32)), coords = c("x", "y"), crs = 32719)
    for (k in c(5, 10)) {
      if (n < 4 * k) next
      set.seed(seed + k)
      kn <- suppressMessages(knndm(tp, predpoints = pp, k = k, maxp = 0.5,
                                   clustering = "hierarchical", linkf = "ward.D2"))
      ks <- suppressWarnings(stats::ks.test(kn$Gj, kn$Gij, alternative = "greater"))
      ktag <- sprintf("knndm_%s_k%d", tag, k)
      w(data.frame(xy), paste0(ktag, "_train.csv"))
      w(data.frame(pred_grid(32)), paste0(ktag, "_pred.csv"))
      w(data.frame(gj = fmt(kn$Gj), gjstar = fmt(kn$Gjstar), cluster = kn$clusters),
        paste0(ktag, "_ref_train.csv"))
      w(data.frame(gij = fmt(kn$Gij)), paste0(ktag, "_ref_pred.csv"))
      w(data.frame(w = fmt(kn$W), q = as.character(kn$q),
                   ks_stat = fmt(unname(ks$statistic)), ks_p = fmt(ks$p.value),
                   ks_exact = as.integer(grepl("Exact", ks$method))),
        paste0(ktag, "_ref_scalar.csv"))
    }
  }
}
cat("CAST", as.character(packageVersion("CAST")), "- fixtures in", out, "\n")
