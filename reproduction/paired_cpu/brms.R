# Bayesian predictive comparison only: no CPU or maximised likelihood ranking.
suppressPackageStartupMessages(library(brms))
args <- commandArgs(trailingOnly=TRUE)
options(mc.cores=1)
models <- list(
    mixture(gaussian(),student(),order="none"),
    mixture(Gamma(link="log"),lognormal(),order="none"),
    mixture(poisson(),negbinomial(),order="none"))
for (i in seq_along(models)) {
    fit <- NULL
    for (j in seq_len(as.integer(args[2]))) {
        folder <- file.path(args[1],"study",sprintf("%02d-%02d",c(7,27,47)[i],j-1L))
        data <- read.csv(file.path(folder,"train.csv"))
        test <- read.csv(file.path(folder,"test.csv"))
        seed <- 701000+100*i+j
        if (is.null(fit)) {
            priors <- c(set_prior("normal(0, 2.5)",class="b",dpar="mu1"),
                        set_prior("normal(0, 2.5)",class="b",dpar="mu2"))
            fit <- brm(y~x1+x2+x3+x4,data=data,family=models[[i]],prior=priors,
                       seed=seed,backend="rstan",chains=4,cores=1,iter=2000,warmup=1000,
                       control=list(adapt_delta=.95,max_treedepth=12),refresh=0)
        } else {
            fit <- update(fit,newdata=data,seed=seed,recompile=FALSE,refresh=0)
        }
        sampler <- rstan::get_sampler_params(fit$fit,inc_warmup=FALSE)
        ndiv <- sum(vapply(sampler,function(x)sum(x[,"divergent__"]),numeric(1)))
        ntree <- sum(vapply(sampler,function(x)sum(x[,"treedepth__"]>=12),numeric(1)))
        diag <- posterior::summarise_draws(posterior::as_draws_array(fit),"rhat","ess_bulk","ess_tail")
        rhat <- max(diag$rhat)
        ess <- min(diag$ess_bulk,diag$ess_tail)
        ll <- log_lik(fit,newdata=test,cores=1)
        stopifnot(ncol(ll)==1000,nrow(ll)==4000,all(is.finite(ll)))
        score <- mean(matrixStats::colLogSumExps(ll)-log(nrow(ll)))
        z <- list(seed=seed,score=score,divergences=ndiv,treedepth=ntree,
                  max_rhat=rhat,min_ess=ess,
                  passed=isTRUE(ndiv==0 && ntree==0 && rhat<=1.01 && ess>=400))
        jsonlite::write_json(z,file.path(folder,"brms.json"),digits=16,auto_unbox=TRUE)
        message(folder,"  ",score,"  ",z$passed)
    }
}
print(sessionInfo())
