# Independent R Hessian at the accepted gamlss.mx estimates. No refitting.
base <- "scratch/software_pairs/study"
rows <- jsonlite::read_json(file.path(base,"summary.json"))$rows
check <- function(row) {
    path <- file.path(base,row$id)
    d <- read.csv(file.path(path,"train.csv"))
    x <- model.matrix(y~.,d)
    t <- unlist(jsonlite::read_json(file.path(path,"R.json"))$theta)
    ll <- function(t) {
        a <- drop(x%*%t[2:6])
        b <- drop(x%*%t[if (row$name=="poisson_nb2") 7:11 else 8:12])
        lp <- switch(row$name,
            gaussian_t=dnorm(d$y,a,exp(t[7]/2),log=TRUE),
            gamma_lognormal=dgamma(d$y,shape=exp(t[7]),scale=exp(a-t[7]),log=TRUE),
            poisson_nb2=dpois(d$y,lambda=exp(a),log=TRUE))
        lq <- switch(row$name,
            gaussian_t=dt((d$y-b)*exp(-t[13]),df=2+exp(t[14]),log=TRUE)-t[13],
            gamma_lognormal=dlnorm(d$y,b,exp(t[13]),log=TRUE),
            poisson_nb2=dnbinom(d$y,mu=exp(b),size=exp(-t[12]),log=TRUE))
        lp <- lp + plogis(t[1],log.p=TRUE)
        lq <- lq + plogis(-t[1],log.p=TRUE)
        sum(pmax(lp,lq)+log1p(exp(-abs(lp-lq))))
    }
    stopifnot(abs(ll(t)-row$gamlss$ll)<1e-6)
    H <- -numDeriv::hessian(ll,t)
    list(id=row$id, information=H, covariance=chol2inv(chol(H)))
}
eligible <- Filter(function(r) isTRUE(r$mixglm$passed) && isTRUE(r$gamlss$passed),rows)
out <- parallel::mclapply(eligible, check, mc.cores=5,mc.set.seed=FALSE)
stopifnot(!any(vapply(out,inherits,TRUE,"try-error")))
jsonlite::write_json(out,file.path(base,"external.json"),auto_unbox=TRUE,digits=16)
