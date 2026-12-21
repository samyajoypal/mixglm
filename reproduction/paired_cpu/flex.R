# Custom driver, not a native FlexMix heterogeneous GLM. FlexMix performs the EM
# iteration; GAMLSS fits the two different weighted component regressions.
suppressPackageStartupMessages(library(flexmix))
setClass("FLXMRpair",contains="FLXMRglm",slots=c(pair="character"))
setMethod("FLXmstep","FLXMRpair",function(model,weights,components,...) {
    stopifnot(ncol(weights)==2L)
    if (is.null(flexrecord$error)) {
        flexrecord$error <- max(abs(weights[,1]-flexrecord$ref))
        stopifnot(flexrecord$error<1e-8)
    }
    families <- switch(model@pair, gaussian_t=list(NO(),TF(nu.link="logshiftto2")),
        gamma_lognormal=list(GA(),LOGNO()), poisson_nb2=list(PO(),NBI()))
    d <- data.frame(y=drop(model@y),model@x[,-1,drop=FALSE])
    step <- function(k) {
        fam <- families[[k]]
        w <- weights[,k]
        # Match the tiny-weight convention of gamlssMX.
        w[w < 1e-10] <- 0
        fit <- gamlss::gamlss(y~.,data=d,weights=w,family=fam,
                         control=gamlss.control(c.crit=1e-8,n.cyc=100,trace=FALSE))
        b <- unname(coef(fit,what="mu"))
        s <- if (fam$nopar>=2) unname(fitted(fit,what="sigma")[1]) else NULL
        nu <- if (fam$nopar>=3) unname(fitted(fit,what="nu")[1]) else NULL
        density <- function(x,y,...) {
            loc <- drop(x%*%b)
            y <- drop(y)
            switch(fam$family[1],NO=dnorm(y,loc,s,log=TRUE),
                   TF=dt((y-loc)/s,nu,log=TRUE)-log(s),
                   GA=dgamma(y,shape=1/s^2,scale=exp(loc)*s^2,log=TRUE),
                   LOGNO=dlnorm(y,loc,s,log=TRUE),PO=dpois(y,exp(loc),log=TRUE),
                   NBI=dnbinom(y,mu=exp(loc),size=1/s,log=TRUE))
        }
        new("FLXcomponent",parameters=list(model=fit),df=as.numeric(fit$df.fit),
            logLik=density,predict=function(x,...) fam$mu.linkinv(drop(x%*%b)))
    }
    lapply(1:2,step)
})

flexfit <- function(folder, design) {
    d <- read.csv(file.path(folder,"train.csv"))
    w <- readBin(file.path(folder,"initial.bin"),"double",nrow(d))
    flexrecord <<- new.env(parent=emptyenv())
    flexrecord$ref <- w
    model <- new("FLXMRpair",FLXMRglm(),pair=design)
    before <- proc.time()
    fit <- flexmix(y~.,data=d,k=2,cluster=cbind(w,1-w),model=model,
                   control=list(iter.max=1000L,tolerance=1e-10,minprior=0,verbose=0))
    cpu <- sum((proc.time()-before)[1:2])
    fits <- lapply(fit@components,function(x)x[[1]]@parameters$model)
    list(theta=pack(fits,fit@prior[1]),ll=as.numeric(logLik(fit)),iterations=fit@iter,
         converged=fit@converged && all(vapply(fits,function(x)x$converged,TRUE)),
         cpu=cpu,initial_error=flexrecord$error)
}
