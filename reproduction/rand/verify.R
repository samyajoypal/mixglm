# Independent likelihood and numerical checks. Unadjusted native estimates stay separate.
root <- "scratch/rand_matched_20261218"
fits <- jsonlite::read_json(file.path(root,"fits.json"),simplifyVector=FALSE)
adjusted <- jsonlite::read_json(file.path(root,"sensitivity.json"),simplifyVector=FALSE)
d <- read.csv("scratch/rand_matched_20261218/design.csv")
X <- model.matrix(~age+female+coins+education,d)
loglik <- function(t) {
    a <- plogis(t[1],log.p=TRUE)+dnbinom(d$y,mu=exp(drop(X%*%t[2:6])),size=exp(-t[7]),log=TRUE)
    b <- plogis(-t[1],log.p=TRUE)+dpois(d$y,lambda=exp(drop(X%*%t[8:12])),log=TRUE)
    sum(pmax(a,b)+log1p(exp(-abs(a-b))))
}
contrast <- numeric(12)
contrast[c(3,9)] <- c(-10,10)/fits$data$scale_ddof0[[1]]
check <- function(fit) {
    t <- unlist(fit$theta)
    H <- -numDeriv::hessian(loglik,t)
    V <- chol2inv(chol(H))
    se <- sqrt(drop(crossprod(contrast,V%*%contrast)))
    stopifnot(abs(loglik(t)-fit$loglik)<1e-7, abs(se-fit$se_louis)<1e-5)
    list(loglik=loglik(t),se_numerical=se,se_abs_diff=abs(se-fit$se_louis),
         D=sum(contrast*t),max_abs_mean_score=max(abs(numDeriv::grad(loglik,t)))/nrow(d))
}
native <- list()
for (pkg in c("mixglm","gamlss")) {
    for (row in fits$paired_starts) {
        stopifnot(abs(loglik(unlist(row[[pkg]]$theta))-row[[pkg]]$common_loglik)<1e-7)
    }
    if (fits$selected[[pkg]]$n_valid>0 && !length(fits$selected[[pkg]]$withheld))
        native[[pkg]] <- check(fits$selected[[pkg]])
}
ext <- jsonlite::read_json(file.path(root,"extended.json"),simplifyVector=FALSE)
if(ext$selected$n_valid>0 && !length(ext$selected$withheld)) native$extended_R <- check(ext$selected)
res <- list(native=native,external=lapply(adjusted$selected, check),R=R.version.string,
            versions=as.list(sapply(c("gamlss.mx","gamlss","gamlss.dist","numDeriv"),
                       function(k) as.character(packageVersion(k)))))
jsonlite::write_json(res,file.path(root,"R_check.json"),auto_unbox=TRUE,pretty=TRUE,digits=16)
print(res)
