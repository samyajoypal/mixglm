library(gamlss.mx)
work <- "scratch/rand_matched_20261218"
d <- read.csv(file.path(work, "design.csv"))
budget <- as.integer(Sys.getenv("RAND_CYCLES","1000"))
stopifnot(budget %in% c(1000L,2000L))
if (budget != 1000L) {
    work <- file.path(work, "extended")
    dir.create(work,showWarnings=FALSE)
}
stopifnot(nrow(d) == 5912L, packageVersion("gamlss.mx") == "6.0.4")
pack <- function(m, p) {
    stopifnot(m[[1]]$family[1]=="NBI", m[[2]]$family[1]=="PO")
    unname(c(qlogis(p), coef(m[[1]], what="mu"), coef(m[[1]], what="sigma"),
             coef(m[[2]], what="mu")))
}

# Instrument the installed code at the entry and exit of its outer EM loop.
# The two random subsample GLMs have already been fitted at entry. The first
# membership calculation in this version uses equal priors.
where <- asNamespace("gamlss.mx")
expressions <- as.list(body(gamlss.mx::gamlssMX))
before <- which(vapply(expressions, function(e) is.call(e) && identical(e[[1]], as.name("while")), TRUE))
stopifnot(length(before)==1)
trace("gamlssMX", where=where, print=FALSE, at=c(before,before+1L), tracer=quote({
    if (is.null(.GlobalEnv$record$initial)) {
        .GlobalEnv$record$initial <- .GlobalEnv$pack(allModels, .5)
        .GlobalEnv$record$first_post <- W[,1]
    } else {
        .GlobalEnv$record$iterations <- iter.num-1
        .GlobalEnv$record$last_deviance_change <- abs(olddv-newdv)
    }
}))
run <- function(seed) {
    record <<- new.env(parent=emptyenv())
    warns <- character()
    obj <- tryCatch(withCallingHandlers(
        gamlss.mx::gamlssMX(y ~ age+female+coins+education, data=d, K=2,
            family=list(NBI, PO), prob=c(.5,.5),
            control=MX.control(cc=1e-8, n.cyc=budget+1L, trace=FALSE, plot=FALSE, seed=seed),
            g.control=gamlss.control(c.crit=1e-8, n.cyc=100, trace=FALSE)),
        warning=function(w) {
            warns <<- unique(c(warns, paste(deparse(conditionCall(w)), conditionMessage(w))))
            invokeRestart("muffleWarning")
        }), error=identity)
    out <- list(seed=seed, warnings=warns, initial=record$initial, iterations=record$iterations,
                last_deviance_change=record$last_deviance_change)
    if (is.null(out$initial)) stop("initialisation failed: ", if (inherits(obj,"error")) conditionMessage(obj))
    writeBin(as.numeric(record$first_post), file.path(work, paste0(seed,".bin")))
    if (inherits(obj,"error")) {
        out$error <- conditionMessage(obj)
    } else {
        out$theta <- pack(obj$models,obj$prob[1])
        out$native_loglik <- -obj$G.deviance/2
        out$components_converged <- unname(sapply(obj$models,"[[","converged"))
        out$nonfinite_residuals <- c(prior=sum(!is.finite(obj$residuals)),posterior=sum(!is.finite(obj$Presiduals)))
        out$vcov <- tryCatch(dim(vcov(obj)), error=function(e) conditionMessage(e))
    }
    stopifnot(length(record$iterations)==1)
    file <- file.path(work,paste0(seed,".json"))
    if (file.exists(file)) {
        old <- jsonlite::read_json(file,simplifyVector=TRUE)
        stopifnot(isTRUE(all.equal(out$theta,old$theta)), isTRUE(all.equal(out$initial,old$initial)))
    }
    jsonlite::write_json(out, file, auto_unbox=TRUE, digits=16, pretty=TRUE)
    c(seed=seed, iters=record$iterations, loglik=out$native_loglik)
}
res <- parallel::mclapply(1801:1805, run, mc.cores=5, mc.set.seed=FALSE)
print(res)
stopifnot(!any(vapply(res, inherits, TRUE, "try-error")))
