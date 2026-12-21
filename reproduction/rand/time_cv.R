# One matched starting point per training fold, with no validation data in R.
suppressPackageStartupMessages(library(gamlss.mx))
verify_binding <- function() {
    expected <- Sys.getenv("PAIRED_CPU")
    if (nzchar(expected)) {
        line <- grep("^Cpus_allowed_list:",readLines("/proc/self/status"),value=TRUE)
        stopifnot(identical(trimws(sub(".*:","",line)),expected))
    }
}
verify_binding()
args <- commandArgs(trailingOnly=TRUE)
folder <- args[1]
id <- as.integer(args[2])
seed <- 1801L + id
d <- read.csv(file.path(folder,"train.csv"))
stopifnot(packageVersion("gamlss.mx") == "6.0.4", id %in% 0:4)
pack <- function(m, p) {
    stopifnot(m[[1]]$family[1]=="NBI", m[[2]]$family[1]=="PO")
    unname(c(qlogis(p),coef(m[[1]],what="mu"),coef(m[[1]],what="sigma"),
             coef(m[[2]],what="mu")))
}

# Instrument only entry and exit, leaving every outer iteration untouched.
record <- new.env(parent=emptyenv())
expressions <- as.list(body(gamlss.mx::gamlssMX))
before <- which(vapply(expressions, function(e)
    is.call(e) && identical(e[[1]],as.name("while")), TRUE))
stopifnot(length(before)==1)
trace("gamlssMX", where=asNamespace("gamlss.mx"), print=FALSE,
      at=c(before,before+1L), tracer=quote({
    if (is.null(.GlobalEnv$record$initial)) {
        .GlobalEnv$record$initial <- .GlobalEnv$pack(allModels,.5)
        .GlobalEnv$record$posterior <- W[,1]
        .GlobalEnv$record$start <- proc.time()
    } else {
        .GlobalEnv$record$time <- proc.time() - .GlobalEnv$record$start
        .GlobalEnv$record$iterations <- iter.num-1
        .GlobalEnv$record$change <- abs(olddv-newdv)
    }
}))
warns <- character()
obj <- withCallingHandlers(gamlss.mx::gamlssMX(
    y ~ age+female+coins+education, data=d, K=2, family=list(NBI,PO), prob=c(.5,.5),
    control=MX.control(cc=1e-8,n.cyc=4001L,trace=FALSE,plot=FALSE,seed=seed),
    g.control=gamlss.control(c.crit=1e-8,n.cyc=100,trace=FALSE)),
    warning=function(w) {
        warns <<- unique(c(warns,paste(deparse(conditionCall(w)),conditionMessage(w))))
        invokeRestart("muffleWarning")
    })
stopifnot(length(record$iterations)==1)
verify_binding()
writeBin(as.numeric(record$posterior),file.path(folder,"initial.bin"))
out <- list(seed=seed, initial=record$initial, theta=pack(obj$models,obj$prob[1]),
            cpu_seconds=unname(sum(record$time[1:2])), elapsed=unname(record$time[3]),
            iterations=record$iterations, change=record$change, warnings=warns,
            converged=all(sapply(obj$models,"[[","converged")) && record$change<=1e-8,
            ll=-obj$G.deviance/2,
            vcov=tryCatch(dim(vcov(obj)),error=function(e) conditionMessage(e)))
jsonlite::write_json(out,file.path(folder,"fitted.json"),auto_unbox=TRUE,digits=16,pretty=TRUE)
