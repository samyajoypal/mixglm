# Extract the common start and time the outer EM loop for each training sample.
suppressPackageStartupMessages(library(gamlss.mx))
stopifnot(packageVersion("gamlss.mx") == "6.0.4")
pack <- function(m, p) {
    part <- function(obj) {
        b <- coef(obj, what="mu")
        fam <- obj$family[1]
        scales <- switch(fam, NO=2*coef(obj,what="sigma"),
            TF=c(coef(obj,what="sigma"),coef(obj,what="nu")),
            GA=-2*coef(obj,what="sigma"), LOGNO=coef(obj,what="sigma"),
            PO=numeric(), NBI=coef(obj,what="sigma"), stop(fam))
        if (fam=="TF") stopifnot(obj$nu.link=="logshiftto2")
        c(b,scales)
    }
    unname(c(qlogis(p),part(m[[1]]),part(m[[2]])))
}

expressions <- as.list(body(gamlss.mx::gamlssMX))
atloop <- which(vapply(expressions,function(e)
    is.call(e) && identical(e[[1]],as.name("while")), TRUE))
stopifnot(length(atloop)==1)
trace("gamlssMX", where=asNamespace("gamlss.mx"), print=FALSE,
      at=c(atloop,atloop+1L), tracer=quote({
    if (is.null(.GlobalEnv$record$initial)) {
        .GlobalEnv$record$initial <- .GlobalEnv$pack(allModels,.5)
        if (isTRUE(.GlobalEnv$record$check_df) &&
            !.GlobalEnv$between_df(utils::tail(.GlobalEnv$record$initial,1))) stop("inadmissible start")
        if (isTRUE(.GlobalEnv$record$check_po)) {
            xx <- .GlobalEnv$record$x
            tt <- .GlobalEnv$record$initial
            p <- ncol(xx)
            yy <- .GlobalEnv$record$y
            a <- stats::dpois(yy,exp(drop(xx%*%tt[1+seq_len(p)])),log=TRUE)
            b <- stats::dnbinom(yy,mu=exp(drop(xx%*%tt[1+p+seq_len(p)])),
                                size=exp(-tt[2*p+2]),log=TRUE)
            if (max(abs(stats::plogis(a-b)-W[,1]))>1e-8) stop("incompatible initial weights")
        }
        .GlobalEnv$record$posterior <- W[,1]
        .GlobalEnv$record$start <- proc.time()
        if (isTRUE(.GlobalEnv$record$initial_only)) stop("initialisation only")
    } else {
        .GlobalEnv$record$cpu <- sum((proc.time() - .GlobalEnv$record$start)[1:2])
        .GlobalEnv$record$iterations <- iter.num-1
        .GlobalEnv$record$change <- abs(olddv-newdv)
    }
}))
between_df <- function(z) is.finite(z) && z>=log(1e-8) && z<=log(1e6)
run <- function(folder, attempt=0L, initial_only=FALSE) {
    cfg <- jsonlite::read_json(file.path(folder,"task.json"))
    d <- read.csv(file.path(folder,"train.csv"))
    families <- switch(cfg$name, gaussian_t=list(NO(),TF(nu.link="logshiftto2")),
        gamma_lognormal=list(GA(),LOGNO()), poisson_nb2=list(PO(),NBI()))
    record <<- new.env(parent=emptyenv())
    record$initial_only <- initial_only
    record$check_df <- isTRUE(cfg$grid) && cfg$name=="gaussian_t"
    record$check_po <- isTRUE(cfg$grid) && cfg$name=="poisson_nb2"
    record$x <- model.matrix(y~.,d)
    record$y <- d$y
    warns <- character()
    obj <- tryCatch(withCallingHandlers(gamlss.mx::gamlssMX(
        reformulate(names(d)[-1],"y"), data=d, K=2, family=families, prob=c(.5,.5),
        control=MX.control(cc=1e-8,n.cyc=1001L,trace=FALSE,plot=FALSE,seed=cfg$r_seed+attempt),
        g.control=gamlss.control(c.crit=1e-8,n.cyc=100,trace=FALSE)),
        warning=function(w) {
            warns <<- unique(c(warns,conditionMessage(w)))
            invokeRestart("muffleWarning")
        }),error=identity)
    if (inherits(obj,"error") && isTRUE(cfg$grid) && is.null(record$start) && attempt<9L)
        return(run(folder,attempt+1L,initial_only))
    out <- list(initial=record$initial,warnings=warns,iterations=record$iterations,attempt=attempt+1L,
                cpu=record$cpu,change=record$change)
    if (!is.null(record$posterior))
        writeBin(as.numeric(record$posterior), file.path(folder,"initial.bin"))
    if (inherits(obj,"error")) {
        out$error <- conditionMessage(obj)
    } else {
        out$theta <- pack(obj$models,obj$prob[1])
        out$ll <- -obj$G.deviance/2
        out$converged <- all(sapply(obj$models,"[[","converged")) && record$change<=1e-8
        out$vcov <- tryCatch(dim(vcov(obj)),error=function(e) conditionMessage(e))
    }
    jsonlite::write_json(out,file.path(folder,"R.json"),digits=16,auto_unbox=TRUE)
    cat(basename(folder),record$iterations,record$cpu,out$error,"\n")
}
if (sys.nframe()==0L) for (folder in commandArgs(trailingOnly=TRUE)) run(folder)
