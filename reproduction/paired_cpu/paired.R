# Serial worker. Only the native optimisers are timed, not the interprocess calls.
source("reproduction/software/simulation.R")
source("reproduction/software/gamlss2.R")
if (Sys.getenv("WITH_FLEX")=="1") source("reproduction/paired_cpu/flex.R")
core <- function() {
    line <- grep("^Cpus_allowed_list:",readLines("/proc/self/status"),value=TRUE)
    value <- trimws(sub(".*:","",line))
    stopifnot(length(value)==1L, value==Sys.getenv("PAIRED_CPU"))
    value
}
check <- function(x) if (length(x)!=1L || !isTRUE(x)) stop("initialisation mismatch")

if (Sys.getenv("WITH_FCR")=="1") {
    stopifnot(requireNamespace("flexCountReg"),packageVersion("flexCountReg")=="1.0.0")
    ns <- asNamespace("flexCountReg")
    # Omit the unused pooled initialiser, include EM and both likelihood polishes.
    b <- as.list(body(get(".fcr_fm_search",ns)))
    where <- function(sym) {
        i <- which(vapply(b,function(e) is.call(e) && identical(e[[1]],as.name("<-")) &&
            identical(e[[2]],as.name(sym)),logical(1)))
        stopifnot(length(i)==1)
        i
    }
    trace(".fcr_fm_search",where=ns,print=FALSE,at=c(where("direct"),where("best_ll")),
        tracer=quote({
            if (is.null(.GlobalEnv$count$start)) {
                stopifnot(n_starts==1, strategies[1]=="user")
                ref <- .GlobalEnv$count$ref
                tau <- .fcr_fm_eval(starts[[1]],spec)$tau[,1]
                stopifnot(length(tau)==length(ref))
                .GlobalEnv$count$err <- max(abs(ref-tau))
                .GlobalEnv$check(.GlobalEnv$count$err < 1e-8)
                .GlobalEnv$count$start <- proc.time()
            } else {
                .GlobalEnv$count$cpu <- sum((proc.time()-.GlobalEnv$count$start)[1:2])
                .GlobalEnv$count$conv <- isTRUE(fits[[best]]$converged)
            }
        }))
}
countfit <- function(folder) {
    d <- read.csv(file.path(folder,"train.csv"))
    t <- unlist(jsonlite::read_json(file.path(folder,"R.json"))$initial)
    count <<- new.env(parent=emptyenv())
    count$ref <- readBin(file.path(folder,"initial.bin"),"double",nrow(d))
    m <- flexCountReg::countreg_mix(reformulate(names(d)[-1],"y"),data=d,
        family=c("POISSON","NB2"),components=2L,n_starts=1L,seed=4711,
        start.vals=c(t[-1],t[1]),control=flexCountReg::mixture_control(em_tol=1e-8))
    b <- unname(coef(m))
    stopifnot(length(b)==length(t),length(count$cpu)==1L)
    list(initial_error=count$err,theta=c(tail(b,1),head(b,-1)),
         cpu=count$cpu,converged=count$conv,ll=as.numeric(logLik(m)))
}
do_one <- function(method,folder) {
    cfg <- jsonlite::read_json(file.path(folder,"task.json"))
    if (method=="start") {
        run(folder,initial_only=TRUE)
    } else if (method=="gamlss") {
        old <- jsonlite::read_json(file.path(folder,"R.json"))
        ref <- readBin(file.path(folder,"initial.bin"),"double",cfg$n)
        run(folder,old$attempt-1L)
        new <- jsonlite::read_json(file.path(folder,"R.json"))
        check(identical(old$initial,new$initial) && identical(old$attempt,new$attempt) &&
              identical(ref,readBin(file.path(folder,"initial.bin"),"double",cfg$n)))
    } else {
        file <- switch(method,count="count.json",flex="flex.json",gamlss2="rs.json")
        value <- tryCatch(switch(method,count=countfit(folder),flex=flexfit(folder,cfg$name),
                                 gamlss2=fit_one(folder,cfg$name)),
                          error=function(e) list(error=conditionMessage(e)))
        jsonlite::write_json(value,file.path(folder,file),auto_unbox=TRUE,digits=16)
    }
}
if (sys.nframe()==0L) {
packages <- c("gamlss","gamlss.mx","gamlss.dist","gamlss2",
              if (Sys.getenv("WITH_FLEX")=="1") "flexmix",
              if (Sys.getenv("WITH_FCR")=="1") "flexCountReg")
jsonlite::write_json(list(R=R.version.string,cpu=core(),node=Sys.info()[["nodename"]],
    packages=setNames(lapply(packages,function(x) as.character(packageVersion(x))),packages)),
    commandArgs(trailingOnly=TRUE)[1],auto_unbox=TRUE)
input <- file("stdin","r")
repeat {
    line <- readLines(input,n=1L)
    if (!length(line)) break
    fields <- strsplit(line,"\t",fixed=TRUE)[[1]]
    before <- core()
    do_one(fields[1],fields[2])
    cat("PAIRED",fields[1],before,core(),"\n")
    flush(stdout())
}
}
