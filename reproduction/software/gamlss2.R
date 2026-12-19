# Match the initial predictors and time only the gamlss2 RS optimiser.
suppressPackageStartupMessages({library(gamlss.dist); library(gamlss2)})
stopifnot(packageVersion("gamlss2") == "0.1.0")
timed_rs <- function(...) {
    before <- proc.time()
    fit <- gamlss2::RS(...)
    fit$cpu <- sum((proc.time() - before)[1:2])
    fit
}

fit_one <- function(folder, design) {
    d <- read.csv(file.path(folder,"train.csv"))
    x <- model.matrix(y~.,d)
    t <- unlist(jsonlite::read_json(file.path(folder,"R.json"))$initial)
    fam <- switch(design, gaussian_t=list(NO(),TF()),
        gamma_lognormal=list(GA(),LOGNO()), poisson_nb2=list(PO(),NBI()))
    f <- mixture_family(fam)
    p <- ncol(x)
    last <- 1+p+(design!="poisson_nb2")
    s <- data.frame(c1.mu=drop(x%*%t[1+seq_len(p)]),
        c2.mu=drop(x%*%t[last+seq_len(p)]),
        c2.sigma=t[last+p+1],pi2=-t[1])
    if (design=="gaussian_t") {
        s$c1.sigma <- t[p+2]/2
        s$c2.nu <- log(2+exp(t[2*p+4]))
    }
    if (design=="gamma_lognormal") s$c1.sigma <- -t[p+2]/2
    s <- s[,f$names]
    ref <- readBin(file.path(folder,"initial.bin"),"double",nrow(d))
    discrepancy <- max(abs(f$responsibilities(f$map2par(s),d$y)[,1]-ref))
    stopifnot(discrepancy<1e-8)
    # Formula order follows the family parameter order, even for named lists.
    form <- setNames(rep(list(~1),length(f$names)),f$names)
    form$c1.mu <- reformulate(names(d)[-1],"y")
    form$c2.mu <- reformulate(names(d)[-1])
    r <- gamlss2(form,data=d,family=f,start=s,optimizer=timed_rs,
                 eps=1e-10,maxit=c(1000,100),trace=FALSE)
    b <- coef(r)
    extract <- function(p) unname(b[startsWith(names(b),paste0(p,".p."))])
    stopifnot(length(extract("c1.mu"))==p,length(extract("c2.mu"))==p)
    t <- c(-extract("pi2"),extract("c1.mu"),
           switch(design,gaussian_t=2*extract("c1.sigma"),
                  gamma_lognormal=-2*extract("c1.sigma"),poisson_nb2=NULL),
           extract("c2.mu"),extract("c2.sigma"))
    if (design=="gaussian_t") {
        if (exp(extract("c2.nu")) <= 2) stop("fitted df outside common range")
        t <- c(t,log(exp(extract("c2.nu"))-2))
    }
    stopifnot(length(t)==length(b),is.finite(r$cpu),length(r$cpu)==1)
    V <- tryCatch(vcov(r,method="joint"),error=function(e) NULL)
    list(initial_error=discrepancy,theta=t,cpu=r$cpu,iterations=r$iterations,
         converged=r$converged,ll=as.numeric(logLik(r)),covdim=dim(V))
}
if (sys.nframe()==0L) {
base <- "scratch/software_pairs/study"
rows <- jsonlite::read_json(file.path(base,"summary.json"))$rows
single <- function(row) {
    folder <- file.path(base,row$id)
    out <- file.path(folder,"rs.json")
    if (!is.null(row$initial_error) && !file.exists(out)) {
        res <- tryCatch(fit_one(folder,row$name),error=function(e) list(error=conditionMessage(e)))
        jsonlite::write_json(res,out,digits=16,auto_unbox=TRUE)
    }
}
if ("--check" %in% commandArgs(trailingOnly=TRUE)) {
    for (name in unique(sapply(rows,"[[","name"))) {
        row <- Filter(function(r) r$name==name && !is.null(r$initial_error),rows)[[1]]
        print(fit_one(file.path(base,row$id),name))
    }
} else {
    invisible(parallel::mclapply(rows,single,mc.cores=5,mc.set.seed=FALSE))
}
}
