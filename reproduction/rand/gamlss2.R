source("reproduction/software/gamlss2.R")
base <- "scratch/rand_matched_20261218"
run_rand <- function(i) {
    full <- i<5
    folder <- if (full) base else file.path(base,"matched_cv",as.character(i-5))
    stem <- as.character(1801+i)
    out <- file.path(folder,if (full) paste0(stem,"-rs.json") else "rs.json")
    if (file.exists(out)) return(NULL)
    model <- file.path(folder,if (full) paste0(stem,".json") else "fitted.json")
    t <- unlist(jsonlite::read_json(model)$initial)
    d <- read.csv(file.path(folder,if (full) "design.csv" else "train.csv"))
    x <- model.matrix(y~.,d)
    f <- mixture_family(list(NBI(),PO()))
    s <- data.frame(c1.mu=drop(x%*%t[2:6]),c1.sigma=t[7],c2.mu=drop(x%*%t[8:12]),pi2=-t[1])
    ref <- readBin(file.path(folder,if (full) paste0(stem,".bin") else "initial.bin"),
                   "double",nrow(d))
    discrepancy <- max(abs(f$responsibilities(f$map2par(s),d$y)[,1]-ref))
    stopifnot(discrepancy<1e-8)
    form <- list(y~age+female+coins+education,~1,~age+female+coins+education,~1)
    r <- gamlss2(form,data=d,family=f,start=s,optimizer=timed_rs,
                 eps=1e-12,maxit=c(4000,100),trace=FALSE)
    b <- coef(r)
    stopifnot(length(b)==12,sum(startsWith(names(b),"c2.mu."))==5L,
              names(b)[12]=="pi2.p.(Intercept)")
    V <- vcov(r,method="joint")
    stopifnot(identical(names(b),colnames(V)))
    res <- list(initial_error=discrepancy,theta=unname(c(-b[12],b[1:11])),cpu=r$cpu,
                converged=r$converged,iterations=r$iterations,ll=as.numeric(logLik(r)),
                age_var=V[2,2]+V[8,8]-2*V[2,8])
    jsonlite::write_json(res,out,digits=16,auto_unbox=TRUE)
}
if (sys.nframe()==0L) {
    result <- parallel::mclapply(0:9,run_rand,mc.cores=5,mc.set.seed=FALSE)
    stopifnot(!any(vapply(result,inherits,TRUE,"try-error")))
}
