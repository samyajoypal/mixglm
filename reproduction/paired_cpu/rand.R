source("reproduction/paired_cpu/paired.R")
source("reproduction/rand/gamlss2.R")
args <- commandArgs(trailingOnly=TRUE)
base <- args[1]
i <- as.integer(args[2])
folder <- file.path(base,"matched_cv",as.character(i))
stopifnot(i %in% 0:4)
before <- core()
run_rand(i+5L)
stopifnot(core()==before)
# The RAND benchmark lists NB2 first; both additional drivers list Poisson first.
other <- file.path(folder,"reversed")
dir.create(other)
stopifnot(file.copy(file.path(folder,"train.csv"),other))
t <- unlist(jsonlite::read_json(file.path(folder,"fitted.json"))$initial)
w <- readBin(file.path(folder,"initial.bin"),"double",6000L)
writeBin(1-w,file.path(other,"initial.bin"))
jsonlite::write_json(list(initial=c(-t[1],t[8:12],t[2:7])),
                    file.path(other,"R.json"),digits=16)
for (key in c("count","flex")) {
    result <- tryCatch({
        z <- if (key=="count") countfit(other) else flexfit(other,"poisson_nb2")
        a <- z$theta
        z$theta <- c(-a[1],a[7:12],a[2:6])
        z
    },error=function(e) list(error=conditionMessage(e)))
    stopifnot(core()==before)
    jsonlite::write_json(result,file.path(folder,paste0(key,".json")),digits=16,auto_unbox=TRUE)
}
message("Fold ",i+1,": ",Sys.info()[["nodename"]]," CPU ",core())
